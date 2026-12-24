"""Decode megakernel (ARCHITECTURE §6 "decode megakernel", MG_MEGA=1, default off): a plain B = 1 decode step's 52
layers + lm_head as one persistent kernel (csrc/mega.cuh) instead of ~470 launches.

How a plan is built (once per bucket, at graph-capture time):
- record: model.Cuda._run runs with a recording ops object, so the plan is exactly the op sequence (tensors, scalars,
  variants) the graph path launches; nothing about the step is restated here.
- the calls before the first GEMM (embed_rows, prenorm) stay ordinary launches; every later call becomes one
  instruction (attention: two, the attention body and the combine) with its CTA mapping: GEMVs split their 16-row
  tiles over every CTA, the others run one virtual block per CTA (csrc/mega_plan.h).
- dependencies come from the calls' tensor arguments: a call depends on the last writer of anything it reads or
  writes and on the readers of anything it writes since (RAW / WAW / WAR over byte ranges; reg.cpp's `(x!)` marks
  what an op writes), reduced to the direct ones (<= MEGA_MAXDEP).
- each instruction's record comes from mega_rec_<op>(rec, i, *the call's own arguments) (csrc/ops_mega.cu), which
  builds what the op's launcher would have passed its kernel.
The step = the prologue launches + mega_step (zeroes the counters and the per-layer SwiGLU amax partials, launches).

simulate() is the device scheduler's model (per-CTA task order, thread 0's in-order chunk issue into a ring of
MEGA_SLOTS, exclusive attention pausing the issue, counters): tests/kemu.py runs a step in its order, and the tests
run it over random interleavings to check that no schedule deadlocks or runs a task before its inputs."""
import os
import random
import re

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))

# csrc/mega_plan.h / mega.cuh
TASK_WARPS, CH_STEPS, MAXDEP, REC, SLOTS, PATTN, TMAX = 8, 8, 4, 512, 15, 56, 512
PROF = ('deps', 'gemv', 'ring', 'warps', 'attn', 'glue', 'issue', 'total', 'ns', 'chunks', 'lock_ok', 'lock_fail')  # (mega.cuh MegaProf)
NPROF = len(PROF)
MK_GEMV_A16, MK_GEMV_A4, MK_QPOST, MK_ATTN_RING, MK_ATTN_C3, MK_COMB, MK_POST, MK_DAQ, MK_TAP = range(1, 10)
(MF_KIND, MF_ITEMS, MF_CTA0, MF_NCTA, MF_NEED, MF_DEP0, MF_GX, MF_GY, MF_GZ, MF_NTH, MF_EXCL, MF_KS,
 MF_PSLOT) = 0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15
MF_NEED0, MF_NF = 16, 24
GEMV = (MK_GEMV_A16, MK_GEMV_A4)
EPI_SWIGLU = 1
PROLOGUE = ('embed_rows', 'prenorm')
PART = 128


class Unsupported(Exception):
    """The step has something the megakernel doesn't run (the graph path does)."""


def on():
    return os.environ.get('MG_MEGA', '0') not in ('', '0')


def max_ctx():
    """MG_MEGA_CTX: contexts (keys) up to which a B = 1 step takes the megakernel (its global attention runs on
    MG_MEGA_C3P CTAs, coop3's 340 on the graph path)."""
    return int(os.environ.get('MG_MEGA_CTX', 32768))


# ------------------------------------------------------------------------------------------------ index math
def mega_range(items, cta0, ncta, c):
    """csrc/mega_plan.h mega_range."""
    r = c - cta0
    if r < 0 or r >= ncta:
        return 0, 0
    return items * r // ncta, items * (r + 1) // ncta


def mega_seq(nt, nc, i, k):
    """csrc/mega_plan.h mega_seq: the ring order of a CTA's nt tiles x nc chunks."""
    v, w = divmod(i, TASK_WARPS)
    nw = min(TASK_WARPS, nt - TASK_WARPS * v)
    return v * TASK_WARPS * nc + k * nw + w


# ------------------------------------------------------------------------------------------------ recording
def schema_writes():
    """{op: [bool written per argument]} from csrc/reg.cpp's `(x!)` annotations."""
    src = open(os.path.join(ROOT, 'csrc', 'reg.cpp')).read()
    out = {}
    for name, args in re.findall(r'm\.def\("(\w+)\((.*?)\) -> \(\)"', re.sub(r'"\s*\n\s*"', '', src), re.S):
        out[name] = ['!)' in a for a in filter(str.strip, args.split(','))]
    return out


class Recorder:
    """Stands in for model.Cuda.ops during a recording _run: every op call is kept, nothing runs."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return lambda *a: self.calls.append((name, a))


def record(cuda, B, W):
    """The op calls of decode bucket (B, W)'s graph step (model.Cuda._run with T = B W, no eager rows)."""
    real, rec = cuda.ops, Recorder()
    cuda.ops = rec
    try:
        cuda._run(B * W, 0, B, W, 0, None)
    finally:
        cuda.ops = real
    return rec.calls


def _span(t):
    """Byte range [lo, hi) a tensor (view) can touch."""
    if t.numel() == 0:
        return None
    lo = t.data_ptr()
    hi = lo + (sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1) * t.element_size()
    return lo, hi


def _sets(name, args, writes):
    rd, wr = [], []
    for a, w in zip(args, writes):
        if isinstance(a, torch.Tensor) and (s := _span(a)) is not None:
            (wr if w else rd).append(s)
    return rd, wr


def _masks(ins):
    """Per instruction: bit sets over the distinct byte ranges touched (rb / wb: its own; rx / wx: every range that
    overlaps one of them), so a hazard test is a few integer ANDs."""
    U = sorted({s for it in ins for s in it.rd + it.wr})
    idx = {u: k for k, u in enumerate(U)}
    ov = [0] * len(U)
    for a in range(len(U)):  # (sorted by lo: overlaps of a are the following ranges starting before a ends)
        b = a
        while b < len(U) and U[b][0] < U[a][1]:
            if U[a][0] < U[b][1]:
                ov[a] |= 1 << b
                ov[b] |= 1 << a
            b += 1
    for it in ins:
        it.rb = it.wb = it.rx = it.wx = 0
        for s in it.rd:
            it.rb |= 1 << idx[s]
            it.rx |= ov[idx[s]]
        for s in it.wr:
            it.wb |= 1 << idx[s]
            it.wx |= ov[idx[s]]


def _hazard(a, b):
    """a before b: RAW, WAW or WAR."""
    return bool(a.wb & (b.rx | b.wx)) or bool(a.rb & b.wx)


# ------------------------------------------------------------------------------------------------ planning
class Instr:
    __slots__ = ('kind', 'name', 'args', 'part', 'items', 'cta0', 'ncta', 'need', 'deps', 'grid', 'nth', 'excl', 'ks',
                 'pslot', 'rd', 'wr', 'layer', 'rb', 'wb', 'rx', 'wx')

    def __init__(self, kind, name, args, part=0):
        self.kind, self.name, self.args, self.part = kind, name, args, part
        self.items = self.cta0 = self.ncta = self.need = self.ks = 0
        self.pslot, self.excl, self.nth, self.grid, self.deps, self.layer = -1, 0, 0, (1, 1, 1), [], -1

    def row(self, ins=None):
        r = [0] * MF_NF
        for d, j in enumerate(self.deps):  # (the deps' needs ride in the row: one row read per wait)
            r[MF_NEED0 + d] = ins[j].need if ins is not None else 0
        r[MF_KIND], r[MF_ITEMS], r[MF_CTA0], r[MF_NCTA], r[MF_NEED] = self.kind, self.items, self.cta0, self.ncta, \
            self.need
        for d in range(MAXDEP):
            r[MF_DEP0 + d] = self.deps[d] if d < len(self.deps) else -1
        r[MF_GX], r[MF_GY], r[MF_GZ] = self.grid
        r[MF_NTH], r[MF_EXCL], r[MF_KS], r[MF_PSLOT] = self.nth, self.excl, self.ks, self.pslot
        return r


def glue_y(T, want):
    """csrc/ops_glue.cu glue_y."""
    return 1 if os.environ.get('MG_GLUE_V1', '0') not in ('', '0') or T > 32 else want


def plan(calls, nctas, c3p=None):
    """Recorded calls -> (prologue calls, [Instr], amax layers). Raises Unsupported for steps it can't run."""
    c3p = min(nctas, c3p or int(os.environ.get('MG_MEGA_C3P', 64)))
    wr_of = schema_writes()
    i0 = next((i for i, (n, _) in enumerate(calls) if n not in PROLOGUE), len(calls))
    pro, body = calls[:i0], calls[i0:]
    ins, layer = [], 0
    for name, a in body:
        if name == 'gemm_w4a16':  # (w, ws, x, ws2, softcap, epi, bias, out, variant)
            x = a[2]
            if x.shape[0] != 1 or a[6] is not None:
                raise Unsupported('gemm_w4a16: one row, no bias')
            K = x.shape[1]
            it = Instr(MK_GEMV_A16, name, a)
            it.items, it.ks = a[1].numel() * 16 // K // 16, K // 64
        elif name == 'gemm_w4a4':  # (w, ws, a, a_s, gs, ws2, epi, out, amax, variant)
            if a[2].shape[0] != 1:
                raise Unsupported('gemm_w4a4: one row')
            K = a[2].shape[1] * 2
            it = Instr(MK_GEMV_A4, name, a)
            it.items, it.ks = a[1].numel() * 16 // K // 16, K // 64
            if a[6] == EPI_SWIGLU:
                it.layer = layer
                layer += 1
        elif name == 'qkvg_post':  # (acc, nh, nkv, ...)
            T = a[0].shape[0]
            it = Instr(MK_QPOST, name, a)
            it.grid, it.nth = (T, glue_y(T, (a[1] + 2 * a[2] + 7) // 8), 1), 256
        elif name == 'attention':
            q, cta, nkv, kind, part_o = a[0], a[5], a[6], a[10], a[24]
            extra = a[29:]  # (tmask, kvs)
            if kind not in (0, 1) or part_o is None or a[19] is not None or a[27] is not None or q.shape[0] != 1 or \
                    cta.shape[0] != 1 or any(t is not None for t in extra):
                raise Unsupported('attention: decode rows of one CTA each, no tree masks')
            if os.environ.get('MG_ATTN_COOP', '4') != '4':
                raise Unsupported('attention: MG_ATTN_COOP=4 kernels only')
            at = Instr(MK_ATTN_C3 if kind == 0 else MK_ATTN_RING, name, a, 0)
            at.excl, at.nth = 1, 128
            at.grid = (c3p, 1, 1) if kind == 0 else (cta.shape[0], nkv, part_o.shape[2])
            cb = Instr(MK_COMB, name, a, 1)
            cb.grid, cb.nth = (q.shape[0], q.shape[1], 1), 128
            ins += [at, cb]
            continue
        elif name == 'post_edit_residual':  # (x, y, v, cparts, s, gain, eps, z, next, ...)
            if a[0].shape[0] != 1 or a[8] not in (1, 2):
                raise Unsupported('post_edit_residual: one row, next 1 | 2')
            it = Instr(MK_POST, name, a)
            it.grid, it.nth = (1, 1, 1), 256
        elif name == 'down_act_quant':  # (m, amax, codes, scales, gs)
            T, F = a[0].shape
            it = Instr(MK_DAQ, name, a)
            it.grid, it.nth = (T, glue_y(T, (F // 16 + 255) // 256), 1), 256
            it.layer = layer - 1
        elif name == 'head_norm_rope':  # (x, w, eps, inv, pos, out, ...)
            it = Instr(MK_TAP, name, a)
            it.grid, it.nth = ((a[0].shape[0] * a[0].shape[1] + 7) // 8, 1, 1), 256
        else:
            raise Unsupported(f'op {name}')
        ins.append(it)
    # read / write sets (the attention pair split by what each part touches)
    for it in ins:
        rd, wr = _sets(it.name, it.args, wr_of[it.name])
        if it.kind in (MK_ATTN_C3, MK_ATTN_RING, MK_COMB):
            a = it.args
            po = [s for t in (a[24], a[25]) if t is not None and (s := _span(t))]
            out = [_span(a[2])]
            rd = [s for s in rd if s not in po]
            if it.kind == MK_COMB:
                rd, wr = rd + po, out
            else:
                rd = [s for s in rd if s not in out]
                wr = po
        it.rd, it.wr = rd, wr
    # dependencies: all hazards, then only the direct ones (a dep implied through another is dropped)
    _masks(ins)
    anc = []
    for j, it in enumerate(ins):
        hz = [i for i in range(j) if _hazard(ins[i], it)]
        a = 0
        for i in hz:
            a |= anc[i]
        it.deps = [i for i in hz if not (a >> i) & 1]
        for i in it.deps:
            a |= 1 << i
        anc.append(a)
        if len(it.deps) > MAXDEP:
            raise Unsupported(f'instruction {j} ({it.name}) has {len(it.deps)} direct dependencies')
    # CTA mapping: GEMVs over every CTA; the others one virtual block per CTA, rotating through the CTAs
    cur, npslot = 0, 0
    for it in ins:
        if it.kind in GEMV:
            it.cta0, it.ncta, it.need = 0, nctas, min(it.items, nctas)
            continue
        it.items = it.grid[0] * it.grid[1] * it.grid[2]
        if it.items > nctas:
            raise Unsupported(f'{it.name}: {it.items} virtual blocks > {nctas} CTAs')
        if cur + it.items > nctas:
            cur = 0
        it.cta0, it.ncta, it.need = cur, it.items, it.items
        cur += it.items
        if it.kind in (MK_ATTN_C3, MK_ATTN_RING):
            it.pslot, npslot = npslot, npslot + 1
    if npslot > PATTN:
        raise Unsupported(f'{npslot} attention instructions > {PATTN}')
    return pro, ins, layer


def hazards_covered(ins):
    """Every RAW / WAR / WAW pair (i < j) has j reachable from i through deps (the plan's soundness)."""
    _masks(ins)
    reach = []
    for j, it in enumerate(ins):
        r = 0
        for i in it.deps:
            r |= reach[i] | (1 << i)
        reach.append(r)
        if any(_hazard(ins[i], it) and not (r >> i) & 1 for i in range(j)):
            return False
    return True


# ------------------------------------------------------------------------------------------------ the scheduler model
def simulate(tab, nctas, seed=0, slots=SLOTS):
    """The device protocol on int32 table rows [n][MF_NF], one random interleaving: each CTA runs its tasks in table
    order (a task starts when every dep's counter reached its need); thread 0 issues the CTA's GEMV chunks in order,
    chunk F only once chunk F - slots is consumed, and stops at a live exclusive task of its CTA until that task is
    done (the ring is empty then: checked); GEMV tasks consume their chunks in order. -> instruction indices in the
    order of their first task's start. Raises on a deadlock or a broken invariant."""
    rng = random.Random(seed)
    rows = [list(map(int, r)) for r in tab]
    n = len(rows)
    nc_of = [max(1, r[MF_KS] // CH_STEPS) for r in rows]

    def work(r, c):
        if r[MF_KIND] in GEMV:
            lo, hi = mega_range(r[MF_ITEMS], r[MF_CTA0], r[MF_NCTA], c)
            return hi - lo
        return 1 if 0 <= c - r[MF_CTA0] < r[MF_ITEMS] else 0

    tasks = [[i for i in range(n) if work(rows[i], c)] for c in range(nctas)]
    # issuer streams: per CTA a list of ('c', instr, nchunks) / ('x', instr) stops
    streams = []
    for c in range(nctas):
        st = []
        for i in tasks[c]:
            r = rows[i]
            if r[MF_KIND] in GEMV:
                st.append(('c', i, work(r, c) * nc_of[i]))
            elif r[MF_EXCL]:
                st.append(('x', i))
        streams.append(st)
    cnt = [0] * n
    pos = [0] * nctas       # consumer: index into tasks[c]
    prog = [0] * nctas      # chunks consumed of the current GEMV task
    started = [False] * nctas
    F = [0] * nctas         # chunks issued
    cons = [0] * nctas      # chunks consumed
    sp = [[0, 0] for _ in range(nctas)]  # issuer: stream index, chunks issued of that entry
    blocked = [None] * nctas
    order, seen = [], set()

    def deps_ok(i):
        r = rows[i]
        return all(r[MF_DEP0 + d] < 0 or cnt[r[MF_DEP0 + d]] >= rows[r[MF_DEP0 + d]][MF_NEED] for d in range(MAXDEP))

    def settle(c):  # (eager, as iss_seek right after an instruction's last chunk: the stop is known before the
        s, st = sp[c], streams[c]  # task warps can reach it)
        if s[0] < len(st) and st[s[0]][0] == 'x':
            blocked[c] = st[s[0]][1]

    def issuer_step(c):
        s, st = sp[c], streams[c]
        if blocked[c] is not None or s[0] >= len(st) or F[c] - cons[c] >= slots:
            return False
        F[c] += 1
        s[1] += 1
        if s[1] == st[s[0]][2]:
            s[0], s[1] = s[0] + 1, 0
            settle(c)
        return True

    def consumer_step(c):
        if pos[c] >= len(tasks[c]):
            return False
        i = tasks[c][pos[c]]
        r = rows[i]
        if not started[c]:
            if not deps_ok(i):
                return False
            if r[MF_KIND] not in GEMV and r[MF_EXCL]:
                assert blocked[c] == i, f'CTA {c}: exclusive task {i} started while the issuer is not stopped at it'
                assert F[c] == cons[c], f'CTA {c}: exclusive task {i} with {F[c] - cons[c]} chunks in the ring'
            started[c] = True
            if i not in seen:
                seen.add(i)
                order.append(i)
        if r[MF_KIND] in GEMV:
            if cons[c] >= F[c]:
                return False  # (the chunk isn't issued yet)
            cons[c] += 1
            prog[c] += 1
            if prog[c] < work(r, c) * nc_of[i]:
                return True
        cnt[i] += 1
        if blocked[c] == i:
            blocked[c] = None
            sp[c][0] += 1
            settle(c)
        pos[c], prog[c], started[c] = pos[c] + 1, 0, False
        return True

    for c in range(nctas):
        settle(c)
    live = list(range(nctas))
    while live:
        rng.shuffle(live)
        moved = False
        for c in live:
            for _ in range(rng.randint(1, 4)):
                if rng.random() < 0.5:
                    m = issuer_step(c) or consumer_step(c)
                else:
                    m = consumer_step(c) or issuer_step(c)
                moved |= m
                if not m:
                    break
        live = [c for c in live if pos[c] < len(tasks[c]) or sp[c][0] < len(streams[c])]
        if live and not moved:
            raise RuntimeError(f'megakernel schedule deadlocked: CTAs {live[:8]} at tasks '
                               f'{[tasks[c][pos[c]] if pos[c] < len(tasks[c]) else None for c in live[:8]]}')
    assert all(cnt[i] == rows[i][MF_NEED] for i in range(n)), 'a counter missed its need'
    return order


# ------------------------------------------------------------------------------------------------ one CTA's ring
def ring_replay(nt, nc, base=0, slots=SLOTS, seed=0, guard=True, warps=TASK_WARPS):
    """One CTA's GEMV ring at the mbarrier level (window mega #2: instruction 6 = gate|up faulted in a few CTAs):
    thread 0 issues chunks base, base + 1, ... (chunk F into slot F % slots once its empty barrier shows use F / slots
    - 1 consumed, then arms the full barrier; the bytes land later), warp w consumes its tiles' chunks in mega_seq
    order. Barriers are modelled as completion counts with the hardware's parity test (test / try_wait.parity p is
    true iff the barrier's completed-phase count has the other parity than p, i.e. it cannot tell phase u from u - 2
    or u + 1 from u - 1). guard: a warp first waits until thread 0 has issued its chunk (the kernel's fix). -> the
    violations: (warp, chunk, what), e.g. a chunk read before its bytes landed / a slot armed twice in one phase."""
    rng = random.Random(seed)
    total = nt * nc
    used = [max(0, (base - sl + slots - 1) // slots) for sl in range(slots)]  # (chunks < base: issued, consumed)
    full_done = list(used)    # completed phases of full[slot] (= uses landed)
    full_armed = list(used)   # uses armed
    empty_done = list(used)   # completed phases of empty[slot] (= uses consumed)
    F, inflight, bad = base, [], []
    todo = {w: [(base + mega_seq(nt, nc, i, k), i, k) for i in range(w, nt, warps) for k in range(nc)]
            for w in range(min(warps, nt))}
    for w in todo:
        todo[w].sort()
    while any(todo.values()) or inflight:
        acts = []
        if F < base + total:
            sl, u = F % slots, F // slots
            if u == 0 or (empty_done[sl] & 1) != ((u - 1) & 1):  # (test_wait.parity(u - 1): the issuer's check)
                acts.append('issue')
        if inflight:
            acts.append('land')
        for w, q in todo.items():
            if q:
                seq = q[0][0]
                sl, u = seq % slots, seq // slots
                if (not guard or F > seq) and (full_done[sl] & 1) != (u & 1):  # (try_wait.parity(u))
                    acts.append(w)
        if not acts:
            bad.append((None, None, 'deadlock'))
            break
        a = rng.choice(acts)
        if a == 'issue':
            sl, u = F % slots, F // slots
            if full_armed[sl] != full_done[sl] or empty_done[sl] != u:
                bad.append((None, F, f'slot {sl} re-armed with use {u}: {full_armed[sl] - full_done[sl]} uses in '
                                    f'flight, {empty_done[sl]} consumed'))
            full_armed[sl] += 1
            inflight.append(F)
            F += 1
        elif a == 'land':
            c = inflight.pop(rng.randrange(len(inflight))) if rng.random() < 0.3 else inflight.pop(0)
            full_done[c % slots] += 1
        else:
            seq, i, k = todo[a].pop(0)
            sl, u = seq % slots, seq // slots
            if full_done[sl] != u + 1:
                bad.append((a, seq, f'read slot {sl} use {u} with {full_done[sl]} uses landed'))
            empty_done[sl] += 1
    return bad


# ------------------------------------------------------------------------------------------------ the plan object
class Mega:
    """One bucket's megakernel step: plan, records, device tables; step() runs it (capture it in a graph)."""

    def __init__(self, cuda, B=1, W=1, nctas=None):
        if (B, W) != (1, 1):
            raise Unsupported('megakernel: bucket (1, 1) only')
        self.cuda, self.ops = cuda, cuda.ops
        dev = cuda.dev
        if nctas is None:
            nctas = torch.cuda.get_device_properties(dev).multi_processor_count if cuda.gpu else \
                int(os.environ.get('MG_MEGA_EMU_CTAS', 13))
        self.nctas = nctas
        calls = record(cuda, B, W)
        self.pro, self.ins, nl = plan(calls, nctas)
        n = self.n = len(self.ins)
        # workspace: n counters (int32, padded to 64), then the per-layer SwiGLU amax partials (fp32)
        gu = [it for it in self.ins if it.layer >= 0 and it.kind == MK_GEMV_A4]
        parts = gu[0].args[8].numel() if gu else 0
        n_pad = (n + 63) // 64 * 64
        self.ws = torch.zeros(n_pad + max(nl, 1) * max(parts, 1), dtype=torch.int32, device=dev)
        self.zero = (n_pad + nl * parts) * 4
        amax = self.ws[n_pad:].view(torch.float32)
        for it in self.ins:
            if it.layer >= 0:
                sl = amax[it.layer * parts:(it.layer + 1) * parts].view(1, parts)
                a = list(it.args)
                a[8 if it.kind == MK_GEMV_A4 else 1] = sl
                it.args = tuple(a)
        self.tab_cpu = torch.tensor([it.row(self.ins) for it in self.ins], dtype=torch.int32)
        # per CTA: the instructions it has work in (count, then ascending indices), so a CTA never walks the others
        tl = torch.zeros(nctas, 1 + TMAX, dtype=torch.int16)
        for c in range(nctas):
            mine = [i for i, it in enumerate(self.ins) if (it.kind in GEMV and mega_range(it.items, it.cta0, it.ncta, c)[1]
                    > mega_range(it.items, it.cta0, it.ncta, c)[0]) or (it.kind not in GEMV and 0 <= c - it.cta0 < it.items)]
            if len(mine) > TMAX:
                raise Unsupported(f'CTA {c} has {len(mine)} tasks > {TMAX}')
            tl[c, 0] = len(mine)
            tl[c, 1:1 + len(mine)] = torch.tensor(mine, dtype=torch.int16)
        self.tasks_cpu = tl
        self.rec_cpu = torch.zeros(n, REC, dtype=torch.uint8)
        for i, it in enumerate(self.ins):
            if it.kind == MK_COMB or it.kind in (MK_ATTN_C3, MK_ATTN_RING):
                self.ops.mega_rec_attention(self.rec_cpu, i, it.part, *it.args)
            else:
                getattr(self.ops, 'mega_rec_' + it.name)(self.rec_cpu, i, *it.args)
        self.validate()
        if cuda.gpu:
            self.tab, self.rec, self.tasks = self.tab_cpu.to(dev), self.rec_cpu.to(dev), self.tasks_cpu.to(dev)
        else:  # (emulated: kemu reads the records it stored by rec_cpu)
            self.tab, self.rec, self.tasks = self.tab_cpu, self.rec_cpu, self.tasks_cpu
        self.graph = None
        # MG_MEGA_L2: weight chunks past the ring to hint into L2 (read at plan time; the graph keeps it)
        self.l2 = int(os.environ.get('MG_MEGA_L2', 0))
        # MG_MEGA_TRACE=1: the kernel's per-CTA progress in pinned host memory (window diagnostics; slower)
        self.trace = torch.zeros(4 * nctas, dtype=torch.int32, pin_memory=bool(cuda.gpu)) \
            if os.environ.get('MG_MEGA_TRACE', '0') not in ('', '0') else None
        # MG_MEGA_PROF=1: thread 0's per-phase clock totals per CTA (csrc/mega.cuh MegaProf), prof_report()
        self.prof = torch.zeros(nctas, NPROF, dtype=torch.int64, device=dev) \
            if os.environ.get('MG_MEGA_PROF', '0') not in ('', '0') else None

    def validate(self):
        """Every index the kernel follows is in range and every record is the kind its row says (raises)."""
        rk = self.rec_cpu[:, :4].contiguous().view(torch.int32)[:, 0].tolist() if self.cuda.gpu else None
        ps = 0
        for i, (it, r) in enumerate(zip(self.ins, self.tab_cpu.tolist())):
            bad = lambda why: Unsupported(f'plan row {i} ({it.name}): {why}')  # noqa: E731
            if rk is not None and rk[i] != r[MF_KIND]:
                raise bad(f'record kind {rk[i]} != row kind {r[MF_KIND]}')
            if any(not (-1 <= d < i) for d in r[MF_DEP0:MF_DEP0 + MAXDEP]):
                raise bad('dependency out of range')
            if r[MF_KIND] in GEMV:
                if (r[MF_CTA0], r[MF_NCTA]) != (0, self.nctas) or r[MF_ITEMS] < 1 or (self.cuda.gpu and r[MF_KS] % CH_STEPS):
                    raise bad('GEMV mapping / k-steps')
            else:
                g = r[MF_GX] * r[MF_GY] * r[MF_GZ]
                if g != r[MF_ITEMS] or r[MF_CTA0] < 0 or r[MF_CTA0] + g > self.nctas or r[MF_NTH] not in (128, 256):
                    raise bad('virtual grid / CTA range / threads')
            if r[MF_KIND] in (MK_ATTN_C3, MK_ATTN_RING):
                if r[MF_PSLOT] != ps or not r[MF_EXCL]:
                    raise bad('attention parameter slot / exclusive')
                ps += 1
            if r[MF_NEED] != (min(r[MF_ITEMS], self.nctas) if r[MF_KIND] in GEMV else r[MF_ITEMS]):
                raise bad('need')
        if ps > PATTN:
            raise Unsupported(f'{ps} attention instructions > {PATTN}')

    def step(self):
        for name, a in self.pro:
            getattr(self.ops, name)(*a)
        self.ops.mega_step(self.tab, self.rec, self.rec_cpu, self.ws, self.n, self.nctas, self.zero, self.l2,
                           self.trace, self.prof, self.tasks)

    PHASES = {0: 'not started', 1: 'waiting for dep', 2: 'running', 3: 'done', 4: 'waiting for chunk',
              5: 'waiting for its warps', 9: 'WATCHDOG'}

    def trace_report(self):
        """MG_MEGA_TRACE=1: each CTA's last (instruction, phase, aux) from host-mapped memory; readable after a device
        fault (the context is gone, the pinned host buffer isn't). -> lines, CTAs grouped by state."""
        if self.trace is None:
            return ['(no trace: run with MG_MEGA_TRACE=1)']
        t = self.trace.view(-1, 4)[:self.nctas].tolist()
        groups = {}
        for c, (i, ph, aux, prev) in enumerate(t):
            it = self.ins[i] if 0 <= i < self.n else None
            what = f'{it.name}{"/combine" if it is not None and it.kind == MK_COMB else ""} kind {it.kind}' \
                if it is not None else '-'
            extra = ''
            if ph == 1 and 0 <= aux < self.n:
                extra = f' (dep {aux}: {self.ins[aux].name}, need {self.ins[aux].need})'
            elif ph == 9:
                extra = f' (was {self.PHASES.get(prev, prev)}, on {aux})'
            groups.setdefault(f'instr {i} [{what}] {self.PHASES.get(ph, ph)}{extra}', []).append(c)
        return [f'{k}: CTAs {v[:12]}{" ..." if len(v) > 12 else ""} ({len(v)})' for k, v in
                sorted(groups.items(), key=lambda kv: -len(kv[1]))]

    def prof_report(self):
        """MG_MEGA_PROF: per phase the median / max over CTAs of thread 0's time in it (us, from the kernel's ns per
        clock), the last step's."""
        if self.prof is None:
            return {}
        p = self.prof.cpu().double()
        ns_per_clk = (p[:, PROF.index('ns')] / p[:, PROF.index('total')].clamp(min=1)).median()
        out = {}
        for k, name in enumerate(PROF):
            cnt = name in ('chunks', 'lock_ok', 'lock_fail')
            v = p[:, k] if cnt or name == 'ns' else p[:, k] * ns_per_clk
            scale = 1 if cnt else 1e-3
            out[name] = dict(median=round(float(v.median()) * scale, 1), max=round(float(v.max()) * scale, 1))
        return out

    # ---- window diagnostics: the first n instructions on the megakernel vs as the graph path's own ops, eagerly
    def run_prefix(self, n):
        for name, a in self.pro:
            getattr(self.ops, name)(*a)
        self.ops.mega_step(self.tab, self.rec, self.rec_cpu, self.ws, n, self.nctas, self.zero, self.l2, self.trace,
                           self.prof, self.tasks)

    def eager_prefix(self, n):
        for name, a in self.pro:
            getattr(self.ops, name)(*a)
        for it in self.ins[:n]:
            if it.kind != MK_COMB:  # (the attention op is body + combine)
                getattr(self.ops, it.name)(*it.args)

    def outputs(self, k):
        """The tensors instruction k writes (bisecting a mismatch: compare them after run_prefix / eager_prefix)."""
        it = self.ins[k]
        if it.kind in (MK_ATTN_C3, MK_ATTN_RING):
            return [it.args[24], it.args[25]]
        if it.kind == MK_COMB:
            return [it.args[2]]
        w = schema_writes()[it.name]
        return [a for a, f in zip(it.args, w) if f and isinstance(a, torch.Tensor)]

    def chunks_per_cta(self):
        """Weight chunks each CTA streams in a step (balance check)."""
        out = [0] * self.nctas
        for it in self.ins:
            if it.kind in GEMV:
                for c in range(self.nctas):
                    lo, hi = mega_range(it.items, it.cta0, it.ncta, c)
                    out[c] += (hi - lo) * max(1, it.ks // CH_STEPS)
        return out


def fits(groups):
    """A decode block the megakernel may run: one buffered request with one row below max_ctx() keys."""
    return len(groups) == 1 and len(groups[0].hids) == 1 and groups[0].pos0 + 1 <= max_ctx() and \
        getattr(groups[0], 'tree', None) is None


def expected_ms(bytes_step=14.91e9, bw=1.655e12, layers=52, exposed_us=13.0, lm_ms=0.0, other_ms=0.1):
    """[e] step time: the weight bytes at the practical bandwidth + the exposed latency per layer (attention not
    covered by the ring) + prologue / sampler."""
    return bytes_step / bw * 1e3 + layers * exposed_us * 1e-3 + lm_ms + other_ms


