"""Window A perf: where a decode step's time goes on the CUDA path (model.Cuda), per launch.

Every musegine_ext op call of a step is bracketed by two CUDA events (eager: graphs off for that step, so PDL
overlap and graph launch savings are absent from the per-op numbers; the graph / eager totals show them). Steps:

  load      Engine(device='cuda') as window A (default 2M pool, drafter, graphs), synthetic KV fill
  decode    B = 1 / 4 x context short / 128k / 1M (synthetic KV): per-op ms summed over the step by op (attention
            split by kind / mode, GEMMs by matrix), the launches of one global and one sliding layer, lm_head;
            totals: sum of per-op events, eager step, graph replay, graph + sampler + readback; the sampler alone
  verify    spec perf: B = 1 verify steps of W = 1 / 16 / 32 rows at context short / 32k / 128k / 1M (as decode);
            eager: CTA layouts old / 4-row / per-row, and per-row coop vs the 8-warp verify kernel -> its crossover
            and the W / W = 1 cost per context (data/verify_cost.json: spec.py's table, model's mma_from)
  drafter   one DFlash-2 round at A = 1 / 4: graph replay (incl. readback) and its eager per-op breakdown
  prefill   one 2,048-row and one 2,040-row chunk at context 0 / 32k / 128k: per-op totals, eager wall
  trace     torch.profiler (CPU + CUDA activities) over graph-replayed and eager decode steps (B = 1, 128k):
            chrome trace in logs/gpu_profile_trace.json

    python tests/gpu_profile.py --list                    # CPU: the steps and their estimated GPU seconds
    python tests/gpu_profile.py [-k step ...]             # GPU (a window): -> data/gpu_profile.json
    python tests/gpu_profile.py --old [-k ...]            # same with every perf round 1 switch off (MG_GLUE_V1=1
                                                          # MG_ATTN_COOP=0 MG_L2_PF_MB=0 MG_PDL_EARLY=0) and round 2's
                                                          # -> data/gpu_profile_old.json
    python tests/gpu_profile.py --r3 [-k ...]             # decode r4 switches off (MG_GEMM_WS=0
                                                          # MG_PDL_EARLY_COMB=1) -> data/gpu_profile_r3.json
    python tests/gpu_profile.py --r4 [-k ...]             # decode r5 switches off (MG_QKVG_FUSE=0 MG_ATTN_FCOMB=0
                                                          # MG_GLUE_QBLK=0 MG_POST_XPRE=0) -> data/gpu_profile_r4.json
    python tests/gpu_profile.py --tag NAME [-k ...]       # -> data/gpu_profile_NAME.json (A/B under env switches)
    python tests/gpu_profile.py --r1 [-k ...]             # perf round 2 switches off (MG_ATTN_PREFILL_V2=0
                                                          # MG_ATTN_COOP=1 MG_L2_PF_DEEP_MB=0 MG_PDL_EARLY=1)
                                                          # -> data/gpu_profile_r1.json
    MG_DEVICE=emu python tests/gpu_profile.py --tiny DIR  # CPU dry run on the tiny model (emulated ops, wall clock)
Without a GPU / the extension it prints SKIP and exits 0. Not part of the CPU suite."""
import argparse
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests import gpu_window_a_engine as wa  # noqa: E402

STEPS = [('load', 45), ('decode', 60), ('verify', 90), ('drafter', 10), ('prefill', 50), ('trace', 15), ('tree', 40)]
KIND = {0: 'global', 1: 'sliding', 2: 'vit', 3: 'drafter'}
OUT = os.path.join(ROOT, 'data', 'gpu_profile.json')
TRACE = os.path.join(ROOT, 'logs', 'gpu_profile_trace.json')


class Timer:
    """Stands in for model.Cuda.ops: each op call between two CUDA events (CPU: perf_counter). rec: [(label, a, b)]."""

    def __init__(self, ops, gpu, d):
        self._ops, self._gpu, self._ev = ops, gpu, []
        self.reset()
        self._w16 = {(2 * d.nh + 2 * d.nkv) * d.hd: 'qkvg', d.H: 'o', d.vocab: 'lm_head'}
        self._w4 = {d.ffn: 'gu', d.H: 'down'}

    def reset(self):
        self.rec, self._k = [], 0

    def _mark(self):
        if not self._gpu:
            return time.perf_counter()
        if self._k == len(self._ev):  # (events reused across reps)
            self._ev.append(torch.cuda.Event(enable_timing=True))
        e = self._ev[self._k]
        self._k += 1
        e.record()
        return e

    def label(self, n, a):
        if n == 'attention':
            return f'attention:{KIND.get(a[10], a[10])}:{"decode" if a[24] is not None else "direct"}'
        if n == 'gemm_w4a16':
            nk = (a[7].shape[-1], a[2].shape[-1])  # (drafter r2: the round's down / gate|up / q|k|v by shape)
            return 'gemm:' + {(6656, 19968): 'ddown', (39936, 6656): 'dgu', (6144, 6656): 'dqkv'}.get(
                nk, self._w16.get(a[7].shape[-1], str(a[7].shape[-1])))
        if n == 'qkvg_gemm':  # decode r5: q|k|v|gate GEMM + qkvg_post as one op (fused at decode sizes)
            return 'gemm:qkvg+post'
        if n == 'gemm_w4a16_x8':  # prefill perf r3 (MG_PROJ_FP8)
            return 'gemm:' + self._w16.get(a[6].shape[-1], str(a[6].shape[-1])) + '8'
        if n == 'gemm_w4a4':
            return 'gemm:' + self._w4.get(a[7].shape[-1], str(a[7].shape[-1]))
        if n == 'post_edit_residual':
            return {2: 'post_attn(+act quant)', 1: 'post_mlp(+next prenorm)'}.get(a[8], n)
        return n

    def __getattr__(self, n):
        fn = getattr(self._ops, n)

        def call(*a):
            t0 = self._mark()
            r = fn(*a)
            self.rec.append((self.label(n, a), t0, self._mark()))
            return r
        return call

    def durations(self):
        """-> [(label, us)] (synchronizes)."""
        if self._gpu:
            torch.cuda.synchronize()
            return [(n, a.elapsed_time(b) * 1e3) for n, a, b in self.rec]
        return [(n, (b - a) * 1e6) for n, a, b in self.rec]


def timed(c, fn, reps):
    """fn() under the Timer, reps times -> [(label, median us)] in call order."""
    cu = c.eng.m.cuda
    real = cu.ops
    t = Timer(real, c.gpu, cu.d)
    runs = []
    cu.ops = t
    try:
        for _ in range(reps):
            t.reset()
            fn()
            runs.append(t.durations())
    finally:
        cu.ops = real
    return [(runs[0][i][0], statistics.median(r[i][1] for r in runs)) for i in range(len(runs[0]))]


def by_layer(c, calls):
    """Split a decode / prefill step's calls at each layer's q|k|v|gate GEMM -> (pre, [layer calls], post)."""
    starts = [i for i, (n, _) in enumerate(calls) if n == 'gemm:qkvg']
    pre = calls[:starts[0]] if starts else calls
    layers = [calls[a:b] for a, b in zip(starts, starts[1:] + [len(calls)])]
    post = []
    if layers:  # the last layer's tail: lm_head / sampling of the step
        last = layers[-1]
        k = next((i for i, (n, _) in enumerate(last) if n == 'gemm:lm_head'), len(last))
        layers[-1], post = last[:k], last[k:]
    return pre, layers, post


def summarize(c, calls):
    d = c.eng.m.d
    pre, layers, post = by_layer(c, calls)
    tot = {}
    for n, us in calls:
        tot[n] = tot.get(n, 0.0) + us
    gi = next((i for i in range(len(layers)) if d.glob[i]), None)
    si = next((i for i in range(len(layers)) if not d.glob[i]), None)
    r = dict(ops_sum_ms=round(sum(us for _, us in calls) / 1e3, 3), launches=len(calls),
             by_op_ms={n: round(v / 1e3, 3) for n, v in sorted(tot.items(), key=lambda x: -x[1])},
             pre_us=[(n, round(us, 1)) for n, us in pre], post_us=[(n, round(us, 1)) for n, us in post])
    if gi is not None:
        r['global_layer_us'] = [(n, round(us, 1)) for n, us in layers[gi]]
    if si is not None:
        r['sliding_layer_us'] = [(n, round(us, 1)) for n, us in layers[si]]
    return r


def wall_us(c, fn, reps):
    """Mean us of fn() over reps (CUDA events around the batch; CPU: perf_counter), after one warm call."""
    fn()
    wa.sync(c)
    if c.gpu:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) * 1e3 / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1e6 / reps


class NoGraph:
    """Within: the decode bucket (B, W) (or drafter round bucket A) runs eager."""

    def __init__(self, table, key):
        self.table, self.key = table, key

    def __enter__(self):
        self.g = self.table.pop(self.key, None)

    def __exit__(self, *a):
        if self.g is not None:
            self.table[self.key] = self.g


# ------------------------------------------------------------------------------------------------ steps
def step_load(c):
    ok, r = wa.step_load(c)
    wa._synthetic(c, 1, 64)  # (fills the pool with random bytes once; drops the tree and parks)
    return ok, dict(seconds=r['seconds'], pool_tokens=r['pool_tokens'], graphs=r['graphs'], free_gib=r.get('free_gib'),
                    **({'why': r['why']} if 'why' in r else {}))


def _decode_case(c, gs, label, reps):
    """Per-op breakdown (eager), eager / graph / step (+ sampler + readback) ms of a decode-block step over groups gs."""
    import model
    e = c.eng
    cu = e.m.cuda
    fwd = lambda: e.m.forward(gs)  # noqa: E731
    fwd()
    key = cu.last[:2]
    L = cu.logits_buf
    Bk, W, _ = cu.last
    sargs = wa._greedy_args(c, Bk * W)

    def stepf():
        fwd()
        cu.ops.sample(L[:Bk * W], *sargs)
        if c.gpu:
            e.samp.htok[:Bk * W].copy_(e.samp.tok[:Bk * W], non_blocking=True)
    with NoGraph(cu.graphs, key):
        calls = timed(c, fwd, reps)
        eager = wall_us(c, fwd, reps)
    r = summarize(c, calls)
    ctx = gs[0].pos0
    r.update(eager_ms=round(eager / 1e3, 3), graph_ms=round(wall_us(c, fwd, 2 * reps) / 1e3, 3) if key in
             cu.graphs else None, step_ms=round(wa._wall(c, stepf, 2 * reps) / 1e3, 3),
             sampler_us=round(wall_us(c, lambda: cu.ops.sample(L[:Bk * W], *sargs), reps), 1),
             split=ctx // (model.kref.SPLIT * model.G_GLOBAL) + 1 > cu.jb.get(key, cu.jg))
    print(f'  {label}: step {r["step_ms"]} ms, graph {r["graph_ms"]}, eager {r["eager_ms"]}, '
          f'ops sum {r["ops_sum_ms"]} ({r["launches"]} launches); top: '
          + ', '.join(f'{n} {v}' for n, v in list(r['by_op_ms'].items())[:5]), flush=True)
    return r


def step_decode(c):
    e = c.eng
    ctxs = {'short': 512, '128k': 131072, '1M': (1 << 20) - 64} if c.gpu else {'short': 64, '4k': 4096}
    reps = 5 if c.gpu else 1
    out = {}
    for name, ctx in ctxs.items():
        for B in (1, 4):
            if B > e.slots or ctx >= e.max_ctx:
                continue
            out[f'{name} B={B}'] = _decode_case(c, wa._synthetic(c, B, ctx), f'decode {name} B={B}', reps)
    return True, out


def step_verify(c):
    """Spec perf: a B = 1 verify step of W = 16 / 32 rows (all rows' logits, as a spec round) vs W = 1 at context
    short / 32k / 128k / 1M: the decode-attention CTA layouts old vs new (model.VERIFY_CTA 0: one CTA of W rows, 4:
    4-row CTAs, 1: one per row, the default), and on the per-row layout the global attention's coop CTAs vs the 8-warp
    verify kernel (Cuda.vmma: from which context). All eager (a graph keeps what it captured). -> 'mma_from' (the
    first measured context where the verify kernel's W = 16 step is faster; None: never) and 'ratio' (eager step ms
    W / W = 1 with that choice): data/verify_cost.json, spec.py's cost table and model.load_verify_mma_from."""
    import model
    e = c.eng
    cu = e.m.cuda
    ctxs = {'short': 512, '32k': 32768, '128k': 131072, '1M': (1 << 20) - 64} if c.gpu else {'short': 64, '4k': 4096}
    reps = 5 if c.gpu else 1
    out, eag = {}, {}

    def eager(gs, **kw):
        keep = {k: getattr(model, k) if k == 'VERIFY_CTA' else getattr(cu, k) for k in kw}
        try:
            for k, v in kw.items():
                setattr(model if k == 'VERIFY_CTA' else cu, k, v)
            fwd = lambda: e.m.forward(gs)  # noqa: E731
            fwd()
            with NoGraph(cu.graphs, cu.last[:2]):
                calls = timed(c, fwd, reps)
                t = wall_us(c, fwd, reps) / 1e3
            return t, sum(us for n, us in calls if n.startswith('attention:')) / 1e3
        finally:
            for k, v in keep.items():
                setattr(model if k == 'VERIFY_CTA' else cu, k, v)
    for name, ctx in ctxs.items():
        if ctx >= e.max_ctx:
            continue
        for W in model.BUCKETS_W:
            if W > cu.W and W != cu.wide:  # (spec r8: the B = 1, 64-row bucket when MG_WIDE / MG_TREE=63 built it)
                continue
            gs = wa._synthetic(c, 1, ctx)
            g = gs[0]
            g.hids = g.ids = list(range(1000, 1000 + W))
            g.logits = 'all' if W > 1 else 'last'
            out[f'{name} W={W}'] = _decode_case(c, gs, f'verify {name} W={W}', reps)
            if W == 1:
                eag[ctx, 1] = eager(gs)[0]
                continue
            labs = (('old (one CTA of W rows)', dict(VERIFY_CTA=0)), ('4-row CTAs', dict(VERIFY_CTA=4)),
                    ('per-row, coop', dict(VERIFY_CTA=1, vmma=model.COOP2_NEVER)),
                    ('per-row, verify kernel', dict(VERIFY_CTA=1, vmma=1)))
            for lab, kw in labs if W <= 32 else labs[2:3]:
                t, att = eager(gs, **kw)
                eag[ctx, W, lab] = t
                out[f'{name} W={W} {lab}'] = dict(eager_ms=round(t, 3), attention_ms=round(att, 3))
                print(f'  verify {name} W={W} {lab}: eager {t:.3f} ms, attention {att:.3f} ms', flush=True)
            if W >= 16 and ctx <= 32768:  # spec r8: the skinny GEMMs vs the old decode kernels (same bits)
                os.environ['MG_SKINNY'] = '0'
                try:
                    t, att = eager(gs, VERIFY_CTA=1, vmma=model.COOP2_NEVER)
                finally:
                    os.environ.pop('MG_SKINNY')
                eag[ctx, W, 'old gemms'] = t
                out[f'{name} W={W} per-row, coop, old GEMMs (MG_SKINNY=0)'] = dict(eager_ms=round(t, 3))
                print(f'  verify {name} W={W} per-row coop, old GEMMs: eager {t:.3f} ms', flush=True)
    ms = sorted(ctx for ctx, *r in eag if r == [1])
    mma_from = next((ctx for ctx in ms if (ctx, 16, 'per-row, verify kernel') in eag and
                     eag[ctx, 16, 'per-row, verify kernel'] < eag[ctx, 16, 'per-row, coop']), None)
    ratio = {}
    for ctx in ms:
        for W in (16, 32, 64):
            lab = 'per-row, verify kernel' if mma_from is not None and ctx >= mma_from and W <= 32 else 'per-row, coop'
            if (ctx, W, lab) in eag:
                ratio[f'{ctx}:{W}'] = round(eag[ctx, W, lab] / eag[ctx, 1], 3)
    print(f'  verify: 8-warp kernel from {mma_from} keys; step W / W=1 = {ratio}', flush=True)
    out.update(ratio=ratio, mma_from=mma_from)
    return True, out


def _kernels(c, fn, reps):
    """GPU kernel time by kernel name over reps calls of fn (torch.profiler / CUPTI, graph nodes included) -> (sorted
    [(name, us per call, launches per call)], kernel us per call)."""
    from torch.profiler import ProfilerActivity, profile
    if not c.gpu:
        return [], 0.0
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    from torch.autograd import DeviceType
    tot = {}
    for ev in prof.events():
        if ev.device_type == DeviceType.CUDA and ev.name:  # (kernels / memcpy / memset on the device)
            us = ev.time_range.elapsed_us()
            n, k = tot.get(ev.name, (0.0, 0))
            tot[ev.name] = (n + us, k + 1)
    rows = sorted(((n[:90], round(us / reps, 2), round(k / reps, 1)) for n, (us, k) in tot.items()), key=lambda r: -r[1])
    return rows, round(sum(r[1] for r in rows), 1)


def step_drafter(c):
    """One DFlash-2 round at A = 1 / 4: graph replay (incl. readback), its eager per-op breakdown, the per-kernel GPU
    breakdown of the replay (torch.profiler: torch copies and the walk's torch ops included), and drafter r2's check:
    eager rounds with MG_DRAFTER_R2=0 (the old path) and 1, and the replay, draft the same ids / conf / candidates /
    tree scores bit for bit (greedy and T = 1, a full and a restricted context)."""
    import model
    e = c.eng
    cu = e.m.cuda
    if type(e.dr).__name__ != 'CudaDrafter':
        return False, dict(error=f'no GPU drafter ({type(e.dr).__name__})')
    out, ok = {}, True
    for A in (1, 4):
        if A > e.slots:
            continue
        seqs = [model.Seq(e.pool, ring=e.rings[j], dring=e.drings[j]) for j in range(A)]
        for j, s in enumerate(seqs):  # (synthetic drafter context: the ring's random rows; request 1 restricted)
            s.dlo, s.dn = (3000 if j == 1 else 0), 4096
        items = [(s, 1000 + j, 0.0, 0, 0) for j, s in enumerate(seqs)]
        rnd = lambda: e.dr.draft(items, 15)  # noqa: E731
        rnd()
        key = next(b for b in cu.buckets if b >= A)
        replay = wall_us(c, rnd, 10 if c.gpu else 1) if key in cu.dgraphs else None
        kern, ksum = _kernels(c, rnd, 5) if key in cu.dgraphs else ([], 0.0)
        with NoGraph(cu.dgraphs, key):
            calls = timed(c, rnd, 3 if c.gpu else 1)
            eager = wall_us(c, rnd, 3 if c.gpu else 1)
        tot = {}
        for n, us in calls:
            tot[n] = tot.get(n, 0.0) + us
        same = {}
        for temp in (0.0, 1.0):
            its = [(s, 1000 + j, temp, 11 + j, 5 + j) for j, s in enumerate(seqs)]
            got = {}
            keep = os.environ.get('MG_DRAFTER_R2')  # (the run's own setting: --tag drafter_old runs with 0)
            for tag, r2 in (('old', '0'), ('new', '1')):
                os.environ['MG_DRAFTER_R2'] = r2
                try:
                    with NoGraph(cu.dgraphs, key):
                        got[tag] = e.dr.draft(its, 15)
                finally:
                    if keep is None:
                        os.environ.pop('MG_DRAFTER_R2', None)
                    else:
                        os.environ['MG_DRAFTER_R2'] = keep
            got['replay'] = e.dr.draft(its, 15) if key in cu.dgraphs else got['new']  # (the graph of this run's setting)

            def eq(x, y):
                return all(a.ids == b.ids and a.conf == b.conf and torch.equal(a.cand, b.cand) and
                           (a.z is None) == (b.z is None) and (a.z is None or torch.equal(a.z, b.z)) for a, b in zip(x, y))
            same[f'T={temp}'] = dict(new_eq_old=eq(got['new'], got['old']), replay_eq_old=eq(got['replay'], got['old']))
            ok &= all(same[f'T={temp}'].values())
        out[f'A={A}'] = dict(replay_ms=None if replay is None else round(replay / 1e3, 3), eager_ms=round(eager / 1e3, 3),
                             ops_sum_ms=round(sum(us for _, us in calls) / 1e3, 3), launches=len(calls),
                             by_op_ms={n: round(v / 1e3, 3) for n, v in sorted(tot.items(), key=lambda x: -x[1])},
                             replay_kernels_us=ksum, replay_kernel_launches=round(sum(k for *_, k in kern), 1),
                             kernels=kern[:40], drafts_r2_eq_old=same)
        for s in seqs:
            e.pool.release(s.tbl)
        print(f'  drafter A={A}: {out[f"A={A}"]["replay_ms"]} ms replay ({ksum:.0f} us of kernels, '
              f'{out[f"A={A}"]["replay_kernel_launches"]} launches), {out[f"A={A}"]["eager_ms"]} eager; '
              f'drafts r2 == old: {same}', flush=True)
        for n, us, k in kern[:14]:
            print(f'    {us:8.1f} us  x{k:5.1f}  {n}', flush=True)
    return ok, out


def step_prefill(c):
    import model
    e = c.eng
    out = {}
    # perf round 3: 2,040-row chunks (510 attention CTAs = 3 waves on 170 SMs) next to 2,048 (512 = 3.01)
    # (sparse r3: MG_PROF_PREFILL_CTX = comma list of contexts, 2,040-row chunks only: the 1M cost split)
    cx = [int(x) for x in os.environ.get('MG_PROF_PREFILL_CTX', '').split(',') if x]
    for n, ctx in ([(2040, x) for x in cx] if cx and c.gpu else
                   [(n, ctx) for n in ((2048, 2040) if c.gpu else (128, 120))
                    for ctx in ((0, 32768, 131072) if c.gpu else (0, 1024))]):
        gs = wa._synthetic(c, 1, ctx)
        s = model.Seq(e.pool, e.rings[0])
        s.tbl.t[:len(gs[0].seq.tbl.t)].copy_(gs[0].seq.tbl.t.long())
        g = model.Rows(s, ctx, list(range(1000, 1000 + n)), logits='last')
        fwd = lambda: e.m.forward([g])  # noqa: E731
        fwd()
        calls = timed(c, fwd, 2 if c.gpu else 1)
        r = summarize(c, calls)
        r['eager_ms'] = round(wall_us(c, fwd, 2 if c.gpu else 1) / 1e3, 3)
        r['tok_s'] = round(n / (r['eager_ms'] / 1e3))
        out[f'chunk {n} at {ctx}'] = r
        print(f'  prefill {n} at {ctx}: {r["eager_ms"]} ms ({r["tok_s"]} tok/s); top: '
              + ', '.join(f'{k} {v}' for k, v in list(r['by_op_ms'].items())[:5]), flush=True)
    return True, out


def step_trace(c):
    from torch.profiler import ProfilerActivity, profile
    e = c.eng
    cu = e.m.cuda
    ctx = 131072 if c.gpu else 4096
    if ctx >= e.max_ctx:
        return True, dict(skipped=f'context {ctx} >= max_ctx')
    gs = wa._synthetic(c, 1, ctx)
    e.m.forward(gs)
    key = cu.last[:2]
    wa.sync(c)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if c.gpu else [])
    with profile(activities=acts) as prof:
        for _ in range(3):
            e.m.forward(gs)
        wa.sync(c)
        with NoGraph(cu.graphs, key):
            e.m.forward(gs)
        wa.sync(c)
    path = TRACE if c.gpu else os.path.join(c.tiny, 'gpu_profile_trace.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prof.export_chrome_trace(path)
    return True, dict(path=os.path.relpath(path, ROOT), events=len(prof.events()))


def step_tree(c):
    """Tree spec cost on the plain path (after window A's 10.74 -> 11.44 ms short B = 1 regression): the graph-
    replayed W = 1 step (no tmask: the plain coop kernels), then eager B = 1 steps at W = 1 / 16 with the backend's
    tree flag off vs on (W = 16 on: linear masks 1, 11, 111, ... through tmask = the TREE kernel instantiations):
    step and attention ms, and the logits of on == off bit for bit (a linear mask reads keys in place)."""
    import model
    e = c.eng
    cu = e.m.cuda
    ctxs = {'short': 512, '32k': 32768} if c.gpu else {'short': 64}
    reps = 5 if c.gpu else 1
    out, ok = {}, True
    out['short W=1 graph'] = _decode_case(c, wa._synthetic(c, 1, ctxs['short']), 'tree: plain decode short W=1', reps)
    for name, ctx in ctxs.items():
        for W in (1, 16):
            lg = {}
            for tree in (0, 15):
                gs = wa._synthetic(c, 1, ctx)
                g = gs[0]
                g.hids = g.ids = list(range(1000, 1000 + W))
                g.logits = 'all' if W > 1 else 'last'
                if tree and W > 1:
                    g.tree = (list(range(W)), [(1 << (r + 1)) - 1 for r in range(W)])
                keep, cu.tree = cu.tree, tree
                try:
                    fwd = lambda: e.m.forward(gs)  # noqa: E731
                    fwd()
                    lg[tree] = g.out.clone()
                    with NoGraph(cu.graphs, cu.last[:2]):
                        calls = timed(c, fwd, reps)
                        t = wall_us(c, fwd, reps) / 1e3
                finally:
                    cu.tree = keep
                att = sum(us for n_, us in calls if n_.startswith('attention:')) / 1e3
                out[f'{name} W={W} tree={tree}'] = dict(eager_ms=round(t, 3), attention_ms=round(att, 3))
                print(f'  tree {name} W={W} tree={tree}: eager {t:.3f} ms, attention {att:.3f} ms', flush=True)
            same = torch.equal(lg[0], lg[15])
            ok &= same
            print(f'  tree {name} W={W}: logits tree on == off: {same}', flush=True)
    return ok, out


FN = {n: globals()['step_' + n] for n, _ in STEPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--tiny')
    ap.add_argument('-k', nargs='*')
    ap.add_argument('--old', action='store_true', help='perf round 1 and 2 switches off (the baseline)')
    ap.add_argument('--r1', action='store_true', help='perf round 2 switches off (round 1 as measured)')
    ap.add_argument('--r3', action='store_true', help='decode r4 switches off (MG_GEMM_WS=0 MG_PDL_EARLY_COMB=1)')
    ap.add_argument('--r4', action='store_true', help='decode r5 switches off (fusions, block quant, x pre-wait)')
    ap.add_argument('--tag', help='write data/gpu_profile_TAG.json (A/B runs under extra env switches)')
    a = ap.parse_args()
    r5_off = dict(MG_QKVG_FUSE='0', MG_ATTN_FCOMB='0', MG_GLUE_QBLK='0', MG_POST_XPRE='0')
    r4_off = dict(MG_GEMM_WS='0', MG_PDL_EARLY_COMB='1')
    r2_off = dict(MG_ATTN_PREFILL_V2='0', MG_ATTN_COOP='1', MG_L2_PF_DEEP_MB='0', MG_PDL_EARLY='1', **r4_off)
    if a.old:  # (read by the extension at every launch and by model.Cuda at load; graphs keep what they captured)
        os.environ.update(r2_off, MG_GLUE_V1='1', MG_ATTN_COOP='0', MG_L2_PF_MB='0', MG_PDL_EARLY='0')
    elif a.r1:
        os.environ.update(r2_off)
    elif a.r3:
        os.environ.update(r4_off)
    elif a.r4:
        os.environ.update(r5_off)
    steps = [(n, t) for n, t in STEPS if not a.k or n in a.k or n == 'load']
    if a.list:
        for n, t in steps:
            print(f'{n:8s} ~{t:4d} s')
        print(f'{len(steps)} steps, ~{sum(t for _, t in steps) / 60:.1f} min on the GPU (one engine load)')
        return 0
    torch.set_num_threads(int(os.environ.get('MG_THREADS', 4)))
    if a.tiny:
        from tests import tiny
        if not os.path.exists(os.path.join(a.tiny, 'config.json')):
            tiny.make(a.tiny)
        if not os.path.exists(os.path.join(a.tiny + '-assistant', 'config.json')):
            tiny.make_drafter(a.tiny + '-assistant')
    else:
        import musegine_ext as me
        if not me.available():
            print(f'SKIP: no GPU or extension not loadable ({me.load_error()})')
            return 0
    c = wa.Ctx(a.tiny)
    res, bad = {}, 0
    with torch.no_grad():
        for n, _ in steps:
            t0 = time.time()
            try:
                ok, r = FN[n](c)
            except Exception as e:
                import traceback
                ok, r = False, dict(exception=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-2000:])
            res[n] = dict(ok=ok, seconds=round(time.time() - t0, 1), result=r)
            print(f'[{"PASS" if ok else "FAIL"}] {n} ({time.time() - t0:.1f} s)'
                  + ('' if ok else f': {json.dumps(r, default=str)[:1500]}'), flush=True)
            bad += not ok
            if not ok and n == 'load':
                break
    v, dft = res.get('verify', {}), res.get('drafter', {})
    if v.get('ok') and dft.get('ok') and not (a.old or a.r1 or a.r3 or a.r4 or a.tag):  # spec perf: spec.py's verify cost table
        vr = v['result']
        draft = dft['result']['A=1']['replay_ms'] / vr['short W=1']['step_ms']
        cpath = os.path.join(a.tiny, 'verify_cost.json') if a.tiny else os.path.join(ROOT, 'data', 'verify_cost.json')
        with open(cpath, 'w') as f:
            json.dump(dict(ratio=vr['ratio'], draft=round(draft, 3), mma_from=vr['mma_from'],
                           note='spec.py: verify step ms (W rows, B = 1) / W = 1 step ms per context; drafter '
                                'round (A = 1) / plain step; mma_from: context from which verify groups use the '
                                '8-warp global attention kernel; tests/gpu_profile.py -k verify drafter'), f, indent=1)
        print(f'verify cost table -> {os.path.relpath(cpath, ROOT)} (draft {draft:.3f})')
    path = os.path.join(a.tiny, 'gpu_profile.json') if a.tiny else OUT
    if a.old or a.r1 or a.r3 or a.r4 or a.tag:
        path = path.replace('.json', f'_{a.tag}.json' if a.tag else '_old.json' if a.old else
                            '_r1.json' if a.r1 else '_r4.json' if a.r4 else '_r3.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=1, default=str)
    print('ALL PASS' if not bad else f'{bad} FAILED', '->', path)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
