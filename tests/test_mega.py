"""Decode megakernel on the CPU (ARCHITECTURE §6 "decode megakernel"; nothing here opens a CUDA context):

- csrc/mega_plan.h compiled as plain C++ (csrc/mega_host_test.cpp): tile ranges partition every GEMV over the CTAs,
  the ring order is a bijection with each warp's chunks ascending, chunk offsets tile the repacked weights; its
  ranges / sequences == mega.py's mirror;
- the plan of the tiny model's bucket (1, 1), recorded from model.Cuda._run: every op of the graph step in order,
  the attention split into body + combine, dependencies sound (every RAW / WAR / WAW pair ordered) and direct
  (<= MEGA_MAXDEP), CTA mappings within the grid, attention parameter slots, the per-layer amax partials;
- mega.simulate (the device protocol: per-CTA task order, counters, thread 0's chunk issue into the ring, exclusive
  attention pausing it): no deadlock and no task before its inputs over random interleavings, CTA counts and ring
  sizes, and an exclusive task only ever starts with an empty ring;
- the engine with MG_MEGA=1 on emulated ops (tests/kemu.py runs mega_step in a simulated order): the bucket (1, 1)
  steps take the megakernel graph and give the same tokens and logits as MG_MEGA=0, with and without the drafter's
  taps, up to the MG_MEGA_CTX gate."""
import os
import random
import shutil
import subprocess

import pytest
import torch

import mega
from tests import tiny
from tests.test_cuda_wiring import dengines, engines, rq  # noqa: F401  (fixtures)
from tests.test_phase2_engine import ids, run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSRC = os.path.join(ROOT, 'csrc')
torch.set_num_threads(4)
need_ck = pytest.mark.skipif(not os.path.isdir(tiny.REAL), reason='checkpoint (tokenizer/config) not downloaded')


# ------------------------------------------------------------------------------------------------ host C++
@pytest.fixture(scope='module')
def host(tmp_path_factory):
    if shutil.which('g++') is None:
        pytest.skip('no g++')
    exe = str(tmp_path_factory.mktemp('mht') / 'mega_host_test')
    subprocess.run(['g++', '-std=c++20', '-O2', '-ffp-contract=off', '-Wall', '-Werror', f'-I{CSRC}',
                    os.path.join(CSRC, 'mega_host_test.cpp'), '-o', exe], check=True)
    return exe


def test_host_checks(host):
    r = subprocess.run([host, 'check'], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == 'ok', r.stderr[-2000:]


def test_python_mirror_matches_host(host):
    out = subprocess.run([host, 'dump'], capture_output=True, text=True, check=True).stdout.split('\n')
    n = 0
    for line in filter(None, out):
        f = line.split()
        v = list(map(int, f[1:]))
        if f[0] == 'range':
            assert mega.mega_range(*v[:4]) == tuple(v[4:]), line
        else:
            assert mega.mega_seq(*v[:4]) == v[4], line
        n += 1
    assert n > 2000


def test_constants_match_headers():
    src = open(os.path.join(CSRC, 'mega_plan.h')).read() + open(os.path.join(CSRC, 'mega.cuh')).read()
    for name, val in (('MEGA_TASK_WARPS', mega.TASK_WARPS), ('MEGA_CH_STEPS', mega.CH_STEPS),
                      ('MEGA_MAXDEP', mega.MAXDEP), ('MEGA_REC', mega.REC), ('MEGA_SLOTS', mega.SLOTS),
                      ('MEGA_PATTN', mega.PATTN), ('MEGA_TMAX', mega.TMAX)):
        assert f'constexpr int {name} = {val};' in src, name
    for name, val in (('MK_GEMV_A16', mega.MK_GEMV_A16), ('MK_TAP', mega.MK_TAP), ('MF_DEP0', mega.MF_DEP0),
                      ('MF_PSLOT', mega.MF_PSLOT), ('MF_NF', mega.MF_NF), ('MF_EXCL', mega.MF_EXCL),
                      ('MF_NEED0', mega.MF_NEED0)):
        assert f'{name} = {val},' in src, name


# ------------------------------------------------------------------------------------------------ plan
@pytest.fixture(scope='module')
def emu_cuda(tmp_path_factory):
    """The tiny model's emulated CUDA backend, attached by an engine (the drafter's tap buffer too)."""
    if not os.path.isdir(tiny.REAL):
        pytest.skip('checkpoint (tokenizer/config) not downloaded')
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    from engine import Engine
    e = Engine(d, edit=edit, pool_tokens=1 << 14, slots=2, cache_dir=None, snap_min=64, threads=4, device='emu',
               drafter='', chunk=4096)
    return e.m.cuda


def _plan(cu, nctas=13, taps=False):
    calls = mega.record(cu, 1, 1)
    return calls, mega.plan(calls, nctas)


def test_plan_is_the_graph_step(emu_cuda):
    cu = emu_cuda
    calls, (pro, ins, nl) = _plan(cu)
    d = cu.d
    assert [n for n, _ in pro] == ['embed_rows', 'prenorm']
    body = [n for n, _ in calls[len(pro):]]
    # every recorded op is an instruction (attention: body + combine), in order, with the call's own arguments
    names = [it.name for it in ins if not (it.name == 'attention' and it.part == 1)]
    assert names == body
    per_layer = ['gemm_w4a16', 'qkvg_post', 'attention', 'attention', 'gemm_w4a16', 'post_edit_residual',
                 'gemm_w4a4', 'down_act_quant', 'gemm_w4a4', 'post_edit_residual']
    assert [it.name for it in ins[:len(per_layer)]] == per_layer
    assert ins[-1].name == 'gemm_w4a16' and ins[-1].kind == mega.MK_GEMV_A16  # lm_head
    kinds = [it.kind for it in ins]
    assert kinds.count(mega.MK_ATTN_C3) == sum(d.glob) and kinds.count(mega.MK_ATTN_RING) == d.layers - sum(d.glob)
    assert kinds.count(mega.MK_COMB) == d.layers and nl == d.layers
    assert sorted(it.pslot for it in ins if it.pslot >= 0) == list(range(d.layers))
    # per-layer amax slices replace the shared workspace in gate|up and down_act_quant (Mega does the swap)
    assert [it.layer for it in ins if it.layer >= 0] == [L for L in range(d.layers) for _ in (0, 1)]


def test_plan_dependencies_sound_and_direct(emu_cuda):
    _, (_, ins, _) = _plan(emu_cuda)
    assert mega.hazards_covered(ins)
    assert all(len(it.deps) <= mega.MAXDEP and all(0 <= i < j for i in it.deps) for j, it in enumerate(ins))
    # direct: no dep is implied by another dep of the same instruction
    anc = []
    for it in ins:
        a = 0
        for i in it.deps:
            a |= anc[i] | (1 << i)
        for i in it.deps:
            assert not any((anc[k] >> i) & 1 for k in it.deps if k != i)
        anc.append(a)


def test_plan_cta_mapping(emu_cuda):
    for nctas in (1, 7, 13, 64, 170):
        try:
            _, (_, ins, _) = _plan(emu_cuda, nctas)
        except mega.Unsupported as e:
            assert nctas < 32 and 'virtual blocks' in str(e)  # (the combine's 32 heads need 32 CTAs... tiny: 4)
            continue
        for it in ins:
            if it.kind in mega.GEMV:
                assert (it.cta0, it.ncta, it.need) == (0, nctas, min(it.items, nctas))
                cover = [mega.mega_range(it.items, it.cta0, it.ncta, c) for c in range(nctas)]
                assert sum(h - lo for lo, h in cover) == it.items
            else:
                assert it.items == it.grid[0] * it.grid[1] * it.grid[2] == it.need and it.cta0 + it.items <= nctas
                assert it.nth in (128, 256) and it.excl == (it.kind in (mega.MK_ATTN_C3, mega.MK_ATTN_RING))
            assert len(it.row()) == mega.MF_NF


def test_mega_object_records(emu_cuda):
    m = mega.Mega(emu_cuda, nctas=13)
    assert m.tab_cpu.shape == (m.n, mega.MF_NF) and m.rec_cpu.shape == (m.n, mega.REC)
    calls = emu_cuda.ops._mega_calls[m.rec_cpu.data_ptr()]
    assert sorted(calls) == list(range(m.n))
    # the gate|up / down_act_quant records point at per-layer slices of the workspace, behind the counters
    amax = [args[8] if name == 'gemm_w4a4' else args[1] for name, _, args in calls.values()
            if (name == 'gemm_w4a4' and args[6] == 1) or name == 'down_act_quant']
    ws0, ws1 = m.ws.data_ptr(), m.ws.data_ptr() + m.ws.numel() * 4
    assert all(ws0 + m.n * 4 <= a.data_ptr() < ws1 for a in amax) and m.zero <= m.ws.numel() * 4
    assert max(m.chunks_per_cta()) - min(m.chunks_per_cta()) <= 0.1 * max(m.chunks_per_cta()) + 64
    # each CTA's task list = exactly the instructions it has work in, ascending; rows carry their deps' needs
    for c in range(m.nctas):
        mine = m.tasks_cpu[c, 1:1 + int(m.tasks_cpu[c, 0])].tolist()
        assert mine == sorted(mine) and all(0 <= i < m.n for i in mine)
        for i, it in enumerate(m.ins):
            lo, hi = mega.mega_range(it.items, it.cta0, it.ncta, c)
            has = hi > lo if it.kind in mega.GEMV else 0 <= c - it.cta0 < it.items
            assert (i in mine) == has
    for it, r in zip(m.ins, m.tab_cpu.tolist()):
        assert [r[mega.MF_NEED0 + d] for d in range(len(it.deps))] == [m.ins[j].need for j in it.deps]


# ------------------------------------------------------------------------------------------------ the scheduler
def test_simulate_random_interleavings(emu_cuda):
    for nctas in (13, 40, 170):
        _, (_, ins, _) = _plan(emu_cuda, nctas)
        tab = [it.row() for it in ins]
        for seed in range(3 if nctas < 100 else 1):
            order = mega.simulate(tab, nctas, seed=seed)
            assert sorted(order) == list(range(len(ins)))
            pos = {i: k for k, i in enumerate(order)}
            assert all(pos[d] < pos[j] for j, it in enumerate(ins) for d in it.deps)


def test_simulate_small_rings_and_odd_grids(emu_cuda):
    _, (_, ins, _) = _plan(emu_cuda, 33)
    tab = [it.row() for it in ins]
    for slots in (1, 2, 8, 15):  # (a ring of one chunk still drains: thread 0 issues while it waits)
        mega.simulate(tab, 33, seed=slots, slots=slots)


def test_simulate_detects_a_bad_plan():
    """A table whose task waits for a later instruction on the same CTA deadlocks; the model says so."""
    r0 = [0] * mega.MF_NF
    r0[mega.MF_KIND], r0[mega.MF_ITEMS], r0[mega.MF_NCTA], r0[mega.MF_NEED] = mega.MK_POST, 1, 1, 1
    r0[mega.MF_GX] = r0[mega.MF_GY] = r0[mega.MF_GZ] = 1
    r1 = list(r0)
    for d in range(mega.MAXDEP):
        r0[mega.MF_DEP0 + d] = r1[mega.MF_DEP0 + d] = -1
    r0[mega.MF_DEP0] = 1
    with pytest.raises(RuntimeError, match='deadlock'):
        mega.simulate([r0, r1], 1)


def test_simulate_exclusive_waits_for_empty_ring():
    """GEMV, exclusive attention, GEMV on one CTA: the second GEMV's chunks never enter the ring before the
    attention is done (simulate asserts the ring is empty when an exclusive task starts)."""
    def row(kind, items, dep, excl=0, ks=0):
        r = [0] * mega.MF_NF
        r[mega.MF_KIND], r[mega.MF_ITEMS], r[mega.MF_NCTA], r[mega.MF_NEED] = kind, items, 1, 1
        r[mega.MF_GX] = r[mega.MF_GY] = r[mega.MF_GZ] = 1
        r[mega.MF_EXCL], r[mega.MF_KS] = excl, ks
        for d in range(mega.MAXDEP):
            r[mega.MF_DEP0 + d] = -1
        r[mega.MF_DEP0] = dep
        return r
    tab = [row(mega.MK_GEMV_A16, 5, -1, ks=104), row(mega.MK_ATTN_RING, 1, 0, excl=1),
           row(mega.MK_GEMV_A16, 7, 1, ks=64)]
    for seed in range(20):
        assert mega.simulate(tab, 1, seed=seed, slots=random.Random(seed).randint(1, 20)) == [0, 1, 2]


# ------------------------------------------------------------------------------------------------ engine (emulated)
def _run_engine(engines, monkeypatch, on, specs, ctx_gate=None, **kw):  # noqa: F811
    monkeypatch.setenv('MG_MEGA', '1' if on else '0')
    if ctx_gate is not None:
        monkeypatch.setenv('MG_MEGA_CTX', str(ctx_gate))
    e = engines('emu', spec=False, slots=2, **kw)
    rs = [rq(e, p, **sp) for p, sp in specs]
    seen = run(e, rs)
    return [r.out for r in rs], [torch.stack(seen[r]) for r in rs], e


@need_ck
def test_emu_mega_equals_graph_path(engines, monkeypatch):  # noqa: F811
    """One request at a time decodes on bucket (1, 1): MG_MEGA=1 replays the megakernel graph for every decode step
    and gives the same tokens and sampled logits rows, bit for bit, as MG_MEGA=0 (greedy and seeded)."""
    specs = [(ids(40, 3), dict(temperature=0.0, max_tokens=7)), (ids(70, 4), dict(temperature=1.0, top_k=20, seed=9,
                                                                                 max_tokens=6))]
    out = []
    for on in (False, True):
        o = []
        for p, sp in specs:  # (one at a time: B = 1)
            toks, lg, e = _run_engine(engines, monkeypatch, on, [(p, sp)])
            o.append((toks, lg))
            cu = e.m.cuda
            assert (cu.mega is not None) == on and (cu.mreplays > 0) == on, (on, cu.mreplays, cu.failed)
            if on:
                assert e.m.cuda.ops.mega_steps >= cu.mreplays
        out.append(o)
    for (ta, la), (tb, lb) in zip(*out):
        assert ta == tb
        assert all(torch.equal(x, y) for x, y in zip(la, lb))


@need_ck
def test_emu_mega_context_gate(engines, monkeypatch):  # noqa: F811
    """Past MG_MEGA_CTX the bucket keeps its ordinary graph (and the tokens don't change)."""
    p, sp = ids(50, 5), dict(temperature=0.0, max_tokens=6)
    toks0, _, _ = _run_engine(engines, monkeypatch, False, [(p, sp)])
    toks1, _, e = _run_engine(engines, monkeypatch, True, [(p, sp)], ctx_gate=52)
    cu = e.m.cuda
    assert toks0 == toks1 and 0 < cu.mreplays < 6 and cu.replays > cu.mreplays


@need_ck
def test_emu_mega_with_drafter_taps(dengines, monkeypatch):  # noqa: F811
    """With the DFlash-2 drafter attached every step writes its 5 bf16 taps (head_norm_rope -> MK_TAP instructions):
    plain decoding under MG_MEGA=1 gives the same tokens, logits rows and tap rows as MG_MEGA=0, and then spec
    decoding (verify buckets W > 1 stay on their graphs) still matches."""
    p = ids(60, 8)
    out = []
    for on in (False, True):
        monkeypatch.setenv('MG_MEGA', '1' if on else '0')
        e = dengines('emu', slots=1)
        e.spec = False
        cu = e.m.cuda
        assert (cu.mega is not None) == on, cu.failed
        if on:
            assert sum(it.kind == mega.MK_TAP for it in cu.mega.ins) == 5
        r = rq(e, p, temperature=0.0, max_tokens=6)
        seen = run(e, [r])
        taps = cu.dtaps[:1].clone()
        e.spec = True
        r2 = rq(e, ids(45, 9), temperature=0.0, max_tokens=8)
        run(e, [r2])
        out.append((r.out, torch.stack(seen[r]), taps, r2.out, cu.mreplays))
    (ta, la, xa, sa, ma), (tb, lb, xb, sb, mb) = out
    assert ta == tb and torch.equal(la, lb) and torch.equal(xa, xb) and sa == sb
    assert ma == 0 and mb >= 5


def test_prefix_bisection_tools(emu_cuda):
    """The window's mismatch bisection: the first k instructions on the (emulated) megakernel == the same calls run
    as the graph path's ops, output for output (here: no first bad instruction)."""
    m = mega.Mega(emu_cuda, nctas=13)
    emu_cuda.pad_meta(1, 1)
    for k in (1, 2, 3, 4, 7, 11, m.n // 2, m.n):
        m.eager_prefix(k)
        want = [t.clone() for t in m.outputs(k - 1)]
        m.run_prefix(k)
        assert all(torch.equal(a, b) for a, b in zip(want, m.outputs(k - 1))), k


def test_trace_report_after_a_step(emu_cuda, monkeypatch):
    """MG_MEGA_TRACE: the per-CTA (instruction, phase) buffer and its report (the window's fault diagnosis)."""
    monkeypatch.setenv('MG_MEGA_TRACE', '1')
    m = mega.Mega(emu_cuda, nctas=13)
    emu_cuda.pad_meta(1, 1)
    m.step()
    rep = m.trace_report()
    assert len(rep) == 1 and 'done' in rep[0] and '(13)' in rep[0]
    m.trace.view(-1, 4)[2] = torch.tensor([5, 9, 3, 1], dtype=torch.int32)
    assert any('WATCHDOG' in line and 'CTAs [2]' in line for line in m.trace_report())


def test_ring_replay_gate_up_real_shapes():
    """Window mega #2: instruction 6 (gate|up, 2,496 tiles x 13 chunks over 170 CTAs, after q|k|v|gate 544 x 13 and
    o 416 x 8 chunks) faulted. The mbarrier-level replay of a CTA's ring: without the issued-chunk guard a warp reads
    a slot whose previous use had not landed (the parity wait cannot tell the phases apart); with it, no violation
    on any CTA's share, over several interleavings and ring sizes."""
    def tiles(items, c):
        lo, hi = mega.mega_range(items, 0, 170, c)
        return hi - lo
    unguarded = 0
    for c in (0, 21, 30, 54, 111, 121, 142, 169):
        base = tiles(544, c) * 13 + tiles(416, c) * 8
        unguarded += bool(mega.ring_replay(tiles(2496, c), 13, base, seed=c, guard=False))
        for seed in range(3):
            assert mega.ring_replay(tiles(2496, c), 13, base, seed=seed) == []
        assert mega.ring_replay(tiles(416, c), 39, base, seed=c, slots=8) == []  # (down, a smaller ring)
    assert unguarded > 0
