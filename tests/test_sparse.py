"""Sparse global attention on the CPU (ARCHITECTURE §6 "sparse global attention"; sparse.py, kref sparse_*,
csrc/sparse.cuh). No CUDA context (run with CUDA_VISIBLE_DEVICES=).

- the host plan: candidates, recent window (incl. verify trees' storage rows), virtual positions, QB units;
- the kernels' selection algorithm (order-preserving keys, radix select, ordered compaction) replayed in numpy ==
  kref.sparse_pick, ties included; kemu's kv_summary == kref.sparse_summary in both pool layouts;
- the torch path: below MG_SPARSE_FROM and with a full budget (MG_SPARSE_FORCE: identity virtual tables) == dense,
  bit for bit; a small budget really drops keys;
- the CUDA path on the tiny model with emulated ops: == the torch path with sparse on (tokens and top-5 logprobs;
  prefill units in several calls, sparse decode graphs, verify rows), full budget == dense, the page-summary hook
  of SSD loads."""
import os

import numpy as np
import pytest
import torch

import kvpool
import model
import sparse
from tests import kemu, kref, tiny
from tests.test_phase2_engine import ids, run

torch.set_num_threads(2)
need_ck = pytest.mark.skipif(not os.path.isdir(tiny.REAL), reason='checkpoint (tokenizer/config) not downloaded')
SMALL = dict(MG_SPARSE='1', MG_SPARSE_FROM='512', MG_SPARSE_PAGES='1', MG_SPARSE_SINK='1', MG_SPARSE_RECENT='256',
             MG_SPARSE_QB='64')


def _env(mp, **kv):
    for k in [k for k in os.environ if k.startswith('MG_SPARSE')]:
        mp.delenv(k)
    for k, v in kv.items():
        mp.setenv(k, v)


# ------------------------------------------------------------------------------------------------ host plan
def test_plan_rules(monkeypatch):
    _env(monkeypatch, MG_SPARSE='1', MG_SPARSE_FROM='1', MG_SPARSE_PAGES='3', MG_SPARSE_RECENT='300')
    cf = sparse.cfg()
    g = np.random.default_rng(0)
    for _ in range(3000):
        c = int(g.integers(0, 6000))
        a = c + int(g.integers(0, 400))
        b = a + int(g.integers(0, 64))
        kmax = b + int(g.integers(0, 64))
        p = sparse.plan(a, b, c, kmax, cf)
        rs = min(max(a - 300, 0) // 256, c // 256)
        if p is None:
            assert rs - min(1, rs) <= 3
            continue
        assert (p.rs, p.ns, p.nc, p.k) == (rs, min(1, rs), rs - min(1, rs), 3) and p.nc > 3
        assert p.D == (p.nc - p.k) * 256 and p.rs * 256 <= min(a - 300 + 255, c)  # every own-chunk key is recent
        assert p.re == kmax // 256 + 1 and p.vlen == p.ns + p.k + p.re - p.rs
        assert a - p.D >= (p.ns + p.k) * 256  # a row's virtual position lands in the recent region
    assert sparse.plan(70000, 70000, 70000, 70000, sparse.Cfg(True, 65536, 10 ** 6, 1, 2048, 128, False)) is None
    full = sparse.plan(70000, 70000, 70000, 70000, sparse.Cfg(True, 65536, 10 ** 6, 1, 2048, 128, True))
    assert full.k == full.nc and full.D == 0  # MG_SPARSE_FORCE with a full budget: the identity virtual table
    assert sparse.plan(70000, 70000, 70000, 70000, sparse.Cfg(True, 80000, 1, 1, 2048, 128, False)) is None
    _env(monkeypatch, MG_SPARSE_QB='12')
    with pytest.raises(AssertionError):
        sparse.cfg()


def test_eager_units_and_tables():
    for pos0, n, qb in ((0, 2040, 128), (300, 7, 64), (130, 300, 64), (4096, 4096, 512)):
        us = sparse.eager_units(pos0, n, qb)
        assert us[0][0] == 0 and us[-1][1] == n and all(a[1] == b[0] for a, b in zip(us, us[1:]))
        assert all((pos0 + r0) % qb == 0 for r0, _ in us[1:]) and all(r1 - r0 <= qb for r0, r1 in us)
    p = sparse.Plan(1, 6, 2, 7, 9, 4 * 256)
    pages = list(range(100, 110))
    assert sparse.vtable(pages, p, [1, 4]) == [100, 102, 105, 107, 108]
    ix = sparse.key_index(p, [1, 4], 2100)
    assert ix == [(0, 256), (512, 768), (1280, 1536), (1792, 2101)]
    assert sum(b - a for a, b in ix) == 2101 - p.D
    assert sparse.touched(250, 300) == [(0, 256), (1, 256), (2, 38)] and sparse.touched(512, 1) == [(2, 1)]


# ------------------------------------------------------------------------------------------------ kernel algorithm
def _key(f):
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    return np.where(u & 0x80000000, ~u & 0xffffffff, u | 0x80000000).astype(np.uint64)


def _pick_kernel(s, k):
    """sparse_pick_kernel's algorithm: 32-step radix select of the k-th key, then per-thread contiguous chunks with
    exclusive scans of (> tau, == tau) counts, the first k - #gt ties kept in index order."""
    key, nc = _key(s), len(s)
    tau = 0
    if k < nc:
        for b in range(31, -1, -1):
            c = tau | (1 << b)
            if int((key >= c).sum()) >= k:
                tau = c
    E = (nc + 1023) // 1024
    gt = np.array([int((key[i * E:i * E + E] > tau).sum()) for i in range(1024)])
    eq = np.array([int((key[i * E:i * E + E] == tau).sum()) for i in range(1024)])
    pgt, peq = np.cumsum(gt) - gt, np.cumsum(eq) - eq
    need, out = k - gt.sum(), [None] * k
    for t in range(1024):
        at, pe = pgt[t] + min(peq[t], need), peq[t]
        for i in range(t * E, min(nc, t * E + E)):
            e = key[i] == tau
            if key[i] > tau or (e and pe < need):
                out[at] = i
                at += 1
            pe += e
    assert None not in out
    return out


def test_pick_algorithm_equals_kref():
    g = torch.Generator().manual_seed(3)
    for nc, k, ties in ((5, 2, False), (100, 100, False), (1000, 17, True), (4096, 256, True), (2500, 1, True),
                        (8192, 4000, True), (3000, 64, False)):
        ub = torch.randn(4, nc, generator=g) * 30
        if ties:
            ub = (ub / 8).round() * 8  # many equal bounds, several pages at each head's max
        want = kref.sparse_pick(ub, k)
        s = (ub - ub.amax(1, keepdim=True)).amax(0)
        assert (s <= 0).all() and not torch.signbit(s[s == 0]).any()
        assert _pick_kernel(s.numpy(), k) == want.tolist(), (nc, k)
        if ties:
            order = sorted(range(nc), key=lambda i: (-float(s[i]), i))[:k]
            assert sorted(order) == want.tolist()
    f = np.array([-np.inf, -3.5, -0.0, 0.0, 1e-30, 2.0, np.inf], np.float32)
    assert (np.diff(_key(f).astype(np.int64)) >= 0).all() and _key(f).min() > 0


def test_score_tile_to_unit_map():
    """sparse_score_kernel finds a tile's unit by binary search for the last unit whose first tile <= t; units that
    are skipped (0 rows) or empty share their neighbour's first tile and must never be picked."""
    g = np.random.default_rng(1)
    for _ in range(500):
        n = int(g.integers(1, 40))
        tiles = [0 if g.random() < 0.3 else int(g.integers(1, 6)) for _ in range(n)]
        t0 = np.concatenate([[0], np.cumsum(tiles)[:-1]])
        for t in range(sum(tiles)):
            lo, hi = 0, n - 1
            while lo < hi:
                mid = (lo + hi + 1) >> 1
                lo, hi = (mid, hi) if t0[mid] <= t else (lo, mid - 1)
            assert tiles[lo] > 0 and t0[lo] <= t < t0[lo] + tiles[lo]


def test_pick_per_kv_head():
    """kref.sparse_pick(nkv=2): each kv head's pick over its own q heads == the shared pick on that half."""
    g = torch.Generator().manual_seed(4)
    ub = torch.randn(3, 8, 500, generator=g)
    ph = kref.sparse_pick(ub, 37, 2)
    assert ph.shape == (2, 37)
    for h in range(2):
        assert torch.equal(ph[h], kref.sparse_pick(ub[:, 4 * h:4 * h + 4], 37))


def test_scores_and_pool_contract():
    """kref.sparse_scores == the bound's definition per page; the pooled row is the fp32 row sum / n; the bound is >=
    every key's q.k in the page (Quest)."""
    g = torch.Generator().manual_seed(5)
    k = torch.randn(4 * 256, 2, 128, generator=g)
    km = kref.sparse_summary(k)
    q = torch.randn(9, 8, 128, generator=g).to(torch.bfloat16)
    qv = kref.sparse_pool(q)[0]
    assert (qv - q.float().sum(0) / 9).abs().max() < 1e-5
    q4 = kref.sparse_pool(q, 4)  # (sub-queries: rows 0-3, 4-7, 8)
    assert q4.shape == (3, 8, 128) and torch.equal(q4[2], q[8].float()) and torch.equal(q4[0], kref.sparse_pool(q[:4])[0])
    mid = kref.sparse_scores(qv, km, 1)
    assert torch.allclose(mid, (qv[:, None] * ((km[None, :, :, 0] + km[None, :, :, 1]) / 2).repeat_interleave(4, 2)
                                .permute(0, 2, 1, 3)[0]).sum(-1), rtol=1e-4, atol=1e-3)
    ub = kref.sparse_scores(qv, km)
    for h in range(8):
        kv = h // 4
        dots = (k[:, kv] @ qv[h]).view(4, 256)
        assert (ub[h] + 1e-3 >= dots.max(1).values).all()
        want = torch.maximum(qv[h] * km[:, kv, 0], qv[h] * km[:, kv, 1]).sum(1)
        assert torch.allclose(ub[h], want, rtol=1e-5, atol=1e-4)


def test_kemu_summary_equals_kref():
    g = torch.Generator().manual_seed(9)
    pk = torch.randint(0, 256, (4 * 256, 13, 2, 64), generator=g, dtype=torch.uint8)
    pks = torch.randint(0x28, 0x40, (4 * 256, 13, 2, 8), generator=g, dtype=torch.uint8)
    for lm in (False, True):
        a, b = (pk, pks) if not lm else (pk.view(4, 256, 13, 2, 64).transpose(1, 2).contiguous(),
                                         pks.view(4, 256, 13, 2, 8).transpose(1, 2).contiguous())
        km = torch.zeros(4, 13, 2, 2, 128, dtype=torch.bfloat16)
        kemu.Emu()._kv_summary(a, b, torch.tensor([[1, 256], [3, 256], [0, 256], [2, 0]], dtype=torch.int32), km)
        for page in (1, 3):
            for gl in (0, 5, 12):
                k = kref.nvfp4_dequant(pk[page * 256:(page + 1) * 256, gl], pks[page * 256:(page + 1) * 256, gl]
                                       .view(torch.float8_e4m3fn))
                want = kref.sparse_summary(k)[0]
                assert torch.equal(km[page, gl].float(), want) and torch.equal(want.to(torch.bfloat16).float(), want)
        assert not km[2].any() and not km[0].any()


def test_pool_load_calls_summary_hook(tmp_path):
    """kvpool._load_pages reports the pages it loaded from SSD (on_pages), so the CUDA path summarizes them."""
    pool = kvpool.KVPool(4096, 'cpu', wid='w', cache_dir=str(tmp_path))
    keys = torch.arange(1000, 1000 + 3 * 256)
    tbl = pool.new_table()
    assert pool.reserve(tbl, len(keys))
    for t in pool.t.values():
        kvpool._u8(t).random_(0, 200)
    pool.persist(tbl, keys, len(keys))
    pool.flush()
    pool.release(tbl)
    pool2 = kvpool.KVPool(4096, 'cpu', wid='w', cache_dir=str(tmp_path))
    seen = []
    pool2.on_pages = seen.extend
    t2, n = pool2.match(keys, 3)
    assert n == 3 * 256 and sorted(p for p, _ in seen) == sorted(t2.pages) and all(v == 256 for _, v in seen)


# ------------------------------------------------------------------------------------------------ torch path
@pytest.fixture(scope='module')
def tiny_model(tmp_path_factory):
    if not os.path.isdir(tiny.REAL):
        pytest.skip('checkpoint (tokenizer/config) not downloaded')
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    from ref import load_edit
    return model.Model(d, load_edit(edit))


def _logits(m, p, chunk):
    pool = kvpool.KVPool(8192, 'cpu', wid='x', cache_dir=None)
    s = m.seq(pool)
    assert pool.reserve(s.tbl, len(p) + 4)
    out = []
    for a in range(0, len(p), chunk):
        g = model.Rows(s, a, p[a:a + chunk], logits='all')
        m.forward([g])
        out.append(g.out)
    for i in range(3):  # decode rows (buffered groups: a unit per row)
        g = model.Rows(s, len(p) + i, [5000 + i], logits='last')
        g.buffered = True
        m.forward([g])
        out.append(g.out)
    return torch.cat(out)


@need_ck
def test_torch_full_budget_and_below_from_equal_dense(tiny_model, monkeypatch):
    p = ids(1400, 11)
    _env(monkeypatch)
    dense = _logits(tiny_model, p, 300)
    _env(monkeypatch, **dict(SMALL, MG_SPARSE_PAGES='100000', MG_SPARSE_FORCE='1'))
    assert torch.equal(_logits(tiny_model, p, 300), dense)  # identity virtual tables, every unit through the gather
    _env(monkeypatch, **dict(SMALL, MG_SPARSE_FROM='100000'))
    assert torch.equal(_logits(tiny_model, p, 300), dense)
    _env(monkeypatch, **SMALL)
    sp = _logits(tiny_model, p, 300)
    assert torch.equal(sp[:512], dense[:512]) and not torch.equal(sp, dense)  # (rows below FROM stay dense)


# ------------------------------------------------------------------------------------------------ CUDA path (emulated)
@pytest.fixture(scope='module')
def engines(tmp_path_factory):
    if not os.path.isdir(tiny.REAL):
        pytest.skip('checkpoint (tokenizer/config) not downloaded')
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    from engine import Engine

    def mk(dev, **kw):
        return Engine(d, edit=edit, pool_tokens=1 << 14, slots=kw.pop('slots', 4), cache_dir=kw.pop('cache', None),
                      snap_min=64, threads=2, device=dev, drafter='', chunk=4096, **kw)
    return mk


def _rq(e, p, **sp):
    from engine_api import Prompt, Request, Sampling
    mt, pred = sp.pop('max_tokens', 8), sp.pop('pred', None)
    return Request(Prompt(list(p)), e.tok, max_tokens=mt, sp=Sampling(**dict(dict(seed=7, temperature=0.0), **sp)),
                   raw=True, prediction=pred)


def _outs(engines, dev, specs, chunk=300, **kw):
    """-> ([tokens], [logprob events], engine): greedy / seeded tokens + top-5 logprobs (device-sampled rows never
    reach Engine.sample, so the logprobs carry the logits)."""
    e = engines(dev, **kw)
    rs = [_rq(e, p, **dict(sp, logprobs=5)) for p, sp in specs]
    lps = [[] for _ in rs]
    for i, r in enumerate(rs):
        r.emit = lambda k, ev, i=i: lps[i].append(ev)
    run(e, rs, chunk=chunk)
    return [r.out for r in rs], lps, e


SPECS = [(ids(1500, 21), dict(max_tokens=8)), (ids(1300, 22), dict(max_tokens=8, temperature=1.0, seed=3))]


@need_ck
def test_emu_sparse_equals_cpu(engines, monkeypatch):
    """Sparse on (small budget): the emulated CUDA path's tokens and logits == the torch path's; prefill units ran in
    several attention calls, decode steps replayed the sparse graphs, summaries were written every step."""
    _env(monkeypatch, **SMALL)
    a = _outs(engines, 'cpu', SPECS)
    b = _outs(engines, 'emu', SPECS)
    assert a[0] == b[0] and a[1] == b[1]
    c = b[2].m.cuda
    assert c.sp and c.sgraphs and c.replays > 0
    assert c.ops.calls.get('sparse_select', 0) > 0 and c.ops.calls.get('kv_summary', 0) > 0
    _env(monkeypatch)
    d = _outs(engines, 'cpu', SPECS)
    assert d[0] != a[0] or d[1] != a[1]  # (the budget dropped keys)


@need_ck
@pytest.mark.parametrize('heads', ['0', '1'])
def test_emu_sparse_variants_equal_cpu(engines, monkeypatch, heads):
    """sparse r2 selection variants (16-row sub-queries, the centre score, a proportional budget, 2 sink pages, a
    longer recent window) and r3's per-kv-head page sets: the emulated CUDA path == the torch path."""
    _env(monkeypatch, **dict(SMALL, MG_SPARSE_SUB='16', MG_SPARSE_SCORE='1', MG_SPARSE_FRAC='0.3', MG_SPARSE_SINK='2',
                             MG_SPARSE_RECENT='300', MG_SPARSE_HEADS=heads))
    a = _outs(engines, 'cpu', SPECS)
    b = _outs(engines, 'emu', SPECS)
    assert a[0] == b[0] and a[1] == b[1]
    assert b[2].m.cuda.ops.calls.get('sparse_select', 0) > 0


@need_ck
def test_emu_sparse_full_budget_equals_dense(engines, monkeypatch):
    """MG_SPARSE_FORCE with a budget above every candidate count: every unit goes through the selection op and the
    virtual tables (identity) -> the dense tokens and logits bit for bit."""
    _env(monkeypatch)
    a = _outs(engines, 'emu', SPECS)
    _env(monkeypatch, **dict(SMALL, MG_SPARSE_PAGES='100000', MG_SPARSE_FORCE='1'))
    b = _outs(engines, 'emu', SPECS)
    assert a[0] == b[0] and a[1] == b[1]
    assert b[2].m.cuda.ops.calls.get('sparse_select', 0) > 0


@need_ck
def test_emu_sparse_verify_rows_equal_plain(engines, monkeypatch):
    """Verify rows (copy drafts of the plain output, 16 / 32 rows a step) each select their own pages, as the plain
    decode row at that position does: spec == plain with sparse on."""
    _env(monkeypatch, **SMALL)
    plain = _outs(engines, 'emu', SPECS, spec=False)
    specs = [(p, dict(sp, pred=list(o))) for (p, sp), o in zip(SPECS, plain[0])]
    b = _outs(engines, 'emu', specs)
    assert b[0] == plain[0]
    assert max(w for (_, w) in b[2].m.cuda.sgraphs) >= 16


@need_ck
def test_emu_sparse_disk_restore(engines, monkeypatch, tmp_path):
    """A kept chat restored from SSD (pages loaded -> on_pages -> kv_summary) continues as on the torch path."""
    _env(monkeypatch, **SMALL)
    from engine_api import Prompt, Request, Sampling
    p, out = ids(1500, 31), []
    for dev in ('cpu', 'emu'):
        res = []
        for turn in range(2):
            e = engines(dev, cache=str(tmp_path / dev))
            pr = p + ids(30, 40)[1:] if turn else p
            r = Request(Prompt(list(pr), keep=True), e.tok, max_tokens=4, sp=Sampling(seed=7, temperature=0.0),
                        raw=True)
            run(e, [r], chunk=300)
            res.append((r.out, r.cached))
            e.close()
        out.append(res)
    assert out[0] == out[1] and out[1][1][1] > 0


@need_ck
def test_emu_sparse_tree_spec_equals_plain(monkeypatch, tmp_path_factory):
    """The drafter's trees with sparse on: tree rows select from their own positions (pos0 + depth) and read their
    storage rows (pos0 + row) through the recent window; accepted K / V moves resummarize the pages they land in
    (tree_move -> on_pages). Tokens and every sampled logits row == spec off."""
    import spec
    from engine import Engine
    from tests import test_cuda_wiring as W
    if not os.path.isdir(tiny.DRAFTER):
        pytest.skip('drafter checkpoint (config) not downloaded')
    _env(monkeypatch, **SMALL)
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tinyd')))
    tiny.make_drafter(d + '-assistant')

    def mk(dev, **kw):  # (test_cuda_wiring's dengines)
        tree, old = kw.pop('tree', 0), spec.TREE
        spec.TREE = tree
        try:
            return Engine(d, edit=edit, pool_tokens=1 << 14, slots=4, cache_dir=None, snap_min=64, threads=2,
                          device=dev, chunk=4096, **kw)
        finally:
            spec.TREE = old
    specs = [(ids(1300, 51), dict(temperature=0.0, max_tokens=16)),
             (ids(1100, 52), dict(temperature=1.0, top_k=50, top_p=0.9, seed=11, max_tokens=14))]
    ref = W._plain(mk, specs)
    e, toks, rows = W._tree_run(mk, specs)
    W._same(ref, (toks, rows))
    assert e.m.cuda.sp and e.m.cuda.ops.calls.get('sparse_select', 0) > 0 and e.m.cuda.sgraphs


def test_engine_shapes_emulated(monkeypatch):
    """tests/gpu_kernels.py's 'sparse engine shapes' case on the CPU (emulated ops, a scaled context): the real
    backend's meta buffer / tables / workspaces through Cuda._gattn: 16-byte aligned int4 regions, full budget ==
    dense, plain and r2-variant budgets run, decode graph == eager."""
    from tests import gpu_kernels as G
    _env(monkeypatch)
    res = G.sparse_engine_checks('cpu', kemu.Emu(), 20000, 200, 1 << 16, Bs=(1, 3), budgets=('16', '4'))
    bad = [r for r in res if not r[1]]
    assert not bad and len(res) > 20, bad
