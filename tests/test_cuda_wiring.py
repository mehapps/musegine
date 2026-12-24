"""CUDA wiring on the CPU (ARCHITECTURE §6 "cuda wiring"): everything about model.py's CUDA backend and the engine's
CUDA pieces that doesn't need a GPU. Nothing here opens a CUDA context (run with CUDA_VISIBLE_DEVICES=).

- the backend imports and builds its dispatch table (emulated ops; the real extension's schemas in a subprocess);
- weight repacking (tests/kemu.repack_np, which the emulated repack op runs) == csrc/index.h's gather (host_test, the
  C++ the repack kernel compiles; its tile orders are checked against the MMA fragment layouts by host_test selftest)
  on the real weight shapes;
- workspace sizing == the ARCHITECTURE §4 budget lines; VRAM plan and pool sizing; startup check messages;
- the CUDA path itself on the tiny model with kref-emulated ops (device='emu': schema / dtype / contiguity checks on
  every op call, recorded fake CUDA graphs, device sampling): the same tokens as the CPU torch path, greedy and
  seeded, batched with padded buckets, verify rows (copy drafts) with grammar masks up front, host-sampling fallbacks
  (penalties), logprobs / logit bias / min_tokens, a prefill longer than the ring, park / restore;
- CudaHostIO's buffer lifetime / deferred frees with injected allocators."""
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest
import torch

import grammar
import kvpool
import model
import spec
from engine_api import Prompt, Request, Sampling
from tests import kemu, tiny
from tests.test_phase2_engine import ids, run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSRC = os.path.join(ROOT, 'csrc')
torch.set_num_threads(4)
need_ck = pytest.mark.skipif(not os.path.isdir(tiny.REAL), reason='checkpoint (tokenizer/config) not downloaded')


# ------------------------------------------------------------------------------------------------ dispatch table
def test_constants_match_extension():
    import musegine_ext as me
    for n in ('EPI_PLAIN', 'EPI_SWIGLU', 'EPI_SOFTCAP', 'GEMM_AUTO', 'GEMM_DECODE', 'GEMM_CUDA_CORE', 'GEMM_PREFILL',
              'GEMM_PF_DEEP', 'GEMM_WS', 'GEMM_WS_ON', 'GEMM_SKINNY', 'ROWS_PLAIN', 'ROWS_SWIGLU', 'ATTN_GLOBAL', 'ATTN_SLIDING', 'G_GLOBAL', 'G_SLIDING'):
        assert getattr(model, n) == getattr(me, n), n
    assert (model.REPACK_W4A4, model.REPACK_W4A16) == (me.REPACK_W4A4, me.REPACK_W4A16)
    # verify rows never clobber a live ring slot: a step writes storage rows [P, P + W) and its rows read sliding keys
    # back to P - 2047, so W + 2047 <= R (spec r8: the 64-row bucket fills the 64-row margin exactly; garbage rows of a
    # rejected round alias positions below every later window)
    assert model.R - kvpool.W >= max(model.BUCKETS_W)


def test_dispatch_table_emulated():
    t = model.dispatch_table(kemu.Emu())
    assert set(t) == set(model.DISPATCH)

    class Short:
        def __getattr__(self, n):
            if n == 'qkvg_post':
                raise AttributeError(n)
            return lambda *a: None
    with pytest.raises(RuntimeError, match='qkvg_post'):
        model.dispatch_table(Short())


def test_dispatch_table_real_extension():
    """The built .so (cu132 libs, no CUDA context): every op the backend dispatches to is registered, with the
    argument list tests/kemu.py checks every emulated call against."""
    lib = [os.path.join(ROOT, 'third_party/cuda-13.2/nvidia/cu13/lib'), os.path.join(ROOT, 'third_party/torch-cu132-lib')]
    import musegine_ext
    if musegine_ext.so_path() is None or not all(os.path.isdir(d) for d in lib):
        pytest.skip('extension not built / cu132 libs absent')
    code = ('import json, torch, musegine_ext as m, model\n'
            'assert m.load_error() is None, m.load_error()\n'
            'model.dispatch_table(m.ops)\n'
            'print(json.dumps({n: [a.name for a in getattr(torch.ops.musegine, n).default._schema.arguments] '
            'for n in set(model.DISPATCH.values())}))\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LD_LIBRARY_PATH=os.pathsep.join(lib))
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    real = json.loads(r.stdout.strip().splitlines()[-1])
    sch = kemu.schemas()
    for n, args in real.items():
        assert args == [a for a, *_ in sch[n]], (n, args, sch[n])


# ------------------------------------------------------------------------------------------------ repack
@pytest.fixture(scope='module')
def host_test(tmp_path_factory):
    if shutil.which('g++') is None:
        pytest.skip('no g++')
    exe = str(tmp_path_factory.mktemp('ht') / 'host_test')
    subprocess.run(['g++', '-std=c++20', '-O2', '-ffp-contract=off', '-Wall', '-Werror', f'-I{CSRC}',
                    os.path.join(CSRC, 'host_test.cpp'), '-o', exe], check=True)
    return exe


# (name, N, K, a4, swiglu): q|k|v|gate, o_proj, gate|up (interleaved), down, the tiny model's shapes
SHAPES = [('qkvg', 8704, 6656, False, False), ('o_proj', 6656, 4096, False, False),
          ('gate|up', 39936, 6656, True, True), ('down', 6656, 19968, True, False),
          ('tiny gate|up', 1024, 256, True, True), ('tiny o_proj', 256, 512, False, False)]


@pytest.mark.parametrize('name,N,K,a4,swiglu', SHAPES, ids=[s[0] for s in SHAPES])
def test_repack_matches_index_h(host_test, tmp_path, name, N, K, a4, swiglu):
    g = np.random.default_rng(N + K)
    for kind, rb in ((0 if a4 else 2, K // 2), (1 if a4 else 3, K // 16)):
        src = g.integers(0, 256, (N, rb), dtype=np.uint8)
        mp, half = (1, N // 2) if swiglu else (0, 0)
        src.tofile(tmp_path / 's.u8')
        subprocess.run([host_test, 'repack', str(kind), str(K), str(mp), str(half), str(rb), str(tmp_path / 's.u8'),
                        str(tmp_path / 'd.u8')], check=True)
        want = np.fromfile(tmp_path / 'd.u8', dtype=np.uint8).reshape(N, rb)
        got = kemu.repack_np(src, kind, K, mp, half)
        assert np.array_equal(got, want), (name, kind)
        assert np.array_equal(np.sort(got, axis=None), np.sort(src, axis=None))  # a permutation of the bytes
        del src, want, got


def test_emulated_repack_inverts():
    """The emulated GEMM reads repacked weights back through the inverse gather: W4A4 (plain + gate|up) and W4A16."""
    e = kemu.Emu()
    g = torch.Generator().manual_seed(0)
    for N, K, a4, sw in ((512, 256, True, True), (256, 512, False, False), (64, 192, True, False)):
        c = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.uint8)
        s = torch.randint(0x20, 0x50, (N, K // 16), generator=g, dtype=torch.uint8)
        pc, ps = torch.empty_like(c), torch.empty_like(s)
        kind = 0 if a4 else 2
        mp, half = (1, N // 2) if sw else (0, 0)
        e.repack(c, pc, kind, K, mp, half)
        e.repack(s, ps, kind + 1, K, mp, half)
        assert not torch.equal(pc, c)
        uc, us = e._w4(pc, ps, K, a4, sw)
        assert torch.equal(uc, c) and torch.equal(us.view(torch.uint8), s)


# ------------------------------------------------------------------------------------------------ sizing
D = model.Dims(H=6656, layers=52, nh=32, nkv=2, hd=128, ffn=19968, vocab=202048, window=2048, qk_scale=3.87, eps=1e-5,
               post_eps=1e-8, out_mult=0.196, softcap=20.0, theta=5e5, glob=(), VW=1536, VL=50, VH=16, VFFN=8960,
               vfull=frozenset())


def test_workspace_matches_doc_budget():
    """§4 'prefill workspace, 8k-row step: fp32 residual 218 MB + q/gate/attn-out 200 MB + SwiGLU bf16 327 MB', and
    the default configuration (chunk 2048 + 8 slots x 32 verify rows, 1M context) within the §4 lines 'prefill
    workspace 0.8 GiB' + 'decode buffers + CUDA graphs 0.4-0.5 GiB' (decode logits included)."""
    n = 8192
    assert round(n * D.H * 4 / 1e6) == 218
    assert round(n * 3 * D.nh * D.hd * 2 / 1e6, -1) == 200
    assert round(n * D.ffn * 2 / 1e6) == 327
    ws = model.workspace_bytes(D, 2048 + 8 * 32, 8 * 32, (1 << 20) // (model.kref.SPLIT * model.G_GLOBAL) + 1)
    logits = 8 * 32 * D.vocab * 4
    assert ws['rows'] <= 0.8 * 2 ** 30, ws
    assert ws['part'] + logits <= 0.5 * 2 ** 30, (ws, logits)


def test_attn_variants_table(tmp_path):
    """perf round 3: the coop / coop2 crossover table (tests/gpu_kernels.py --bench writes it, model.py reads it):
    default before a measurement, null = never, a bucket B takes the largest measured B <= B."""
    from tests import gpu_kernels as gk

    assert model.load_attn_variants(str(tmp_path / 'missing.json')) == model.COOP2_DEFAULT
    d = model.COOP2_DEFAULT
    assert [model.coop2_from(d, b) for b in (1, 2, 3, 8)] == [1 << 19, 1 << 17, 1 << 17, 1 << 17]
    ms = {32768: (10, 12), 131072: (20, 19), 262144: (40, 41), 524288: (80, 60), 1 << 20: (160, 100)}
    assert gk.crossover(ms) == 524288  # (faster at 128k, but not at every larger context)
    assert gk.crossover({32768: (1, 2)}) is None and gk.crossover({32768: (2, 1), 65536: (3, 2)}) == 32768
    p = tmp_path / 'attn_variants.json'
    p.write_text(json.dumps({'coop2_from': {'1': None, '2': 131072, '4': 65536}}))
    t = model.load_attn_variants(str(p))
    assert [model.coop2_from(t, b) for b in (1, 2, 3, 4, 8)] == [model.COOP2_NEVER, 131072, 131072, 65536, 65536]


def test_vram_plan_and_pool_sizing():
    """31.8 GiB usable - weights (§4: text 13.18 + embed / lm_head 1.41 + vision 1.61 + DFlash-2 drafter 1.74 GiB) -
    context / slack 0.8 GiB, then the workspaces, rings, decode buffers, the cuda drafter's rings / tap buffer /
    round workspaces: the default 2M-token pool fits with the 2 GiB margin (window A's check: >= 1.5 GiB free)."""
    import types

    import engine
    usable, weights = 31.8 * 2 ** 30, (13.18 + 1.41 + 1.61 + 1.74) * 2 ** 30
    free = usable - weights - 0.8 * 2 ** 30
    ws = model.workspace_bytes(D, 2048 + 4 * 32, 4 * 32, (1 << 20) // (model.kref.SPLIT * model.G_GLOBAL) + 1)
    dr = types.SimpleNamespace(H=6656, ffn=19968, nq=32, nkv=8, hd=128, group=16, L=5)
    db = model.drafter_bytes(dr, 4, 2048 + 4 * 32, 4)
    assert db['rings'] == 5 * model.R * 20480  # §4 'drafter ring' 20,480 B per position
    reserve = ws['rows'] + ws['part'] + 5 * model.R * 39 * 1024 + 4 * 32 * D.vocab * 4 + engine.GRAPH_RESERVE + \
        sum(db.values())
    n = engine.size_pool(free, reserve)
    assert n == engine.POOL_DEFAULT and n % kvpool.PAGE == 0
    assert free - reserve - n * kvpool.KV_BYTES >= 1.5 * 2 ** 30
    assert engine.size_pool(free, reserve, want=1 << 22) < 1 << 22  # capped by what fits
    with pytest.raises(RuntimeError, match='not enough VRAM'):
        engine.size_pool(3 * 2 ** 30, 2 * 2 ** 30)


@pytest.mark.skipif(not os.path.isdir(tiny.REAL), reason='real checkpoint headers not downloaded')
def test_weight_bytes_from_headers():
    import engine
    m = model.Model.__new__(model.Model)
    m.w = model.Weights(tiny.REAL)
    b = engine.weight_bytes(m)
    assert 17.2e9 < b < 17.6e9, b  # §7: text 14.157 + embed / lm_head 2 x 0.756 + ViT 1.592 + adapter 0.138 GB
    if os.path.isdir(tiny.DRAFTER):
        assert 1.85e9 < engine.weight_bytes(m, tiny.DRAFTER) - b < 1.89e9  # §7 DFlash-2 drafter 1.870 GB


def test_startup_checks():
    import engine
    with pytest.raises(RuntimeError, match='did not load'):
        engine.check_device(ImportError('x'), True, (12, 0))
    with pytest.raises(RuntimeError, match='no CUDA device'):
        engine.check_device(None, False, (0, 0))
    with pytest.raises(RuntimeError, match='sm_90'):
        engine.check_device(None, True, (9, 0))
    engine.check_device(None, True, (12, 0))
    assert engine.resolve_device('auto') == 'cpu'  # (CUDA_VISIBLE_DEVICES=)


# ------------------------------------------------------------------------------------------------ host I/O
class FakeEvent:
    def __init__(self):
        self.done = True

    def record(self, s):
        pass

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


def test_cuda_host_io_lifetime():
    import engine
    live, freed, bufs = {}, [], {}

    def alloc(n):
        b = ctypes.create_string_buffer(n)
        p = ctypes.addressof(b)
        bufs[p], live[p] = b, n
        return p

    def free(p):
        freed.append(p)
        live.pop(p)
    io = engine.CudaHostIO('cpu', alloc=alloc, free=free, stream=object(), event=FakeEvent)
    b = io.empty(1000)
    assert b.numel() == 1000 and list(live.values()) == [1000]          # exact size, no rounding
    v = b[10:20]
    del b
    gc.collect()
    assert not freed                                                    # a view keeps the buffer
    del v
    gc.collect()
    assert len(freed) == 1 and not live                                 # last view gone: freed once
    x = {'a': torch.arange(12, dtype=torch.float32).view(3, 4), 'b': torch.ones(5, dtype=torch.uint8)}
    out, ready = io.to_host(x)
    assert ready(False) and ready(True) and all(torch.equal(out[k], x[k]) for k in x)
    p = next(iter(live))
    holder = [out]
    del out

    def drop():
        holder.clear()
        gc.collect()
    t = threading.Thread(target=drop)
    t.start()
    t.join()
    assert p not in freed and io.deferred == [p]                        # never freed on another thread
    io.poll()
    assert p in freed and not io.deferred
    dst = torch.zeros(4)
    io.to_device(dst, torch.arange(4.0))
    assert torch.equal(dst, torch.arange(4.0))


# ------------------------------------------------------------------------------------------------ the CUDA path, emulated
@pytest.fixture(scope='module')
def engines(tmp_path_factory):
    if not os.path.isdir(tiny.REAL):
        pytest.skip('checkpoint (tokenizer/config) not downloaded')
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    from engine import Engine

    def mk(dev, **kw):
        return Engine(d, edit=edit, pool_tokens=1 << 14, slots=kw.pop('slots', 6), cache_dir=kw.pop('cache', None),
                      snap_min=64, threads=4, device=dev, drafter='', chunk=kw.pop('chunk', 4096), **kw)
    return mk


def rq(eng, p, max_tokens=8, cons=None, raw=True, prediction=None, stop_ids=(), keep=False, **sp):
    return Request(Prompt(list(p), keep=keep), eng.tok, max_tokens=max_tokens, sp=Sampling(**dict(dict(seed=7), **sp)),
                   raw=raw, cons=cons, prediction=prediction, stop_ids=stop_ids)


def both(engines, specs, chunk=4096, **kw):
    """Run the same requests on the CPU torch path and the emulated CUDA path -> ([cpu reqs], [emu reqs], emu eng)."""
    out = []
    for dev in ('cpu', 'emu'):
        e = engines(dev, **kw)
        rs = [rq(e, p, **sp) for p, sp in specs]
        run(e, rs, chunk=chunk)
        out.append((rs, e))
    return out[0][0], out[1][0], out[1][1]


@need_ck
def test_emu_equals_cpu_batched(engines):
    """5 requests on 6 slots (buckets 6 / 4 / 3 with padded requests as they finish), greedy and seeded (top-k /
    top-p, min-p), logit bias + min_tokens on the device, penalties on the host: identical tokens; the decode graphs
    replayed; device and host sampling both used."""
    specs = [(ids(40 + 9 * i, 30 + i), sp) for i, sp in enumerate([
        dict(temperature=0.0), dict(temperature=1.0, top_k=40, top_p=0.75, seed=11),
        dict(temperature=0.5, min_p=0.125, seed=12, bias={5000: 30.0}, min_tokens=3),
        dict(temperature=1.0, repetition=1.25, presence=0.5, seed=13), dict(temperature=0.0, max_tokens=3)])]
    for _, sp in specs:
        sp.setdefault('max_tokens', 10)
    a, b, e = both(engines, specs, chunk=96)
    assert [r.out for r in a] == [r.out for r in b]
    c = e.m.cuda
    assert c.replays > 0 and c.eager > 0, (c.replays, c.eager)
    assert e.samp.rows > 0 and e.samp.host > 0
    assert 5000 in b[2].out  # (the bias really went through the device row)


@need_ck
def test_emu_verify_rows_and_grammar(engines):
    """Copy drafts (prediction = the plain output) verified 16 / 32 rows at a time, a json_object grammar request
    whose verify rows get their masks up front, logprobs from the device: == plain decoding on the CPU path."""
    cpu = engines('cpu', spec=False)
    p = ids(60, 4)
    ts = grammar.compile_turn(cpu.tok, response_format={'type': 'json_object'}, think_budget=0)
    plain = [rq(cpu, p, max_tokens=24, temperature=0.0, raw=False, cons=grammar.Turn(ts)),
             rq(cpu, ids(50, 5), max_tokens=20, temperature=0.0, logprobs=3)]
    run(cpu, plain)
    emu = engines('emu')
    rs = [rq(emu, p, max_tokens=24, temperature=0.0, raw=False, cons=grammar.Turn(ts), prediction=list(plain[0].out)),
          rq(emu, ids(50, 5), max_tokens=20, temperature=0.0, logprobs=3, prediction=list(plain[1].out))]
    lps = [[], []]
    for i, r in enumerate(rs):
        r.emit = lambda k, ev, i=i: lps[i].append(ev)
    run(emu, rs)
    assert [r.out for r in rs] == [r.out for r in plain]
    assert emu.m.cuda.replays > 0 and emu.samp.host == 0 and emu.samp.rows >= 20
    assert max(w for (_, w) in emu.m.cuda.graphs) >= 16
    assert rs[1].stats.get('finish_reason') == plain[1].stats.get('finish_reason')


@need_ck
def test_emu_long_prefill_and_restore(engines, tmp_path):
    """A 2,300-token prompt in one chunk (longer than the 2,112-row ring: scratch_to_ring takes the last R rows) and
    in chunks of 300, then a warm turn restored from the GPU park: the same tokens as the CPU path."""
    p = ids(2300, 1)
    for chunk in (4096, 300):
        a, b, _ = both(engines, [(p, dict(temperature=0.0, max_tokens=3))], chunk=chunk)
        assert a[0].out == b[0].out
    out = []
    for dev in ('cpu', 'emu'):
        e = engines(dev)
        r1 = Request(Prompt(list(p), keep=True), e.tok, max_tokens=3, sp=Sampling(seed=7, temperature=0.0), raw=True)
        run(e, [r1])
        r2 = Request(Prompt(list(p) + ids(40, 9), keep=True), e.tok, max_tokens=4, sp=Sampling(seed=7, temperature=0.0),
                     raw=True)
        run(e, [r2])
        out.append((r1.out, r2.out, r2.cached))
    assert out[0] == out[1] and out[1][2] > 0


@need_ck
def test_emu_graph_replay_equals_eager(engines):
    """MG_GRAPHS=0 (eager decode steps only) gives the same tokens as graph replays."""
    specs = [(ids(30, 3), dict(temperature=1.0, seed=5, max_tokens=6)), (ids(20, 4), dict(temperature=0.0, max_tokens=6))]
    outs = []
    for graphs in (True, False):
        e = engines('emu')
        if not graphs:
            e.m.cuda.graphs.clear()
        rs = [rq(e, p, **sp) for p, sp in specs]
        run(e, rs)
        outs.append(([r.out for r in rs], e.m.cuda.replays))
    assert outs[0][0] == outs[1][0] and outs[0][1] > 0 and outs[1][1] == 0


@need_ck
def test_emu_long_rows_attend_one_request_at_a_time(engines, monkeypatch):
    """A decode row needing more global key groups than its bucket holds (window A perf: J per bucket, sized to the
    partials buffer) runs the decode block's global attention one request at a time: the CPU path's tokens."""
    monkeypatch.setattr(model, 'G_GLOBAL', 1)  # (512-key groups: these prompts already need 2)
    specs = [(ids(700, 21), dict(temperature=0.0, max_tokens=5)),
             (ids(600, 22), dict(temperature=1.0, seed=3, max_tokens=5))]
    cpu = engines('cpu')
    a = [rq(cpu, p, **sp) for p, sp in specs]
    run(cpu, a)
    e = engines('emu')
    c = e.m.cuda
    c.jb = {k: 1 for k in c.jb}
    b = [rq(e, p, **sp) for p, sp in specs]
    run(e, b)
    assert [r.out for r in a] == [r.out for r in b]
    assert c.replays == 0 and c.eager > 0


@need_ck
def test_emu_vision_equals_cpu(tmp_path, monkeypatch):
    """The CUDA ViT path (dequant per layer, one q|k|v GEMM, rope + set attention, residual / GELU epilogues, video
    pool, pixel shuffle, adapter, weightless norm) == Model.vision's kref path, an image and a 3-pair video, the video
    also in passes of one frame pair (VIT_PATCHES)."""
    d, _ = tiny.make(str(tmp_path / 't'))
    cpu, emu = model.Model(d), model.Model(d, device='emu')
    g = torch.Generator().manual_seed(1)
    for grid, video in (((1, 4, 6), False), ((3, 4, 4), True)):
        px = torch.rand(grid[0] * grid[1] * grid[2], 1176, generator=g)
        want = cpu.vision(px, grid, video)
        assert torch.equal(emu.vision(px, grid, video), want)
        if video:
            monkeypatch.setattr(model, 'VIT_PATCHES', 16)
            assert torch.equal(emu.vision(px, grid, video), want)


# ------------------------------------------------------------------------------------------------ cuda drafter
# The DFlash-2 drafter on the CUDA path (dflash2.CudaDrafter, model.Cuda *_drafter / _draft_run / _walk_run /
# _extend_run) against the CPU path's RingDrafter: the same drafts (ids and the gate's conf), the same accepted tokens
# and the same logits rows the sampler saw, bit for bit, under emulated ops.
@pytest.fixture(scope='module')
def dengines(tmp_path_factory):
    if not (os.path.isdir(tiny.REAL) and os.path.isdir(tiny.DRAFTER)):
        pytest.skip('checkpoints (tokenizer/config) not downloaded')
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tinyd')))
    tiny.make_drafter(d + '-assistant')
    from engine import Engine

    def mk(dev, **kw):
        tree, old = kw.pop('tree', 0), spec.TREE  # (tree spec: the backend reads spec.TREE at load; off by default)
        spec.TREE = tree
        try:
            return Engine(d, edit=edit, pool_tokens=1 << 14, slots=kw.pop('slots', 4), cache_dir=kw.pop('cache', None),
                          snap_min=64, threads=4, device=dev, chunk=kw.pop('chunk', 4096), **kw)
        finally:
            spec.TREE = old
    return mk


def drun(eng, reqs, chunk=4096):
    """test_phase2_engine.run that also sees device-sampled rows and every drafter round. -> ({request: [logits rows
    the sampler used, in order]}, [[(draft ids, conf) per request] per round], [restricted-context round flags])."""
    seen, drafts, short = {}, [], []
    orig, real = type(eng).sample, eng.dr.draft if eng.dr is not None else None

    def spy(r, x):
        seen.setdefault(r, []).append(x.clone())
        return orig(r, x)

    def draft(items, k):
        short.append(any(s.dlo > max(0, s.dn - 2047) for s, *_ in items))
        ds = real(items, k)
        drafts.append([(d.ids, d.conf) for d in ds])
        return ds
    eng.sample = spy
    if real is not None:
        eng.dr.draft = draft
    if eng.samp is not None:
        stash, run0, take0 = {}, eng.samp.run, eng._take_dev

        def srun(rows):
            c = eng.m.cuda
            W = c.last[1]
            for r, d, ids_, g in rows:
                if getattr(g, 'buffered', False):
                    b = g.brow * W + len(ids_) - len(d) - 1
                    stash[id(r)] = c.logits_buf[b:b + len(d) + 1].clone()  # (before the sampler processes them)
            return run0(rows)

        def take(r, d, res):
            n = take0(r, d, res)
            seen.setdefault(r, []).extend(stash.pop(id(r))[:n])
            return n
        ttake0 = eng._take_tree

        def ttake(r, d, par, sample):  # (tree spec: the kept path's rows)
            rows = ttake0(r, d, par, sample)
            st = stash.pop(id(r))
            seen.setdefault(r, []).extend(st[j] for j in rows)
            return rows
        eng.samp.run, eng._take_dev, eng._take_tree = srun, take, ttake
    for i, r in enumerate(reqs):
        r.slot = i
        eng.start(r)
    todo, dec = list(reqs), []
    while todo or dec:
        pf = todo[0] if todo else None
        eng.step(pf, chunk, [r for r in dec if not r.done])
        if pf is not None and (pf.a >= len(pf.ids) or pf.done):
            todo.pop(0)
            dec.append(pf)
        dec = [r for r in dec if not r.done]
    for r in reqs:
        assert r.err is None, r.err
        eng.finish(r)
    del eng.sample
    if real is not None:
        del eng.dr.draft
    if eng.samp is not None:
        del eng.samp.run, eng._take_dev, eng._take_tree
    return seen, drafts, short


def dboth(dengines, specs, chunk=4096, cache=None, setup=None, **kw):
    """The same requests on the CPU path (RingDrafter) and the emulated CUDA path (CudaDrafter): equal tokens, drafts
    and logits rows. setup(eng, dev) runs first (warm turns). -> emu engine, its drafts, restricted-round flags."""
    out = []
    for dev in ('cpu', 'emu'):
        e = dengines(dev, cache=None if cache is None else os.path.join(cache, dev), **kw)
        if setup is not None:
            setup(e, dev)
        rs = [rq(e, p, **{k: v() if callable(v) else v for k, v in sp.items()}) for p, sp in specs]  # (cons: fresh)
        seen, drafts, short = drun(e, rs, chunk=chunk)
        out.append(([r.out for r in rs], [seen[r] for r in rs], drafts, short, e))
    (ta, la, da, sa, _), (tb, lb, db, sb, e) = out
    assert type(e.dr).__name__ == 'CudaDrafter' and type(out[0][4].dr).__name__ == 'RingDrafter'
    assert ta == tb, (ta, tb)
    assert da == db and len(da) > 0, (len(da), len(db))
    assert sa == sb
    for x, y in zip(la, lb):
        assert len(x) == len(y) and all(torch.equal(u, v) for u, v in zip(x, y))
    return e, db, sb


@need_ck
def test_emu_drafter_equals_cpu(dengines):
    """Greedy, seeded T = 1 (top-k / top-p: coupled Gumbel draws on the device), logprobs, a json_object grammar
    request (masks up front), batched in padded buckets with a prefill chunk riding along: drafts, tokens and logits
    rows == the CPU path; drafter rounds and extends replay their graphs; verify rows sampled on the device."""
    tok = dengines('cpu', spec=False).tok
    ts = grammar.compile_turn(tok, response_format={'type': 'json_object'}, think_budget=0)
    specs = [(ids(150, 1), dict(temperature=0.0, max_tokens=14)),
             (ids(90, 2), dict(temperature=1.0, top_k=50, top_p=0.9, seed=11, max_tokens=14)),
             (ids(60, 4), dict(temperature=0.0, max_tokens=16, raw=False, cons=lambda: grammar.Turn(ts))),
             (ids(300, 3), dict(temperature=0.7, seed=5, logprobs=2, max_tokens=10))]
    e, drafts, _ = dboth(dengines, specs, chunk=96)
    c = e.m.cuda
    assert c.dreplays > 0 and c.ereplays > 0 and e.samp.rows > 0, (c.dreplays, c.ereplays, e.samp.rows)
    assert max(len(x) for x in drafts) >= 2  # (several requests in one round)
    assert not [k for k in c.failed if k[0] in ('draft', 'extend')], c.failed


@need_ck
def test_emu_drafter_park_and_disk_restore(dengines, tmp_path):
    """Warm turns: a GPU park with the drafter window (prompt end and end of generation), then SSD states in fresh
    engines: the prompt-end state with 'dwin' and a mid-prompt snapshot without it (the drafter context restarts at
    S, so its rounds see fewer than 2047 context rows: the CTA's first key comes from the dummy row). == CPU path."""
    p1, suf, big = ids(300, 5), ids(30, 6)[1:], ids(900, 12)
    first = {}

    def turn1(e, dev):
        r = rq(e, p1, keep=True, max_tokens=12, min_tokens=5, bias={200001: 1e4}, temperature=0.0)
        c0 = rq(e, big, keep=True, max_tokens=1)
        drun(e, [r])
        drun(e, [c0])
        first[dev] = r.out
    e, _, _ = dboth(dengines, [(p1 + suf, dict(temperature=0.0, max_tokens=8))], setup=turn1)
    assert first['cpu'] == first['emu'] and all('dwin' in pk.state for pk in e.parked)
    e, _, _ = dboth(dengines, [(p1 + first['emu'] + suf, dict(seed=4, temperature=1.0, max_tokens=8))], setup=turn1)
    d = str(tmp_path)

    def spill(e, dev):  # (p1 ends by length: no end-of-generation state dominates its prompt-end park)
        drun(e, [rq(e, p1, keep=True, max_tokens=2)])
        drun(e, [rq(e, big, keep=True, max_tokens=1)])
        e.pool.release_parked()
        e.pool._evict(len(e.pool.evict))
        e.pool.flush()
        e.pool.close()
    for dev in ('cpu', 'emu'):
        spill(dengines(dev, cache=os.path.join(d, dev), snap_every=256), dev)
    for prompt, S, dwin in ((p1 + suf, 300, True), (big[:800] + suf, 768, False)):
        def check(e, dev, prompt=prompt, dwin=dwin):
            st = e.pool.restore(e._ckeys(rq(e, prompt)))[2]
            assert ('dwin' in st) == dwin
        e, drafts, short = dboth(dengines, [(prompt, dict(seed=5, max_tokens=6))], cache=d, setup=check,
                                 snap_every=256)
        assert any(short) != dwin, short  # (no drafter window: the restricted-context rounds ran)
        e.pool.close()


@need_ck
def test_emu_drafter_graphs_equal_eager(dengines):
    """Drafter round / extend graphs cleared (eager): the same drafts and tokens as their graph replays."""
    specs = [(ids(120, 7), dict(temperature=0.0, max_tokens=10)), (ids(80, 8), dict(seed=3, max_tokens=10))]
    got = []
    for graphs in (True, False):
        e = dengines('emu')
        c = e.m.cuda
        if not graphs:
            c.dgraphs.clear()
            c.egraphs.clear()
        rs = [rq(e, p, **sp) for p, sp in specs]
        _, drafts, _ = drun(e, rs)
        got.append(([r.out for r in rs], drafts, c.dreplays, c.ereplays, c.deager))
    (ta, da, ra, ea_, _), (tb, db, rb, eb, xb) = got
    assert ta == tb and da == db and ra > 0 and ea_ > 0 and rb == eb == 0 and xb > 0


def test_emu_drafter_r2_equals_old(dengines, monkeypatch):
    """drafter r2 (ARCHITECTURE §8 "drafter r2"): the old round (MG_DRAFTER_R2=0: separate norm / copy ops, three
    head_norm_rope + copies, torch walk, one-stage top-16) and the new one draft the same ids / conf and emit the same
    tokens, batched, greedy and seeded, graphs and eager, with the tree's lattice scores on."""
    specs = [(ids(120, 7), dict(temperature=0.0, max_tokens=10)), (ids(80, 8), dict(seed=3, max_tokens=10)),
             (ids(60, 9), dict(temperature=0.7, seed=4, max_tokens=8))]
    got = []
    for r2 in ('0', '1'):
        monkeypatch.setenv('MG_DRAFTER_R2', r2)
        e = dengines('emu', tree=15)
        rs = [rq(e, p, **sp) for p, sp in specs]
        _, drafts, _ = drun(e, rs)
        got.append(([r.out for r in rs], drafts, e.m.cuda.ops.calls.get('drafter_walk', 0),
                    e.m.cuda.ops.calls.get('drafter_resnorm', 0)))
    (ta, da, wa_, na), (tb, db, wb, nb) = got
    assert ta == tb and da == db
    assert wa_ == na == 0 and wb > 0 and nb > 0  # (the old path ran none of the new ops, the new path ran them)


# Tree spec (ARCHITECTURE §8 "tree spec"): verify rows of a draft tree on the emulated CUDA path. Every token and every
# logits row the sampler used equals plain decoding's (spec off): a tree row's attention reads the context plus its
# own path (tmask -> index.h tree_key), RoPE at its depth, K / V at anchor + row, the kept path moved into place.
TREE_SPECS = [(ids(150, 1), dict(temperature=0.0, max_tokens=14)),
              (ids(90, 2), dict(temperature=1.0, top_k=50, top_p=0.9, seed=11, max_tokens=14)),
              (ids(300, 3), dict(temperature=0.7, seed=5, logprobs=2, min_tokens=6, max_tokens=12))]


def _plain(dengines, specs, chunk=96):
    e = dengines('emu', spec=False)
    rs = [rq(e, p, **sp) for p, sp in specs]
    seen, _, _ = drun(e, rs, chunk=chunk)
    return [r.out for r in rs], [seen[r] for r in rs]


def _tree_run(dengines, specs, chunk=96, **kw):
    e = dengines('emu', tree=15, **kw)
    rs = [rq(e, p, **sp) for p, sp in specs]
    seen, _, _ = drun(e, rs, chunk=chunk)
    return e, [r.out for r in rs], [seen[r] for r in rs]


def _same(a, b):
    (ta, la), (tb, lb) = a, b
    assert ta == tb, (ta, tb)
    for x, y in zip(la, lb):
        assert len(x) == len(y) and all(torch.equal(u, v) for u, v in zip(x, y))


@need_ck
def test_emu_tree_spec_equals_plain(dengines):
    """The drafter's own best-first trees (spec.tree over the walk's lattice scores, greedy / seeded Gumbel), batched
    with a prefill riding along: tokens and logits rows == spec off."""
    ref = _plain(dengines, TREE_SPECS)
    e, toks, rows = _tree_run(dengines, TREE_SPECS)
    assert e.m.cuda.tree == 15 and e.m.cuda.ops.calls.get('attention', 0) > 0
    _same(ref, (toks, rows))


@need_ck
def test_emu_tree_spec_off_branch_paths(dengines, monkeypatch):
    """Oracle trees that put the true continuation behind decoys (row != depth for every kept node, siblings and
    decoy subtrees in between): long kept paths through masks with gaps, K / V moved into place every round, the
    drafter context extended from the kept rows; tokens and logits rows == spec off; a warm second turn on the moved
    K / V (GPU park) == a cold one."""
    turn1 = (ids(200, 10), dict(temperature=0.0, max_tokens=14, min_tokens=7, bias={200001: 1e4}))  # ends on EOS
    ref = _plain(dengines, TREE_SPECS)
    ref1 = _plain(dengines, [turn1])
    full = [list(p) + t for (p, _), t in zip(TREE_SPECS + [turn1], ref[0] + ref1[0])]
    cur = {}
    take0 = spec.Spec.take

    def take(self, d, plan):
        cur['sp'] = self
        return take0(self, d, plan)

    def oracle(cand, S, n, chain=(), z=None, gram=None, cal=None, cut=None):
        a = cur['sp'].look
        L, ctx = a.L, a.a[:a.L].tolist()
        fut = next((f[L:] for f in full if f[:L] == ctx), [])
        ids_, par, dep = [], [], []

        def add(t, p):
            ids_.append(int(t)); par.append(p); dep.append(0 if p < 0 else dep[p] + 1)
            return len(ids_) - 1
        if not fut:
            return [7], [-1], [0]
        x = add(fut[0] + 1, -1)       # a decoy subtree first
        add(fut[0] + 2, x)
        node = -1
        for k, t in enumerate(fut):
            if len(ids_) + 2 > n:
                break
            if k % 2:
                add(t + 3, node)          # a decoy sibling before the true child
            node = add(t, node)
        return ids_, par, dep
    monkeypatch.setattr(spec.Spec, 'take', take)
    monkeypatch.setattr(spec, 'tree', oracle)
    monkeypatch.setattr(spec.Gate, 'want', lambda self: True)
    monkeypatch.setattr(spec.Gate, 'pick', lambda self, conf, cap: (setattr(self, 'here', 1e9), min(cap, len(conf)))[1])
    moves = []
    mv0 = model.tree_move
    monkeypatch.setattr(model, 'tree_move', lambda s, p0, m: (moves.append(len(m)), mv0(s, p0, m))[1])
    e, toks, rows = _tree_run(dengines, TREE_SPECS)
    _same(ref, (toks, rows))
    assert sum(moves) >= 10 and max(moves) >= 3, moves  # (kept paths of several off-diagonal rows)
    # warm == cold on the moved K / V: turn 2 restores turn 1's end-of-generation park (a GPU park)
    warm = dengines('emu', tree=15)
    n0 = len(moves)
    r1 = rq(warm, turn1[0], keep=True, **turn1[1])
    drun(warm, [r1], chunk=96)
    assert r1.out == ref1[0][0] and sum(moves[n0:]) >= 3, (r1.out, ref1[0][0], moves[n0:])
    p2 = list(turn1[0]) + r1.out + ids(20, 9)[1:]
    sp2 = dict(temperature=0.0, max_tokens=8)
    r2 = rq(warm, p2, **sp2)
    drun(warm, [r2], chunk=96)
    assert r2.cached > len(turn1[0]), r2.cached
    cold = dengines('emu', spec=False)
    r3 = rq(cold, p2, **sp2)
    drun(cold, [r3], chunk=96)
    assert r2.out == r3.out, (r2.out, r3.out)


@need_ck
def test_emu_tree_spec_grammar_equals_plain(dengines):
    """Host + tools spec: grammar requests (a json_object answer; a forced tool call, whose header and call text the
    grammar forces) verify trees over their grammar states (refused candidates pruned, forced runs inserted, every row
    masked by its own path's state on the device), greedy and seeded, batched with an unconstrained tree request:
    tokens and logits rows == spec off, and the grammar requests really verified trees."""
    tok = dengines('cpu', spec=False).tok
    tj = grammar.compile_turn(tok, response_format={'type': 'json_object'}, think_budget=0)
    tc = grammar.compile_turn(tok, {'get_weather': {'type': 'object', 'properties': {'city': {'type': 'string'}}}},
                              'get_weather', max_tokens=40, think_budget=0)
    specs = [(ids(60, 4), dict(temperature=0.0, max_tokens=16, raw=False, cons=lambda: grammar.Turn(tj))),
             (ids(80, 6), dict(temperature=1.0, top_k=50, seed=11, max_tokens=24, raw=False,
                               cons=lambda: grammar.Turn(tc))),
             (ids(150, 1), dict(temperature=0.0, max_tokens=12))]

    def mk(r):
        return {k: v() if callable(v) else v for k, v in r.items()}
    e = dengines('emu', spec=False)
    rs = [rq(e, p, **mk(sp)) for p, sp in specs]
    seen, _, _ = drun(e, rs, chunk=96)
    ref = ([r.out for r in rs], [seen[r] for r in rs])
    trees = []
    take0 = spec.Spec.take

    def take(self, d, plan):
        out = take0(self, d, plan)
        if self.gram is not None:
            trees.append((self.tree is not None, self.last and self.last[0]))
        return out
    spec.Spec.take = take
    try:
        e = dengines('emu', tree=15)
        rs = [rq(e, p, **mk(sp)) for p, sp in specs]
        seen, _, _ = drun(e, rs, chunk=96)
    finally:
        spec.Spec.take = take0
    _same(ref, ([r.out for r in rs], [seen[r] for r in rs]))
    assert any(t for t, _ in trees) and any(k == 'jump' for _, k in trees), trees
    assert e.samp.host == 0  # (every grammar row sampled on the device with its path's mask)


@need_ck
def test_emu_proj_fp8(engines, monkeypatch):
    """prefill perf r3: MG_PROJ_FP8=1 sends the eager rows' q|k|v|gate / o_proj through act_quant8 + gemm_w4a16_x8
    (schema-checked, kref numerics; dc / dg as scratch) while decode steps replay their graphs (W4A16, untouched);
    flag off calls neither op. Tokens may differ from flag off (new numerics), so only that it runs."""
    e = engines('emu')
    run(e, [rq(e, ids(50, 3), max_tokens=4, temperature=0.0)], chunk=96)
    assert 'gemm_w4a16_x8' not in e.m.cuda.ops.calls
    monkeypatch.setenv('MG_PROJ_FP8', '1')
    e = engines('emu')
    rs = [rq(e, ids(130, 4), max_tokens=6, temperature=0.0), rq(e, ids(40, 5), max_tokens=6, temperature=0.0)]
    run(e, rs, chunk=96)
    c = e.m.cuda
    assert c.ops.calls.get('act_quant8', 0) > 0 and c.ops.calls.get('gemm_w4a16_x8', 0) > 0
    assert all(len(r.out) == 6 for r in rs) and c.replays > 0


@need_ck
@pytest.mark.parametrize('adapt_t', [False, True])
def test_emu_tree_spec_adapt_equals_plain(dengines, monkeypatch, adapt_t):
    """spec r5 (MG_SPEC_ADAPT=1): a lone greedy request builds calibrated 31-node trees that the per-round cut verifies
    as 32 or 16 rows (forced to alternate here, so both buckets run), a seeded one keeps the old shape (spec r7,
    MG_SPEC_ADAPT_T=1: the seeded one takes the cut too, uncalibrated): tokens and logits rows == spec off, alone."""
    specs = [[(ids(150, 1), dict(temperature=0.0, max_tokens=40))],
             [(ids(90, 2), dict(temperature=1.0, top_k=50, top_p=0.9, seed=11, max_tokens=14))]]
    refs = [_plain(dengines, s) for s in specs]
    sizes, calls = [], [0]

    def cut(val, ctx=0):
        calls[0] += 1
        m = len(val) if calls[0] % 2 else min(15, len(val))
        sizes.append(m)
        return m
    monkeypatch.setattr(spec, 'ADAPT', True)
    monkeypatch.setattr(spec, 'ADAPT_T', adapt_t)
    monkeypatch.setattr(spec, 'adapt_cut', cut)
    monkeypatch.setattr(spec.Gate, 'want', lambda self: True)  # (the tiny random drafter would turn itself off)
    monkeypatch.setattr(spec.Gate, 'pick', lambda self, conf, cap: (setattr(self, 'here', 1e9), min(cap, len(conf)))[1])
    for i, (s, ref) in enumerate(zip(specs, refs)):
        n0 = len(sizes)
        e, toks, rows = _tree_run(dengines, s)
        _same(ref, (toks, rows))
        if i == 1:  # (the seeded request cuts only under ADAPT_T)
            assert (len(sizes) > n0) == adapt_t, sizes[n0:]
    assert any(m > 15 for m in sizes) and any(m == 15 for m in sizes), sizes


@need_ck
def test_emu_tree63_wide_bucket_equals_plain(dengines, monkeypatch):
    """spec r8 (MG_TREE=63): a lone greedy request builds calibrated 63-node trees, cut per round to 63 / 31 / 15 nodes
    (forced to cycle here), so the B = 1, 64-row bucket (64-bit ancestor masks, the skinny GEMM widths) runs next to the
    32 / 16-row ones: tokens and logits rows == spec off; then two requests batched (15-node trees, no 64-row bucket)."""
    specs = [(ids(150, 1), dict(temperature=0.0, max_tokens=48))]
    ref = _plain(dengines, specs)
    sizes, calls = [], [0]

    def cut(val, ctx=0):
        calls[0] += 1
        m = min((63, 31, 15)[calls[0] % 3], len(val))
        sizes.append(m)
        return m
    monkeypatch.setattr(spec, 'ADAPT', True)
    monkeypatch.setattr(spec, 'adapt_cut', cut)
    monkeypatch.setattr(spec.Gate, 'want', lambda self: True)
    monkeypatch.setattr(spec.Gate, 'pick', lambda self, conf, cap: (setattr(self, 'here', 1e9), min(cap, len(conf)))[1])
    widths = []
    e = dengines('emu', tree=63)
    c = e.m.cuda
    assert c.wide == 64 and (1, 64) in c.jb and (2, 64) not in c.jb
    fwd = c.forward
    monkeypatch.setattr(c, 'forward', lambda groups, taps=False: (fwd(groups, taps), widths.append(c.last[1]))[0])
    rs = [rq(e, p, **sp) for p, sp in specs]
    seen, _, _ = drun(e, rs, chunk=96)
    _same(ref, ([r.out for r in rs], [seen[r] for r in rs]))
    assert any(m > 31 for m in sizes) and 64 in widths and 32 in widths, (sizes, widths)
    bat = [(ids(150, 1), dict(temperature=0.0, max_tokens=12)), (ids(90, 2), dict(temperature=0.0, max_tokens=12))]
    refb = _plain(dengines, bat)
    widths.clear()
    rs = [rq(e, p, **sp) for p, sp in bat]
    seen, _, _ = drun(e, rs, chunk=96)
    _same(refb, ([r.out for r in rs], [seen[r] for r in rs]))
    assert 64 not in widths or widths.count(64) <= 2, widths  # (only rounds where one request was left decoding)
