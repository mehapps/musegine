"""Window A kernel matrix (ARCHITECTURE §10.4): every CUDA kernel x compiled variant x edge shape against tests/kref.py,
bit-exact where the contract says so, plus the row-invariance properties (batched == alone, verify row == single
row, decode == prefill, chunked == whole), a CUDA-graph + PDL capture check, and compute-sanitizer on small shapes.

    python tests/gpu_kernels.py --list                 # CPU: enumerate cases (no CUDA context)
    python tests/gpu_kernels.py --prepare              # CPU, before the window: cache the kref outputs
    python tests/gpu_kernels.py [--small] [-k substr]  # GPU: run (references from the cache, else computed)
    python tests/gpu_kernels.py --only 'NAME,NAME' --dump DIR  # GPU: just these cases; failing checks' tensors saved
    python tests/gpu_kernels.py --sanitize             # GPU: --small under compute-sanitizer memcheck + racecheck
    python tests/gpu_kernels.py --bench-fp8            # GPU: fp8 prefill attention vs bf16, us / TFLOPS (~1 min)
    python tests/gpu_kernels.py --bench-cold           # GPU: MMA peaks, fp8 prefill attention v1 vs v2 (~2 min)
    python tests/gpu_kernels.py --bench-gemm           # GPU: prefill GEMMs old / new / occ2 / v2 at 2,040 rows (~1 min)
    python tests/gpu_kernels.py --bench-decode5        # GPU: decode r5 glue fusion, r4 defaults vs r5 (~3 min)
    python tests/gpu_kernels.py --bench-decode6        # GPU: decode r6 GEMM TB/s, edit cost, L2 prefetch links (~4 min)
    python tests/gpu_kernels.py --bench-drafter        # GPU: drafter r2 GEMM configs -> data/drafter_variants.json, pieces (~3 min)
    python tests/gpu_kernels.py --bench-sparse         # GPU: sparse global attention vs dense per layer, 128k-1M (~5 min)
    pytest tests/gpu_kernels.py                        # same cases; skipped cleanly without a GPU / the extension

Inputs are regenerated from fixed seeds (cheap); only the reference outputs are cached (data/gpu_ref/, gitignored
by data/*.pt). Not part of the CPU suite (the file name doesn't start with test_)."""

import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests import kref  # noqa: E402
import musegine_ext as me  # noqa: E402  (importing never raises; constants used by module-level helpers)

REF_DIR = os.path.join(ROOT, 'data', 'gpu_ref')
F8, BF, U8 = torch.float8_e4m3fn, torch.bfloat16, torch.uint8
CASES = []


class Case:
    def __init__(self, name, make, ref, gpu, small=False):
        self.name, self.make, self.ref, self.gpu, self.small = name, make, ref, gpu, small


def case(name, small=False):
    """Register a case: make(gen) -> inputs (CPU), ref(inputs) -> dict of CPU tensors (cacheable),
    gpu(inputs, ref, dev, ops) -> list of (label, ok, detail)."""

    def deco(f):
        make, ref, gpu = f()
        CASES.append(Case(name, make, ref, gpu, small))
        return f

    return deco


# ------------------------------------------------------------------------------------------------ comparisons
FAILED = None  # --dump: a list collecting (label, got, want) of every failing check of the current case


def _res(label, ok, detail, got, want):
    if not ok and FAILED is not None:
        FAILED.append((label, got, want))
    return (label, ok, detail)


def exact(label, got, want):
    got, want = got.cpu(), want.cpu()
    # window A fix: 1-byte floats (e4m3 scales vs the kernels' u8) are compared as bytes below; a numeric .to(u8)
    # turned e4m3 1.5 into 1 and failed every scale
    if got.dtype != want.dtype and want.element_size() != 1:
        want = want.to(got.dtype) if got.dtype in (U8, torch.int32, torch.int64) else want
    gv = got.view(U8) if got.element_size() == 1 and got.dtype != U8 else got
    wv = want.view(U8) if want.element_size() == 1 and want.dtype != U8 else want
    if gv.shape != wv.shape:
        return _res(label, False, f'shape {tuple(gv.shape)} vs {tuple(wv.shape)}', got, want)
    if gv.is_floating_point():
        same = (gv == wv) | (torch.isnan(gv) & torch.isnan(wv))
        same &= torch.signbit(gv) == torch.signbit(wv)
    else:
        same = gv == wv
    n = int((~same).sum())
    return _res(label, n == 0, f'{n} of {same.numel()} differ' if n else 'bit-exact', got, want)


def close(label, got, want, rel=2.0**-8, floor=2.0**-12):
    """Within bf16-output error: |got - want| <= rel |want| + floor * max |want| (per last-dim row)."""
    got, want = got.cpu().float(), want.cpu().float()
    if got.shape != want.shape:
        return _res(label, False, f'shape {tuple(got.shape)} vs {tuple(want.shape)}', got, want)
    fin = torch.isfinite(want)
    if not torch.equal(torch.isfinite(got), fin) or not torch.equal(got[~fin], want[~fin]):
        return _res(label, False, 'non-finite mismatch', got, want)
    w = want.where(fin, 0.0)
    g = got.where(fin, 0.0)
    rowmax = w.abs().amax(-1, keepdim=True) if w.dim() else w.abs()
    err = (g - w).abs()
    tol = rel * w.abs() + floor * rowmax + 1e-30
    bad = err > tol
    worst = float((err / tol).max()) if err.numel() else 0.0
    return _res(label, not bool(bad.any()), f'worst {worst:.3g} of tol, max abs err {float(err.max()):.3g}', got, want)


class env:
    """Within: os.environ updated (the extension reads its perf round 1 MG_* switches at every launch)."""

    def __init__(self, **kv):
        self.kv = {k: str(v) for k, v in kv.items()}

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        os.environ.update(self.kv)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ------------------------------------------------------------------------------------------------ input helpers
def gen(seed):
    return torch.Generator().manual_seed(seed)


def rand_nvfp4(g, n, k, scale_hi=0x50):
    """Random NVFP4 weight: codes u8 [n, k/2], e4m3 scales [n, k/16] with modest exponents, ws2."""
    codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=U8)
    sc = torch.randint(0x20, scale_hi, (n, k // 16), generator=g, dtype=U8).view(F8)
    return codes, sc


def acts(g, t, k, spread=True):
    x = torch.randn(t, k, generator=g)
    if spread:
        x = x * torch.logspace(-1, 1, t)[:, None]
    return x


def dev_t(x, dev):
    return x.contiguous().to(dev)


def repack_w4a4(ops, codes, sc, dev, swiglu=False):
    n, k = codes.shape[0], codes.shape[1] * 2
    import musegine_ext as me

    wc, ws = dev_t(codes, dev), dev_t(sc.view(U8), dev)
    pc, ps = torch.empty_like(wc), torch.empty_like(ws)
    mp = me.ROWS_SWIGLU if swiglu else me.ROWS_PLAIN
    ops.repack(wc, pc, me.REPACK_W4A4, k, mp, n // 2)
    ops.repack(ws, ps, me.REPACK_W4A4_SCALES, k, mp, n // 2)
    return pc, ps


def repack_w4a16(ops, codes, sc, dev):
    k = codes.shape[1] * 2
    import musegine_ext as me

    wc, ws = dev_t(codes, dev), dev_t(sc.view(U8), dev)
    pc, ps = torch.empty_like(wc), torch.empty_like(ws)
    ops.repack(wc, pc, me.REPACK_W4A16, k, 0, 0)
    ops.repack(ws, ps, me.REPACK_W4A16_SCALES, k, 0, 0)
    return pc, ps


T_SWEEP = (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 48, 64)
T_PREFILL = (65, 100, 257)
# prefill perf (csrc/ops_gemm.cu): old row-major grid, two CTAs per SM (both W4A4 epilogues), and both at once
PF_SWITCHES = (dict(MG_GEMM_RASTER=0), dict(MG_GEMM_OCC2=3), dict(MG_GEMM_RASTER=0, MG_GEMM_OCC2=3),
               # prefill perf r2: w4a4_prefill2 (256 x 128 CTA tiles), 4 / 6 stages, both grid orders
               dict(MG_GEMM_V2=1), dict(MG_GEMM_V2=2), dict(MG_GEMM_RASTER=0, MG_GEMM_V2=1),
               # prefill perf r3: two k-steps per stage, mbarrier pipeline 4 / 5 stages
               dict(MG_GEMM_V2=3), dict(MG_GEMM_V2=4), dict(MG_GEMM_V2=5), dict(MG_GEMM_RASTER=0, MG_GEMM_V2=4),
               # prefill perf r4: hoisted-alpha epilogue (6), persistent v2p 5 / 6 stages (7 / 8), both grid orders
               dict(MG_GEMM_V2=6), dict(MG_GEMM_V2=7), dict(MG_GEMM_V2=8), dict(MG_GEMM_RASTER=0, MG_GEMM_V2=7))
# (prefill perf r3: v2 forms run only from MG_GEMM_V2_FROM_* rows; the matrix forces them at every T)
V2_ALL_T = dict(MG_GEMM_V2_FROM_GU=0, MG_GEMM_V2_FROM_DOWN=0)
PF_SWITCHES = tuple(dict(kv, **V2_ALL_T) if kv.get('MG_GEMM_V2') else kv for kv in PF_SWITCHES)


# ======================================================================================================= #1 / #6
def xpf_runs(ops, w, ws, K, a4, run):
    """decode r6: run() with this weight linked to itself as the 'next' GEMM (MG_XPF=2: pre-wait then tail links,
    both hint modes) -> the outputs, each to be == the plain run (prefetches are hints)."""
    outs = []
    try:
        for tail, hint in ((0, 1), (1, 1), (1, 0)):
            ops.xpf_link(w, w, ws, K, a4, 64, tail, 64)
            with env(MG_XPF=2, MG_XPF_HINT=hint):
                outs.append((f'xpf tail {tail} hint {hint}', run()))
    finally:
        ops.xpf_clear()
    return outs


def _w4a4_case(N, K, swiglu, ts, seed):
    def make():
        g = gen(seed)
        w, ws = rand_nvfp4(g, N, K)
        T = max(ts)
        x = acts(g, T, K)
        a, as_, gs = kref.prenorm_quant(x, torch.ones(K), 1e-5)
        return dict(w=w, ws=ws, ws2=0.0123, a=a, as_=as_, gs=gs)

    def ref(i):
        gu = kref.gemm_w4a4(i['a'], i['as_'], i['gs'], i['w'], i['ws'], i['ws2'])
        r = {'out': gu}
        if swiglu:
            r['m'], r['amax'] = kref.swiglu_epilogue(gu, N // 2)
        return r

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        pc, ps = repack_w4a4(ops, i['w'], i['ws'], dev, swiglu)
        pcp, psp = repack_w4a4(ops, i['w'], i['ws'], dev, False)
        A, AS, GS = dev_t(i['a'], dev), dev_t(i['as_'].view(U8), dev), dev_t(i['gs'], dev)
        variants = [
            ('decode', me.GEMM_DECODE),
            ('decode-2w', me.GEMM_DECODE | 16),
            ('decode-4w', me.GEMM_DECODE | 32),
            ('decode-pf4', me.GEMM_DECODE | 64),
            ('cuda-core', me.GEMM_CUDA_CORE),
            ('prefill', me.GEMM_PREFILL),
        ]
        alone = {}
        for T in ts:
            for vname, var in variants:
                if vname == 'cuda-core' and T > 4 or vname.startswith('decode') and T > 64:
                    continue
                if swiglu and vname in ('decode-2w', 'decode-4w'):
                    continue
                tag = f'T={T} {vname}'
                if swiglu:
                    m = torch.empty(T, N // 2, dtype=BF, device=dev)
                    amax = torch.empty(T, N // 2 // 128, device=dev)
                    ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_SWIGLU, m, amax, var)
                    # the plain GEMM on the same rows, then kref's epilogue on the GPU's own gu (1 bf16 ulp: expf)
                    gu = torch.empty(T, N, device=dev)
                    ops.gemm_w4a4(
                        pcp,
                        psp,
                        A[:T],
                        AS[:T],
                        GS[:T],
                        i['ws2'],
                        me.EPI_PLAIN,
                        gu,
                        None,
                        me.GEMM_DECODE if T <= 64 else me.GEMM_PREFILL,
                    )
                    m_ref, _ = kref.swiglu_epilogue(gu.cpu(), N // 2)
                    res.append(close(f'{tag} m vs kref', m, r['m'][:T], rel=2.0**-7))
                    res.append(close(f'{tag} m vs epilogue(own gu)', m, m_ref, rel=2.0**-7, floor=0))
                    res.append(exact(f'{tag} amax == max|m|', amax, m.float().abs().view(T, -1, 128).amax(-1)))
                    out = m
                    if vname.startswith('decode') and 17 <= T <= 64:  # spec r8: skinny (default) == the old kernels
                        m0, a0 = torch.empty_like(m), torch.empty_like(amax)
                        with env(MG_SKINNY=0):
                            ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_SWIGLU, m0, a0, var)
                        res += [exact(f'{tag} r8 skinny == old (m)', m, m0), exact(f'{tag} r8 skinny (amax)', amax, a0)]
                    if vname == 'prefill':  # prefill perf: grid order / two CTAs per SM change no bits
                        for kv in PF_SWITCHES:
                            m0, a0 = torch.empty_like(m), torch.empty_like(amax)
                            with env(**kv):
                                ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_SWIGLU, m0, a0, var)
                            res += [exact(f'{tag} {kv} == default (m)', m0, m), exact(f'{tag} {kv} (amax)', a0, amax)]
                    if vname == 'decode' and T in (1, 16):  # perf round 1: L2 prefetch changes no bits
                        m0, a0 = torch.empty_like(m), torch.empty_like(amax)
                        with env(MG_L2_PF_MB=0):
                            ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_SWIGLU, m0, a0, var)
                        res += [exact(f'{tag} L2 prefetch off == on (m)', m0, m), exact(f'{tag} (amax)', a0, amax)]
                        def run_m():
                            m1, a1 = torch.empty_like(m), torch.empty_like(amax)
                            ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_SWIGLU, m1, a1, var)
                            return torch.cat([m1.float().view(-1), a1.view(-1)])
                        for nm, o1 in xpf_runs(ops, pc, ps, K, 1, run_m):
                            res.append(exact(f'{tag} {nm} == default', o1, torch.cat([m.float().view(-1),
                                                                                       amax.view(-1)])))
                else:
                    out = torch.empty(T, N, device=dev)
                    ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, out, None, var)
                    res.append(close(f'{tag} vs kref', out, r['out'][:T]))
                    if vname.startswith('decode') and 17 <= T <= 64:  # spec r8: skinny (default) == the old kernels
                        o0 = torch.empty_like(out)
                        with env(MG_SKINNY=0):
                            ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, o0, None, var)
                        res.append(exact(f'{tag} r8 skinny == old', out, o0))
                    if vname == 'decode' and 2 <= T <= 64:  # spec r8: the forced kind at any width (4 n-tiles min)
                        o0 = torch.empty_like(out)
                        ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, o0, None,
                                      me.GEMM_SKINNY | (var & ~15))
                        res.append(exact(f'{tag} r8 GEMM_SKINNY == decode', o0, out))
                    if vname == 'prefill':
                        for kv in PF_SWITCHES:
                            o0 = torch.empty_like(out)
                            with env(**kv):
                                ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, o0, None, var)
                            res.append(exact(f'{tag} {kv} == default', o0, out))
                    if vname == 'decode' and T in (1, 16):
                        o0 = torch.empty_like(out)
                        with env(MG_L2_PF_MB=0):
                            ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, o0, None, var)
                        res.append(exact(f'{tag} L2 prefetch off == on', o0, out))

                        def run_o():
                            o1 = torch.empty_like(out)
                            ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, o1, None, var)
                            return o1
                        for nm, o1 in xpf_runs(ops, pc, ps, K, 1, run_o):
                            res.append(exact(f'{tag} {nm} == default', o1, out))
                if vname != 'cuda-core':
                    key = vname if vname != 'prefill' else 'decode'  # same per-element MMA chain
                    if T == 1:
                        alone[vname] = out[:1].clone()
                    elif vname in alone:
                        res.append(exact(f'{tag} row 0 == alone', out[:1], alone[vname]))
                    if vname == 'prefill' and 'decode' in alone:
                        res.append(exact(f'{tag} prefill row 0 == decode alone', out[:1], alone[key]))
        return res

    return make, ref, gpu


@case('w4a4 gate|up 39936x6656 (SWIGLU)')
def _c1():
    return _w4a4_case(39936, 6656, True, T_SWEEP + T_PREFILL, 1)


@case('w4a4 down 6656x19968')
def _c2():
    return _w4a4_case(6656, 19968, False, T_SWEEP + T_PREFILL, 2)


@case('w4a4 small 512x256', small=True)
def _c3():
    return _w4a4_case(512, 256, False, (1, 3, 9, 64, 70), 3)


@case('w4a4 small swiglu 512x256', small=True)
def _c4():
    return _w4a4_case(512, 256, True, (1, 4, 17, 33, 65), 4)


# spec r8: K = 1,024 (16 k-steps = two activation stages of the skinny kernel) at the skinny widths
@case('r8: w4a4 small 512x1024 skinny widths', small=True)
def _c4s():
    return _w4a4_case(512, 1024, False, (1, 9, 17, 31, 32, 33, 47, 64), 14)


@case('r8: w4a4 small swiglu 512x1024 skinny widths', small=True)
def _c4t():
    return _w4a4_case(512, 1024, True, (1, 17, 32, 33, 64), 15)


# ======================================================================================================= #2 / #7
def _w4a16_case(N, K, epi, ts, seed):
    def make():
        g = gen(seed)
        w, ws = rand_nvfp4(g, N, K)
        x = acts(g, max(ts), K).to(BF)
        return dict(w=w, ws=ws, ws2=0.0123, x=x, bias=torch.randn(N, generator=g))

    def ref(i):
        if epi == 'softcap':
            return {'out': kref.lm_head_softcap(i['x'], i['w'], i['ws'], i['ws2'], 0.19612, 20.0)}
        out = kref.gemm_w4a16(i['x'], i['w'], i['ws'], i['ws2'])
        return {'out': out + i['bias'] if epi == 'bias' else out}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        pc, ps = repack_w4a16(ops, i['w'], i['ws'], dev)
        X = dev_t(i['x'], dev)
        code = {'plain': me.EPI_PLAIN, 'softcap': me.EPI_SOFTCAP, 'bias': me.EPI_BIAS}[epi]
        c = (
            float(torch.tensor(i['ws2'] * 0.19612 / 20.0, dtype=torch.float64).float())
            if epi == 'softcap'
            else i['ws2']
        )
        bias = dev_t(i['bias'], dev) if epi == 'bias' else None
        variants = (
            [('prefill', me.GEMM_PREFILL)]
            if epi == 'bias'
            else [
                ('decode', me.GEMM_DECODE),
                ('decode-2w', me.GEMM_DECODE | 16),
                ('decode-pf4', me.GEMM_DECODE | 64),
                ('decode-ws', me.GEMM_DECODE | me.GEMM_WS),  # decode r4 (T <= 16; above: the decode config)
                ('decode-ws-deep', me.GEMM_DECODE | me.GEMM_WS | me.GEMM_PF_DEEP),
                ('prefill', me.GEMM_PREFILL),
            ]
        )
        alone = {}
        for T in ts:
            dec = None
            for vname, var in variants:
                if vname.startswith('decode') and T > 64:
                    continue
                out = torch.empty(T, N, device=dev)
                ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, out, var)
                tag = f'T={T} {vname}'
                res.append(close(f'{tag} vs kref', out, r['out'][:T]))
                if vname.startswith('decode') and 9 <= T <= 64:  # spec r8: skinny == the old kernels, every G
                    with env(MG_SKINNY=0):
                        o_old = torch.empty_like(out)
                        ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, o_old, var)
                    if T >= 17:
                        res.append(exact(f'{tag} r8 skinny == old', out, o_old))
                    for G in (1, 2, 4, 8):
                        o1 = torch.empty_like(out)
                        with env(MG_SKINNY_FROM=9, MG_SKINNY_G=G):
                            ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, o1, var)
                        res.append(exact(f'{tag} r8 skinny G={G} == old', o1, o_old))
                if vname == 'decode':
                    dec = out
                elif vname.startswith('decode-ws') and dec is not None:  # decode r4: same MMA chain, same bits
                    res.append(exact(f'{tag} == decode', out, dec))
                    if vname == 'decode-ws' and T in (1, 9):
                        o0 = torch.empty_like(out)
                        with env(MG_GEMM_WS=0):
                            ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, o0, var)
                        res.append(exact(f'{tag} MG_GEMM_WS=0 == default', o0, out))
                if vname == 'prefill':  # prefill perf: grid order changes no bits
                    o0 = torch.empty_like(out)
                    with env(MG_GEMM_RASTER=0):
                        ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, o0, var)
                    res.append(exact(f'{tag} old raster == default', o0, out))
                if vname == 'decode' and T in (1, 16):  # perf round 1: L2 prefetch changes no bits
                    o0 = torch.empty_like(out)
                    with env(MG_L2_PF_MB=0):
                        ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, o0, var)
                    res.append(exact(f'{tag} L2 prefetch off == on', o0, out))
                if vname.startswith('decode') and T in (1, 16):  # decode r6: cross-kernel prefetch, every config

                    def run_o(var=var):
                        o1 = torch.empty_like(out)
                        with env(MG_GEMM_WS=1):
                            ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, o1, var)
                        return o1
                    for nm, o1 in xpf_runs(ops, pc, ps, K, 0, run_o):
                        res.append(exact(f'{tag} {nm} == default', o1, out))
                if T == 1:
                    alone[vname] = out[:1].clone()
                elif vname in alone:
                    res.append(exact(f'{tag} row 0 == alone', out[:1], alone[vname]))
                if vname == 'prefill' and 'decode' in alone:
                    res.append(exact(f'{tag} prefill row 0 == decode alone', out[:1], alone['decode']))
        return res

    return make, ref, gpu


# prefill perf r3 (MG_PROJ_FP8): e4m3 activations x the NVFP4 weight rounded to e4m3 (kref.gemm_w4a16_x8)
def _w4a16x8_case(N, K, ts, seed, scale_hi):
    def make():
        g = gen(seed)
        w, ws = rand_nvfp4(g, N, K, scale_hi)
        return dict(w=w, ws=ws, ws2=0.0123, x=acts(g, max(ts), K).to(BF))

    def ref(i):
        x8, gs = kref.act_quant8(i['x'])
        wsh = kref.w8_shift(i['ws'])
        return {'x8': x8, 'gs': gs, 'wsh': torch.tensor(wsh),
                'out': kref.gemm_w4a16_x8(x8, gs, i['w'], i['ws'], i['ws2'], wsh),
                'w4a16': kref.gemm_w4a16(i['x'], i['w'], i['ws'], i['ws2'])}

    def gpu(i, r, dev, ops):
        res, wsh = [], int(r['wsh'])
        pc, ps = repack_w4a16(ops, i['w'], i['ws'], dev)
        X = dev_t(i['x'], dev)
        alone = None
        for T in ts:
            tag = f'T={T} x8 wsh={wsh}'
            x8, g8 = torch.empty(T, K, dtype=U8, device=dev), torch.empty(T, device=dev)
            ops.act_quant8(X[:T], x8, g8)
            res.append(exact(f'{tag} act_quant8 codes == kref', x8, r['x8'][:T]))
            res.append(exact(f'{tag} act_quant8 gs == kref', g8, r['gs'][:T]))
            out = torch.empty(T, N, device=dev)
            ops.gemm_w4a16_x8(pc, ps, x8, g8, i['ws2'], wsh, out)
            res.append(close(f'{tag} vs kref', out, r['out'][:T]))
            o0 = torch.empty_like(out)
            with env(MG_GEMM_RASTER=0):
                ops.gemm_w4a16_x8(pc, ps, x8, g8, i['ws2'], wsh, o0)
            res.append(exact(f'{tag} old raster == default', o0, out))
            if alone is None:
                alone = out[:1].clone()
            else:
                res.append(exact(f'{tag} row 0 == alone', out[:1], alone))
            # (informational bound: the new numerics vs exact W4A16; CPU on real weights ~0.022-0.033)
            w16 = r['w4a16'][:T]
            e = float((out.cpu() - w16).norm() / w16.norm())
            res.append((f'{tag} rel rms vs W4A16 {e:.4f} (< 0.06)', e < 0.06, f'{e:.4f}'))
        return res

    return make, ref, gpu


@case('w4a16x8 q|k|v|gate 8704x6656')
def _c5x8():
    return _w4a16x8_case(8704, 6656, (1, 17, 100, 257), 51, 0x50)


@case('w4a16x8 o_proj 6656x4096 full-range scales')
def _c6x8():
    return _w4a16x8_case(6656, 4096, (1, 65, 257), 61, 0x7f)


@case('w4a16 q|k|v|gate 8704x6656')
def _c5():
    return _w4a16_case(8704, 6656, 'plain', T_SWEEP + T_PREFILL, 5)


@case('w4a16 o_proj 6656x4096')
def _c6():
    return _w4a16_case(6656, 4096, 'plain', T_SWEEP + (100,), 6)


@case('w4a16 lm_head 202048x6656 softcap')
def _c7():
    return _w4a16_case(202048, 6656, 'softcap', (1, 2, 15, 16, 64, 80), 7)


@case('w4a16 ViT fc1 8960x1536 bias (prefill)')
def _c8():
    return _w4a16_case(8960, 1536, 'bias', (65, 300), 8)


@case('w4a16 small 128x256', small=True)
def _c9():
    return _w4a16_case(128, 256, 'plain', (1, 5, 16, 64, 66), 9)


@case('w4a16 small 128x1536 (ws ring reuse)', small=True)  # decode r4: 6 stage uses, the EMPTY barriers run
def _c9b():
    return _w4a16_case(128, 1536, 'plain', (1, 9, 16, 17), 19)


# ============================================================================================================ #5
def _glue_case(H, T, seed, edit):
    def make():
        g = gen(seed)
        V = 50
        codes, sc = rand_nvfp4(g, V, H, 0x40)
        ids = torch.randint(0, V, (T,), generator=g)
        x = torch.randn(T, H, generator=g)
        y = torch.randn(T, H, generator=g) * 3
        v = torch.randn(H, generator=g)
        v = v / v.norm()
        gain = 1 + 0.1 * torch.randn(H, generator=g)
        gain2 = 1 + 0.1 * torch.randn(H, generator=g)
        m = (torch.randn(T, 4 * H, generator=g) * 2).to(BF)
        return dict(codes=codes, sc=sc, ids=ids, x=x, y=y, v=v, gain=gain, gain2=gain2, m=m, ws2=0.37)

    def ref(i):
        r = {
            'embed': kref.embed_rows(i['codes'][i['ids']], i['sc'][i['ids']], i['ws2'], 1e-5),
            'prenorm': kref.prenorm(i['x'], i['gain'], 1e-5),
        }
        r['q_c'], r['q_s'], r['q_g'] = kref.prenorm_quant(i['x'], i['gain'], 1e-5)
        parts = kref.edit_partials(i['y'], i['v']) if edit else None
        x2, z = kref.post_edit_residual(i['x'].clone(), i['y'], parts, i['v'] if edit else None, 1.0, i['gain'], 1e-8)
        r['post_x'], r['post_z'] = x2, z
        if edit:
            r['parts'] = parts
        r['next_h'] = kref.prenorm(x2, i['gain2'], 1e-5)
        r['next_c'], r['next_s'], r['next_g'] = kref.prenorm_quant(x2, i['gain2'], 1e-5)
        amax = i['m'].float().abs().view(T, -1, 128).amax(-1)
        r['amax'] = amax
        r['d_c'], r['d_s'], r['d_g'] = kref.down_act_quant(i['m'], amax)
        return r

    def gpu(i, r, dev, ops):
        res = body(i, r, dev, ops)
        with env(MG_GLUE_V1=1):  # perf round 1: the old kernels stay selectable and exact
            res += [(f'[v1] {lb}', ok, d) for lb, ok, d in body(i, r, dev, ops)]
        # decode r5: block-per-thread act-quant off (half-warp lanes) and x after the PDL wait: the same bytes
        with env(MG_GLUE_QBLK=0, MG_POST_XPRE=0):
            res += [(f'[r5 off] {lb}', ok, d) for lb, ok, d in body(i, r, dev, ops)]
        return res

    def body(i, r, dev, ops):
        res = []
        F_ = 4 * H
        x = torch.empty(T, H, device=dev)
        ops.embed_rows(
            dev_t(i['ids'].int(), dev), dev_t(i['codes'], dev), dev_t(i['sc'].view(U8), dev), i['ws2'], 1e-5, x
        )
        res.append(exact('embed_rows', x, r['embed']))
        X, G, G2 = dev_t(i['x'], dev), dev_t(i['gain'], dev), dev_t(i['gain2'], dev)
        h = torch.empty(T, H, dtype=BF, device=dev)
        ops.prenorm(X, G, 1e-5, 1, h, None, None, None)
        res.append(exact('prenorm', h, r['prenorm']))
        c, s, gs = (
            torch.empty(T, H // 2, dtype=U8, device=dev),
            torch.empty(T, H // 16, dtype=U8, device=dev),
            torch.empty(T, device=dev),
        )
        ops.prenorm(X, G, 1e-5, 2, None, c, s, gs)
        res += [
            exact('prenorm_quant codes', c, r['q_c']),
            exact('prenorm_quant scales', s, r['q_s']),
            exact('prenorm_quant gs', gs, r['q_g']),
        ]
        Y, Vv = dev_t(i['y'], dev), dev_t(i['v'], dev)
        for mode in ('computed', 'given') if edit else ('none',):
            xx, z = X.clone(), torch.empty(T, H, device=dev)
            hh = torch.empty(T, H, dtype=BF, device=dev)
            cp = dev_t(r['parts'], dev) if mode == 'given' else None
            ops.post_edit_residual(xx, Y, Vv if edit else None, cp, 1.0, G, 1e-8, z, 1, G2, 1e-5, hh, None, None, None)
            res += [
                exact(f'post_edit_residual x ({mode})', xx, r['post_x']),
                exact(f'post z ({mode})', z, r['post_z']),
                exact(f'post + next prenorm ({mode})', hh, r['next_h']),
            ]
            xx = X.clone()
            c2, s2, g2 = torch.empty_like(c), torch.empty_like(s), torch.empty_like(gs)
            ops.post_edit_residual(xx, Y, Vv if edit else None, cp, 1.0, G, 1e-8, None, 2, G2, 1e-5, None, c2, s2, g2)
            res += [
                exact(f'post + next quant codes ({mode})', c2, r['next_c']),
                exact(f'post + next quant scales ({mode})', s2, r['next_s']),
                exact(f'post + next quant gs ({mode})', g2, r['next_g']),
            ]
        if edit:
            parts = torch.empty(T, H // 128, device=dev)
            ops.edit_partials(Y, Vv, parts)
            res.append(exact('edit_partials', parts, r['parts']))
        dc, ds, dg = (
            torch.empty(T, F_ // 2, dtype=U8, device=dev),
            torch.empty(T, F_ // 16, dtype=U8, device=dev),
            torch.empty(T, device=dev),
        )
        ops.down_act_quant(dev_t(i['m'], dev), dev_t(r['amax'], dev), dc, ds, dg)
        res += [
            exact('down_act_quant codes', dc, r['d_c']),
            exact('down_act_quant scales', ds, r['d_s']),
            exact('down_act_quant gs', dg, r['d_g']),
        ]
        return res

    return make, ref, gpu


@case('glue H=6656 edit')
def _c10():
    return _glue_case(6656, 37, 10, True)


@case('glue H=6656 stock')
def _c11():
    return _glue_case(6656, 5, 11, False)


@case('glue H=1536 / small', small=True)
def _c12():
    return _glue_case(1536, 3, 12, True)


# ============================================================================================ #2a epilogue + #12
def _qkvg_case(T, glob, seed, nh=32, nkv=2):
    R, SW, S, NP = 2112, 3, 2, 8

    def make():
        g = gen(seed)
        acc = torch.randn(T, (2 * nh + 2 * nkv) * 128, generator=g) * 4
        pos = torch.randint(0, 1 << 20, (T,), generator=g) if not glob else torch.arange(100, 100 + T)
        return dict(acc=acc, pos=pos)

    def ref(i):
        cos, sin = (None, None) if glob else kref.rope_tables(i['pos'], 128, 500000.0)
        q, k, v, gate = kref.qkvg_epilogue(i['acc'], nh, nkv, 128, 3.87, 1e-5, cos, sin)
        r = dict(q=q, k=k, v=v, gate=gate)
        if glob:
            r.update({'p_' + n: t for n, t in kref.kv_page_write(k, v).items()})
        return r

    def gpu(i, r, dev, ops):
        res = body(i, r, dev, ops)
        with env(MG_GLUE_V1=1):  # perf round 1: the old one-CTA-per-row launch stays selectable and exact
            res += [(f'[v1] {lb}', ok, d) for lb, ok, d in body(i, r, dev, ops)]
        return res

    def body(i, r, dev, ops):
        res = []
        inv = None if glob else dev_t(1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128), dev)
        q = torch.empty(T, nh, 128, dtype=BF, device=dev)
        gate = torch.empty(T, nh * 128, dtype=BF, device=dev)
        k_out, v_out = torch.empty(T, nkv, 128, device=dev), torch.empty(T, nkv, 128, device=dev)
        slot = torch.zeros(T, dtype=torch.int32, device=dev)
        pos = dev_t(i['pos'].int(), dev)
        kw = dict(ring=None, pk=None, pks=None, pv=None, pvs=None, tbl=None, kq=None, kqs=None, vq=None, vqs=None)
        if glob:
            pk = torch.zeros(NP * 256, SW, nkv, 64, dtype=U8, device=dev)
            pks = torch.zeros(NP * 256, SW, nkv, 8, dtype=U8, device=dev)
            pv, pvs = torch.zeros_like(pk), torch.zeros_like(pks)
            tbl = torch.tensor([[5, 2, 7, 1, 0, 3, 4, 6]], dtype=torch.int32, device=dev)
            kq, vq = torch.empty(T, nkv, 64, dtype=U8, device=dev), torch.empty(T, nkv, 64, dtype=U8, device=dev)
            kqs, vqs = torch.empty(T, nkv, 8, dtype=U8, device=dev), torch.empty(T, nkv, 8, dtype=U8, device=dev)
            kw.update(pk=pk, pks=pks, pv=pv, pvs=pvs, tbl=tbl, kq=kq, kqs=kqs, vq=vq, vqs=vqs)
        else:
            kw['ring'] = torch.zeros(S, R, SW, 2, nkv, 128, dtype=BF, device=dev)
        ops.qkvg_post(
            dev_t(i['acc'], dev),
            nh,
            nkv,
            3.87,
            1e-5,
            inv,
            pos,
            slot,
            None,
            q,
            gate,
            kw['ring'],
            1,
            kw['pk'],
            kw['pks'],
            kw['pv'],
            kw['pvs'],
            kw['tbl'],
            1,
            k_out,
            v_out,
            None,
            None,
            kw['kq'],
            kw['kqs'],
            kw['vq'],
            kw['vqs'],
        )
        if glob:
            res += [exact('q (NoPE)', q, r['q']), exact('k', k_out, r['k']), exact('v', v_out, r['v'])]
            for n, t in (('k', kw['kq']), ('ks', kw['kqs']), ('v', kw['vq']), ('vs', kw['vqs'])):
                res.append(exact(f'page rows {n}', t, r['p_' + n]))
            # the same bytes at page slots tbl[p // 256] * 256 + p % 256, layer 1
            sl = kw['tbl'][0].cpu().long()[i['pos'] // 256] * 256 + i['pos'] % 256
            res.append(exact('page write k at slots', kw['pk'].cpu()[sl, 1], r['p_k']))
            res.append(exact('page write vs at slots', kw['pvs'].cpu()[sl, 1], r['p_vs']))
            lm = [torch.zeros_like(lmaj(t)) for t in (kw['pk'], kw['pks'], kw['pv'], kw['pvs'])]  # decode attn r7
            ops.qkvg_post(dev_t(i['acc'], dev), nh, nkv, 3.87, 1e-5, inv, pos, slot, None, q, gate, None, 1, *lm,
                          kw['tbl'], 1, k_out, v_out, None, None, None, None, None, None)
            for nm, a, b in zip(('k', 'ks', 'v', 'vs'), lm, (kw['pk'], kw['pks'], kw['pv'], kw['pvs'])):
                res.append(exact(f'r7: layer-major page write {nm} == token-major', a, lmaj(b)))
        else:
            res += [
                close('q (RoPE; sin / cos 1 ulp)', q, r['q'], rel=2.0**-7, floor=0),
                close('k (RoPE)', k_out, r['k'], rel=1e-6, floor=1e-7),
                exact('v', v_out, r['v']),
            ]
            ring = kw['ring'].cpu()
            sl = i['pos'] % R
            res.append(close('ring k rows', ring[0, sl, 1, 0], kref.bf(r['k']), rel=2.0**-7, floor=0))
            res.append(exact('ring v rows', ring[0, sl, 1, 1], r['v'].to(BF)))
        res.append(exact('gate', gate, r['gate']))
        # kv_quant_rows == kref.kv_page_write
        if glob:
            kc, vc = torch.empty(T, nkv, 64, dtype=U8, device=dev), torch.empty(T, nkv, 64, dtype=U8, device=dev)
            ks, vs = torch.empty(T, nkv, 8, dtype=U8, device=dev), torch.empty(T, nkv, 8, dtype=U8, device=dev)
            ops.kv_quant_rows(dev_t(r['k'], dev), dev_t(r['v'], dev), kc, ks, vc, vs)
            res += [exact('kv_quant_rows k', kc, r['p_k']), exact('kv_quant_rows vs', vs, r['p_vs'])]
        return res

    return make, ref, gpu


@case('qkvg_post global + page write', small=True)
def _c13():
    return _qkvg_case(9, True, 13)


@case('qkvg_post sliding + ring write (RoPE)', small=True)
def _c14():
    return _qkvg_case(33, False, 14)


# decode r5: q|k|v|gate GEMM + qkvg_post fused (ops_gemm.cu w4a16_qkvg) == the two kernels, bit for bit: every
# output (acc, q, gate, ring rows with row_flags bit 0 / tree offsets, pages, dense k / v / scratch / NVFP4 rows) at
# every decode config, T at / past the fusion bound (MG_QKVG_FUSE_T), twice in a row (the per-head counters reset)
# and in a CUDA graph replayed x3
def _qkvg_fused_case(nh, nkv, K, ts, seed):
    N = (2 * nh + 2 * nkv) * 128
    R, SW, NPG = 2112, 3, 8

    def make():
        g = gen(seed)
        w, ws = rand_nvfp4(g, N, K)
        T = max(ts)
        return dict(w=w, ws=ws, x=acts(g, T, K).to(BF), pos=torch.randint(0, 1 << 20, (T,), generator=g),
                    gpos=torch.randint(0, NPG * 256 - 64, (T,), generator=g), off=torch.randint(0, 6, (T,), generator=g),
                    perm=torch.randperm(NPG * T + 4, generator=g)[:NPG * T].view(T, NPG))  # (disjoint pages per row)

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        pc, ps = repack_w4a16(ops, i['w'], i['ws'], dev)
        X = dev_t(i['x'], dev)
        inv = dev_t(1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128), dev)
        Tm = max(ts)

        def bufs(T, glob, dense):
            b = dict(acc=torch.full((T, N), float('nan'), device=dev), q=torch.zeros(T, nh, 128, dtype=BF, device=dev),
                     gate=torch.zeros(T, nh * 128, dtype=BF, device=dev))
            if glob:
                for n, w in (('pk', 64), ('pks', 8), ('pv', 64), ('pvs', 8)):
                    b[n] = torch.zeros((NPG * Tm + 4) * 256, SW, nkv, w, dtype=U8, device=dev)
            else:
                b['ring'] = torch.zeros(Tm, R, SW, 2, nkv, 128, dtype=BF, device=dev)
            if dense:
                b.update(k_out=torch.zeros(T, nkv, 128, device=dev), v_out=torch.zeros(T, nkv, 128, device=dev),
                         k_scr=torch.zeros(T, nkv, 128, dtype=BF, device=dev),
                         v_scr=torch.zeros(T, nkv, 128, dtype=BF, device=dev))
                if glob:
                    b.update(kq=torch.zeros(T, nkv, 64, dtype=U8, device=dev), kqs=torch.zeros(T, nkv, 8, dtype=U8, device=dev),
                             vq=torch.zeros(T, nkv, 64, dtype=U8, device=dev), vqs=torch.zeros(T, nkv, 8, dtype=U8, device=dev))
            return b

        def args(T, glob, b, flags):
            pos = dev_t((i['gpos'] if glob else i['pos'])[:T].int(), dev)
            slot = torch.arange(T, dtype=torch.int32, device=dev)
            g_ = b.get
            return (b['acc'], nh, nkv, 3.87, 1e-5, None if glob else inv, pos, slot, flags, b['q'], b['gate'],
                    g_('ring'), 1, g_('pk'), g_('pks'), g_('pv'), g_('pvs'), dev_t(i['perm'][:T].int(), dev) if glob else None,
                    1, g_('k_out'), g_('v_out'), g_('k_scr'), g_('v_scr'), g_('kq'), g_('kqs'), g_('vq'), g_('vqs'))

        def run(T, var, glob, dense, flags, mode, kv=None):
            b = bufs(T, glob, dense)
            a = args(T, glob, b, flags)
            with env(**(kv or {})):
                if mode == 'two':
                    ops.gemm_w4a16(pc, ps, X[:T], 0.0123, 0.0, me.EPI_PLAIN, None, b['acc'], var)
                    ops.qkvg_post(*a)
                else:
                    ops.qkvg_gemm(pc, ps, X[:T], 0.0123, var, *a)
                    if mode == 'twice':
                        ops.qkvg_gemm(pc, ps, X[:T], 0.0123, var, *a)
            return b

        variants = [('decode', me.GEMM_DECODE), ('2w', me.GEMM_DECODE | 16), ('4w', me.GEMM_DECODE | 32),
                    ('pf4', me.GEMM_DECODE | 64), ('2w-pf4', me.GEMM_DECODE | 16 | 64), ('4w-pf4', me.GEMM_DECODE | 32 | 64),
                    ('ws', me.GEMM_DECODE | me.GEMM_WS)]
        for glob in (False, True):
            for T in ts:
                fl = torch.tensor([(t % 3 != 2) | (int(i['off'][t]) << 8) for t in range(T)], dtype=torch.int32)
                for vn, var in variants:
                    for dense in ((False, True) if vn == 'decode' else (False,)):
                        for flags in ((None, dev_t(fl, dev)) if vn in ('decode', '2w') else (dev_t(fl, dev),)):
                            tag = f'{"global" if glob else "sliding"} T={T} {vn}{" dense" if dense else ""}' \
                                  f'{" flags" if flags is not None else ""}'
                            want = run(T, var, glob, dense, flags, 'two')
                            for mode, kv in (('one', None), ('one', dict(MG_QKVG_FUSE_T=16)), ('twice', None),
                                             ('one', dict(MG_QKVG_FUSE=0))):
                                got = run(T, var, glob, dense, flags, mode, kv)
                                for n in want:
                                    res.append(exact(f'{tag} {mode} {kv or ""}: {n} == two kernels', got[n], want[n]))
        # graph replay x3 (counters zero between launches) == eager
        T, var = 1, me.GEMM_DECODE | 16 | 64
        want = run(T, var, False, False, None, 'two')
        b = bufs(T, False, False)
        a = args(T, False, b, None)
        ops.qkvg_gemm(pc, ps, X[:T], 0.0123, var, *a)  # (warm-up)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, capture_error_mode='thread_local'):
            ops.qkvg_gemm(pc, ps, X[:T], 0.0123, var, *a)
        b['acc'].fill_(float('nan'))
        b['q'].zero_()
        for _ in range(3):
            gr.replay()
        torch.cuda.synchronize()
        res += [exact(f'graph x3: {n} == two kernels', b[n], want[n]) for n in ('acc', 'q', 'gate', 'ring')]
        return res

    return make, ref, gpu


@case('qkvg fused GEMM + epilogue == two kernels (32 / 2 heads)')
def _c14f():
    return _qkvg_fused_case(32, 2, 6656, (1, 2, 3, 4, 5, 9, 16), 141)


@case('qkvg fused GEMM + epilogue == two kernels (small)', small=True)
def _c14g():
    return _qkvg_fused_case(4, 2, 256, (1, 4, 7), 142)


@case('ring snapshot copy / restore', small=True)
def _c15():
    R, P, W = 2112, 5000, 2048

    def make():
        return dict(ring=torch.randn(R, 3, 2, 2, 128, generator=gen(15)).to(BF))

    def ref(i):
        return {'win': kref.snapshot_copy(i['ring'], P, W)}

    def gpu(i, r, dev, ops):
        ring = dev_t(i['ring'], dev)
        win = torch.empty(W, 3, 2, 2, 128, dtype=BF, device=dev)
        ops.ring_window_copy(ring, win, P, 0)
        res = [exact('snapshot', win, r['win'])]
        ring2 = torch.zeros_like(ring)
        ops.ring_window_copy(ring2, win, P, 1)
        back = torch.zeros(R, 3, 2, 2, 128, dtype=BF)
        kref.snapshot_restore(back, r['win'], P)
        res.append(exact('restore', ring2, back))
        return res

    return make, ref, gpu


# ==================================================================================================== attention
NH, NKV, HD = 32, 2, 128
SCALE = float(torch.tensor(HD**-0.5, dtype=torch.float32))


def lmaj(t):
    """decode attn r7: a token-major pool tensor [slots, Gl, NKV, b] as the layer-major one [pages, Gl, 256, NKV, b]
    (kvpool MG_KV_LAYOUT=layer; the 5-d shape selects it in the ops)."""
    return t.view(-1, 256, *t.shape[1:]).transpose(1, 2).contiguous()


def _pages(g, n_tokens):
    """Random NVFP4 page rows for one layer (positions 0..n-1) + a shuffled page table."""
    rows = {
        'k': torch.randint(0, 256, (n_tokens, NKV, 64), generator=g, dtype=U8),
        'ks': torch.randint(0x28, 0x40, (n_tokens, NKV, 8), generator=g, dtype=U8).view(F8),
        'v': torch.randint(0, 256, (n_tokens, NKV, 64), generator=g, dtype=U8),
        'vs': torch.randint(0x28, 0x40, (n_tokens, NKV, 8), generator=g, dtype=U8).view(F8),
    }
    return rows


def _attn_global_case(name, seqs, seed, small=False):
    """seqs: list of (context_before, n_query_rows); query rows at positions ctx .. ctx + n - 1 (keys 0 .. last)."""

    def make():
        g = gen(seed)
        out = []
        for ctx, n in seqs:
            last = ctx + n
            out.append(
                dict(
                    rows=_pages(g, last),
                    q=torch.randn(n, NH, HD, generator=g).to(BF),
                    gate=torch.randn(n, NH * HD, generator=g).to(BF),
                    pos=torch.arange(ctx, ctx + n),
                )
            )
        return out

    def ref(i):
        r = {}
        for j, s in enumerate(i):
            k, v = kref.kv_page_read(s['rows'])
            r[f'out{j}'] = kref.attention(s['q'], s['pos'], k.to(BF), v.to(BF), torch.arange(len(k)), gate=s['gate'])
        return r

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        Gl, gl = 3, 2
        maxp = max(math.ceil(len(s['rows']['k']) / 256) for s in i)
        npages = maxp * len(i) + 3
        pool = {n: torch.zeros(npages * 256, Gl, NKV, 64 if n in 'kv' else 8, dtype=U8) for n in ('k', 'ks', 'v', 'vs')}
        tbl = torch.zeros(len(i), maxp, dtype=torch.int32)
        perm = torch.randperm(npages, generator=gen(seed + 1))
        for j, s in enumerate(i):
            n = len(s['rows']['k'])
            pages = perm[j * maxp : (j + 1) * maxp]
            tbl[j] = pages.int()
            p = torch.arange(n)
            sl = pages[p // 256] * 256 + p % 256
            for nm in pool:
                pool[nm][sl, gl] = s['rows'][nm].view(U8)
        P = {nm: dev_t(t, dev) for nm, t in pool.items()}
        TBL = dev_t(tbl, dev)
        q = torch.cat([s['q'] for s in i])
        gate = torch.cat([s['gate'] for s in i])
        pos = torch.cat([s['pos'] for s in i]).int()
        T = len(q)
        starts = [0]
        for s in i:
            starts.append(starts[-1] + len(s['q']))
        row_slot = torch.cat([torch.full((len(s['q']),), j, dtype=torch.int32) for j, s in enumerate(i)])
        Q, GATE, POS, RS = dev_t(q, dev), dev_t(gate, dev), dev_t(pos, dev), dev_t(row_slot, dev)
        want = torch.cat([r[f'out{j}'] for j in range(len(i))]).view(T, NH * HD)

        PL = {nm: lmaj(t) for nm, t in P.items()}

        def run(cta_rows, decode, rows_sel=None, rws=False, c2=0, pg=None):
            pg = pg or P
            cta = torch.tensor(cta_rows, dtype=torch.int32)
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            kw = {}
            if decode:
                J = max(int(kref_group(int(pos[c[1] - 1])) - 0) + 1 for c in cta_rows)
                part_o = torch.empty(T, NH, J, HD, device=dev)
                part_ml = torch.empty(T, NH, J, 2, device=dev)
                row_cta = torch.zeros(T, dtype=torch.int32)
                for ci, c in enumerate(cta_rows):
                    row_cta[c[0] : c[1]] = ci
                kw = dict(part_o=part_o, part_ml=part_ml, row_cta=dev_t(row_cta, dev), row_ws=None)
            else:  # perf round 2: row_ws (NaN-filled: read before written would show) selects the 8-warp kernel
                ws = torch.full((T * NH * (HD + 2),), float('nan'), device=dev) if rws else None
                kw = dict(part_o=None, part_ml=None, row_cta=None, row_ws=ws)
            ops.attention(
                Q,
                GATE,
                out,
                POS,
                RS,
                dev_t(cta, dev),
                NKV,
                SCALE,
                0,
                me.G_GLOBAL,
                me.ATTN_GLOBAL,
                pg['k'],
                pg['ks'],
                pg['v'],
                pg['vs'],
                TBL,
                gl,
                None,
                0,
                None,
                None,
                None,
                None,
                None,
                **kw,
                coop2_from=c2,
            )
            return out

        dec = run([[starts[j], starts[j + 1], starts[j], starts[j + 1]] for j in range(len(i))], True)
        res.append(close('decode vs kref', dec, want, rel=2.0**-6, floor=2.0**-9))
        pre_ctas = []
        for j in range(len(i)):
            for t0 in range(starts[j], starts[j + 1], 4):
                pre_ctas.append([t0, min(t0 + 4, starts[j + 1]), starts[j], starts[j + 1]])
        pre = run(pre_ctas, False)
        res.append(close('prefill (direct) vs kref', pre, want, rel=2.0**-6, floor=2.0**-9))
        res.append(exact('decode == prefill', dec, pre))
        # perf round 2: 8-row CTAs on the 8-warp prefill kernel == attn_kernel's 4-row CTAs; MG_ATTN_PREFILL_V2=0
        # runs attn_kernel on the same 8-row table (two 4-warp passes)
        ctas8 = [[t0, min(t0 + 8, starts[j + 1]), starts[j], starts[j + 1]]
                 for j in range(len(i)) for t0 in range(starts[j], starts[j + 1], 8)]
        pre2 = run(ctas8, False, rws=True)
        with env(MG_ATTN_PREFILL_V2=0):
            pre2_off = run(ctas8, False, rws=True)
        res += [exact('prefill v2 (8 warps) == prefill v1', pre2, pre), exact('prefill v2 == decode', pre2, dec),
                exact('MG_ATTN_PREFILL_V2=0 (8-row CTAs) == prefill v1', pre2_off, pre)]
        # verify row == single row: each row of sequence 0 alone (its own CTA, keys up to its position)
        single = run(
            [[t, t + 1, t, t + 1] for t in range(starts[0], starts[1])]
            + [[starts[j], starts[j + 1], starts[j], starts[j + 1]] for j in range(1, len(i))],
            True,
        )
        res.append(exact('verify rows == single rows', single, dec))
        if len(i) > 1:  # batched == alone
            alone = run([[starts[1], starts[2], starts[1], starts[2]]], True)
            res.append(exact('batched == alone (seq 1)', dec[starts[1] : starts[2]], alone[starts[1] : starts[2]]))
        # perf round 1: every row its own CTA (T == CTAs: the W = 1 decode buckets) takes the cooperative kernel
        ones = [[t, t + 1, t, t + 1] for t in range(T)]
        with env(MG_ATTN_COOP=2):  # perf round 2: the two-CTAs-per-SM page kernel alone
            coop = run(ones, True)
        with env(MG_ATTN_COOP=1):
            coop1 = run(ones, True)
        with env(MG_ATTN_COOP=0):
            old = run(ones, True)
        # perf round 3: MG_ATTN_COOP=3 (default) splits rows by context at coop2_from: coop below, coop2 from it
        # (both kernels in one call); every split == coop alone
        ctxs = sorted(set(int(x) + 1 for x in pos))
        for c2 in (ctxs[len(ctxs) // 2], ctxs[0], ctxs[-1] + 1):
            with env(MG_ATTN_COOP=3):  # (decode attn r6: the default is 4)
                res.append(exact(f'coop/coop2 split at {c2} keys == coop alone', run(ones, True, c2=c2), coop1))
        res += [exact('coop2 single rows == coop (round 1) single rows', coop, coop1),
                exact('coop single rows == attn_kernel single rows', coop, old), exact('coop single rows == verify rows', coop, dec)]
        # decode r5: the combine inside the coop kernels (n == 1 from registers, n > 1 by the last CTA) == the
        # combine kernel, on coop, coop2 and their split; twice in a row (the arrival counters reset)
        for cv in (1, 2):
            with env(MG_ATTN_COOP=cv, MG_ATTN_FCOMB=0):
                nf = run(ones, True)
            with env(MG_ATTN_COOP=cv):
                again = run(ones, True)
            res += [exact(f'r5: coop{cv if cv == 2 else ""} fused combine == combine kernel', coop if cv == 2 else coop1, nf),
                    exact(f'r5: coop{cv if cv == 2 else ""} fused combine, second call', again, nf)]
        c2 = ctxs[len(ctxs) // 2]
        with env(MG_ATTN_COOP=3, MG_ATTN_FCOMB=0):
            nf = run(ones, True, c2=c2)
        with env(MG_ATTN_COOP=3):
            res.append(exact(f'r5: coop/coop2 split at {c2}: fused combine == combine kernel', run(ones, True, c2=c2), nf))
        # decode attn r6: the persistent split-unit kernel (MG_ATTN_COOP=4) == coop, at its own CTA count and at
        # counts that force every handoff shape (1: no handoff; 2 / 3 / 7 / 40: groups across CTAs, empty CTAs),
        # twice (arrival counters reset), split with coop at the median context, and with the verify kernel on
        for ncp in (0, 1, 2, 3, 7, 40):
            with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp):
                res.append(exact(f'r6: coop3 (P {ncp or "auto"}) == coop', run(ones, True), coop1))
            with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp, MG_ATTN_COOP3_B2=0):  # r13: the r6 body (B2 is the default)
                res.append(exact(f'r13: coop3 r6 body (P {ncp or "auto"}) == coop', run(ones, True), coop1))
            with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp, MG_ATTN_COOP3_R14=1):  # decode attn r14 body
                res.append(exact(f'r14: coop3 r14 body (P {ncp or "auto"}) == coop', run(ones, True), coop1))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_R14=1):
            res.append(exact('r14: coop3 r14 body, second call == coop', run(ones, True), coop1))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_FROM=c2, MG_ATTN_COOP3_R14=1):
            res.append(exact(f'r14: coop/coop3 r14 split at {c2} == coop', run(ones, True), coop1))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=3, MG_ATTN_COOP3_R14=1):
            res.append(exact('r14: coop3 r14 (P 3) + attn_verify (per-row table) == verify rows', run(ones, True, c2=1 << 32), dec))
        with env(MG_ATTN_COOP=4):
            res.append(exact('r6: coop3, second call == coop', run(ones, True), coop1))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_FROM=c2):
            res.append(exact(f'r6: coop/coop3 split at {c2} == coop', run(ones, True), coop1))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=3):
            res.append(exact('r6: coop3 (P 3) + attn_verify (per-row table) == verify rows', run(ones, True, c2=1 << 32), dec))
        # decode attn r7: the layer-major pool (same bytes, [page][layer][slot]) gives the same bits on every path
        dec_cta = [[starts[j], starts[j + 1], starts[j], starts[j + 1]] for j in range(len(i))]
        res += [exact('r7: layer-major pool: decode == token-major', run(dec_cta, True, pg=PL), dec),
                exact('r7: layer-major pool: prefill (direct) == token-major', run(pre_ctas, False, pg=PL), pre),
                exact('r7: layer-major pool: prefill v2 == token-major', run(ctas8, False, rws=True, pg=PL), pre2)]
        for cv in (1, 2, 4):
            with env(MG_ATTN_COOP=cv, MG_ATTN_COOP3_P=3 if cv == 4 else 0):
                res.append(exact(f'r7: layer-major pool: coop mode {cv} == coop (token-major)', run(ones, True, pg=PL), coop1))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=3, MG_ATTN_COOP3_R14=1):
            res.append(exact('r14: layer-major pool: coop3 r14 == coop (token-major)', run(ones, True, pg=PL), coop1))
        # spec perf: verify CTAs of 4 rows (MG_VERIFY_CTA=4) == one CTA per sequence (1-row CTAs: the checks above)
        res.append(exact('4-row verify CTAs == verify rows', run(_rows_ctas(starts, 4), True), dec))
        # spec perf: the 8-warp verify kernel (coop2_from bits 32+ = context from which it takes 8-row groups of one
        # request in a per-row table): mixed tables (groups that span requests stay on coop) and every 16-row
        # sequence alone (all its groups on the verify kernel) == the decode rows
        with env(MG_ATTN_COOP=3):
            res.append(exact('attn_verify (per-row table, mixed groups) == verify rows', run(ones, True, c2=1 << 32), dec))
        for j in range(len(i)):
            a0, a1 = starts[j], starts[j + 1]
            if (a1 - a0) % 8:
                continue
            n = a1 - a0
            J = int(kref_group(int(pos[a1 - 1]))) + 1
            out = torch.zeros(n, NH * HD, dtype=BF, device=dev)
            ops.attention(Q[a0:a1], GATE[a0:a1], out, POS[a0:a1], RS[a0:a1],
                          dev_t(torch.tensor([[t, t + 1, 0, n] for t in range(n)], dtype=torch.int32), dev), NKV,
                          SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL, P['k'], P['ks'], P['v'], P['vs'], TBL, gl, None, 0,
                          None, None, None, None, None, torch.empty(n, NH, J, HD, device=dev),
                          torch.empty(n, NH, J, 2, device=dev), dev_t(torch.arange(n, dtype=torch.int32), dev), None,
                          1 << 32)
            res.append(exact(f'attn_verify: sequence {j} ({n} rows) alone == verify rows', out, dec[a0:a1]))
        return res

    return make, ref, gpu


def _rows_ctas(starts, n):
    """Decode CTAs of n rows inside each sequence (rows [starts[j], starts[j + 1])), as model.verify_rows lays out."""
    return [[t, min(t + n, starts[j + 1]), starts[j], starts[j + 1]]
            for j in range(len(starts) - 1) for t in range(starts[j], starts[j + 1], n)]


def kref_group(pos):
    return pos // (kref.SPLIT * me.G_GLOBAL)


@case('attn global decode, short contexts + ragged batch', small=True)
def _c16():
    return _attn_global_case('g-short', [(0, 1), (255, 3), (511, 16)], 16, small=True)


@case('attn global decode, split / page / group boundaries')
def _c17():
    return _attn_global_case('g-bound', [(4095, 1), (4096, 2), (16383, 2), (40000, 16), (8191, 4)], 17)


@case('attn global decode long context: coop3 == coop2 == coop at 128k / 512k / 1M, ragged batch')
def _c17l():
    """decode attn r6: device-random NVFP4 pages (2 pool layers, layer 1: the strided per-layer layout), one row at
    each long context and a ragged batch, bit for bit across the decode kernels; coop3 also inside a CUDA graph."""
    def make():
        return {}

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        torch.manual_seed(17)
        ctxs = ((1 << 20) - 64, 524288 + 37, 131072 + 5, 4097)
        npg = [c // 256 + 1 for c in ctxs]
        pages = [torch.randint(0, 256, (sum(npg) * 256 + 256, 2, NKV, n), dtype=U8, device=dev) for n in (64, 8, 64, 8)]
        for t in pages[1::2]:
            t.clamp_(0x28, 0x3f)
        tbl = torch.zeros(len(ctxs), max(npg), dtype=torch.int32)
        o = 1
        for j, n in enumerate(npg):
            tbl[j, :n] = torch.randperm(n) + o  # (scattered pages)
            o += n
        tbl = tbl.to(dev)
        q = (torch.randn(len(ctxs), NH, HD, device=dev) * 2).to(BF)
        gate = torch.randn(len(ctxs), NH * HD, device=dev).to(BF)

        def args(rows):
            B = len(rows)
            J = max(ctxs[j] // (kref.SPLIT * me.G_GLOBAL) + 1 for j in rows)
            idx = torch.tensor(rows, device=dev)
            return (q[idx], gate[idx], torch.zeros(B, NH * HD, dtype=BF, device=dev),
                    torch.tensor([ctxs[j] - 1 for j in rows], dtype=torch.int32, device=dev),
                    torch.tensor(rows, dtype=torch.int32, device=dev),
                    torch.tensor([[b, b + 1, b, b + 1] for b in range(B)], dtype=torch.int32, device=dev),
                    torch.empty(B, NH, J, HD, device=dev), torch.empty(B, NH, J, 2, device=dev),
                    torch.arange(B, dtype=torch.int32, device=dev))

        def call(a):
            qq, gg, out, pos, rs, cta, po, pm, rc = a
            ops.attention(qq, gg, out, pos, rs, cta, NKV, SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL, *pages, tbl, 1, None,
                          0, None, None, None, None, None, po, pm, rc, None, coop2_from=1 << 19)
            return out

        def run(rows):
            return call(args(rows))

        res = []
        for rows, nm in (([2], '128k'), ([1], '512k'), ([0], '1M'), ([0, 1, 2, 3], 'ragged B=4'), ([3, 2, 1], 'ragged B=3')):
            with env(MG_ATTN_COOP=1):
                want = run(rows)
            with env(MG_ATTN_COOP=2):
                res.append(exact(f'{nm}: coop2 == coop', run(rows), want))
            with env(MG_ATTN_COOP=3):
                res.append(exact(f'{nm}: coop/coop2 split at 512k == coop', run(rows), want))
            for ncp in (0, 5):
                for b2, nb in ((1, ' r13 body'), (0, ' r6 body'), (2, ' r14 body')):  # (2: decode attn r14)
                    with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp, MG_ATTN_COOP3_B2=int(b2 == 1),
                             MG_ATTN_COOP3_R14=int(b2 == 2)):
                        res.append(exact(f'{nm}: coop3{nb} (P {ncp or "auto"}) == coop', run(rows), want))
        with env(MG_ATTN_COOP=1):
            want = run([0, 1, 2, 3])
        with env(MG_ATTN_COOP=4):
            a = args([0, 1, 2, 3])
            got = a[2]
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                call(a)
            torch.cuda.current_stream().wait_stream(st)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, capture_error_mode='thread_local'):
                call(a)
            for _ in range(3):
                got.zero_()
                gr.replay()
            torch.cuda.synchronize()
            res.append(exact('ragged B=4: coop3 graph replay x3 == coop', got, want))
        with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_R14=1):  # decode attn r14: the r14 body captured in a graph
            a = args([0, 1, 2, 3])
            got = a[2]
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                call(a)
            torch.cuda.current_stream().wait_stream(st)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, capture_error_mode='thread_local'):
                call(a)
            for _ in range(3):
                got.zero_()
                gr.replay()
            torch.cuda.synchronize()
            res.append(exact('ragged B=4: coop3 r14 graph replay x3 == coop', got, want))
        del pages, gr
        torch.cuda.empty_cache()
        return res

    return make, ref, gpu


def _attn_sliding_case(seqs, seed, prefill=False):
    """seqs: (pos0, n): rows at pos0 .. pos0 + n - 1; ring holds earlier positions (and, decode, the rows too)."""
    R, SW, li, W = 2112, 3, 1, 2048

    def make():
        g = gen(seed)
        out = []
        for p0, n in seqs:
            lo = max(0, p0 - (W - 1))
            out.append(
                dict(
                    old=torch.randn(p0 - lo, 2, NKV, HD, generator=g).to(BF),
                    new=torch.randn(n, 2, NKV, HD, generator=g).to(BF),
                    lo=lo,
                    p0=p0,
                    q=torch.randn(n, NH, HD, generator=g).to(BF),
                    gate=torch.randn(n, NH * HD, generator=g).to(BF),
                )
            )
        return out

    def ref(i):
        r = {}
        for j, s in enumerate(i):
            kv = torch.cat([s['old'], s['new']])
            kpos = torch.arange(s['lo'], s['p0'] + len(s['new']))
            r[f'out{j}'] = kref.attention(
                s['q'], torch.arange(s['p0'], s['p0'] + len(s['q'])), kv[:, 0], kv[:, 1], kpos, window=W, gate=s['gate']
            )
        return r

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        ring = torch.zeros(len(i), R, SW, 2, NKV, HD, dtype=BF)
        scr = []
        for j, s in enumerate(i):
            p = torch.arange(s['lo'], s['p0'])
            ring[j, p % R, li] = s['old']
            if prefill:
                scr.append(s['new'])
            else:
                pn = torch.arange(s['p0'], s['p0'] + len(s['new']))
                ring[j, pn % R, li] = s['new']
        q = torch.cat([s['q'] for s in i])
        gate = torch.cat([s['gate'] for s in i])
        pos = torch.cat([torch.arange(s['p0'], s['p0'] + len(s['q'])) for s in i]).int()
        T = len(q)
        starts = [0]
        for s in i:
            starts.append(starts[-1] + len(s['q']))
        row_slot = torch.cat([torch.full((len(s['q']),), j, dtype=torch.int32) for j, s in enumerate(i)])
        want = torch.cat([r[f'out{j}'] for j in range(len(i))]).view(T, NH * HD)
        RING, Q, GATE, POS, RS = (dev_t(t, dev) for t in (ring, q, gate, pos, row_slot))
        if prefill:
            s_all = torch.cat(scr)
            KS, VS = dev_t(s_all[:, 0], dev), dev_t(s_all[:, 1], dev)
        else:
            KS = VS = None

        def run(cta_rows, decode, rws=False):
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            if decode:
                J = 6
                kw = dict(part_o=torch.empty(T, NH, J, HD, device=dev), part_ml=torch.empty(T, NH, J, 2, device=dev))
                row_cta = torch.zeros(T, dtype=torch.int32)
                for ci, c in enumerate(cta_rows):
                    row_cta[c[0] : c[1]] = ci
                kw['row_cta'] = dev_t(row_cta, dev)
                kw['row_ws'] = None
            else:
                ws = torch.full((T * NH * (HD + 2),), float('nan'), device=dev) if rws else None
                kw = dict(part_o=None, part_ml=None, row_cta=None, row_ws=ws)
            ops.attention(
                Q,
                GATE,
                out,
                POS,
                RS,
                dev_t(torch.tensor(cta_rows, dtype=torch.int32), dev),
                NKV,
                SCALE,
                W,
                me.G_SLIDING,
                me.ATTN_SLIDING,
                None,
                None,
                None,
                None,
                None,
                0,
                RING,
                li,
                KS,
                VS,
                None,
                None,
                None,
                **kw,
                coop2_from=0,
            )
            return out

        seq_ctas = [[starts[j], starts[j + 1], starts[j], starts[j + 1]] for j in range(len(i))]
        ctas8 = [[t, min(t + 8, starts[j + 1]), starts[j], starts[j + 1]]
                 for j in range(len(i)) for t in range(starts[j], starts[j + 1], 8)]  # perf round 2 prefill CTAs
        if not prefill:
            dec = run(seq_ctas, True)
            res.append(close('sliding decode vs kref', dec, want, rel=2.0**-6, floor=2.0**-9))
            pre = run(
                [
                    [t, min(t + 4, starts[j + 1]), starts[j], starts[j + 1]]
                    for j in range(len(i))
                    for t in range(starts[j], starts[j + 1], 4)
                ],
                False,
            )
            res.append(exact('sliding decode == prefill (ring keys)', dec, pre))
            res.append(exact('sliding prefill v2 (8 warps) == decode', run(ctas8, False, rws=True), dec))
            with env(MG_ATTN_RING_PF=0):  # cold prefill r3: cp.async ring K / V (default) == plain loads
                plain = run(ctas8, False, rws=True)
            res.append(exact('sliding prefill r3 (cp.async K / V) == plain loads', run(ctas8, False, rws=True), plain))
            ones = [[t, t + 1, t, t + 1] for t in range(T)]  # perf round 1: the cooperative kernel (W = 1 buckets)
            coop = run(ones, True)
            with env(MG_ATTN_COOP=0):
                old = run(ones, True)
            res += [exact('coop single rows == attn_kernel single rows', coop, old), exact('coop single rows == decode', coop, dec)]
            with env(MG_ATTN_FCOMB=0):  # decode r5: the combine inside the coop kernel == the combine kernel
                nf = run(ones, True)
            res += [exact('r5: sliding coop fused combine == combine kernel', coop, nf),
                    exact('r5: sliding coop fused combine, second call', run(ones, True), nf)]
            res.append(exact('4-row verify CTAs == decode (spec perf)', run(_rows_ctas(starts, 4), True), dec))
        else:
            pre = run(
                [
                    [t, min(t + 4, starts[j + 1]), starts[j], starts[j + 1]]
                    for j in range(len(i))
                    for t in range(starts[j], starts[j + 1], 4)
                ],
                False,
            )
            res.append(close('sliding prefill (ring + scratch) vs kref', pre, want, rel=2.0**-6, floor=2.0**-9))
            res.append(exact('sliding prefill v2 (8 warps, ring + scratch) == v1', run(ctas8, False, rws=True), pre))
            with env(MG_ATTN_RING_PF=0):  # cold prefill r3: cp.async ring K / V (default) == plain loads
                plain = run(ctas8, False, rws=True)
            res.append(exact('sliding prefill r3 (cp.async K / V) == plain loads', run(ctas8, False, rws=True), plain))
            # after attention: the chunk's last min(T, R) rows go to the ring (kref.kv_ring_write)
            flags = torch.zeros(T, dtype=torch.int32)
            for j, s in enumerate(i):
                n = len(s['new'])
                flags[starts[j] + max(0, n - R) : starts[j + 1]] = 2
            ops.scratch_to_ring(KS, VS, POS, RS, dev_t(flags, dev), RING, li)
            for j, s in enumerate(i):
                kref.kv_ring_write(
                    ring[j],
                    li,
                    torch.arange(s['p0'], s['p0'] + len(s['new'])),
                    s['new'][:, 0].float(),
                    s['new'][:, 1].float(),
                )
            res.append(exact('scratch_to_ring == kref.kv_ring_write', RING, ring))
        return res

    return make, ref, gpu


@case('attn sliding decode across ring wrap / window edge', small=True)
def _c18():
    return _attn_sliding_case([(10, 1), (2047, 2), (5000, 16), (2112 * 3 + 7, 3)], 18)


@case('attn sliding prefill chunk (ring + scratch)')
def _c19():
    return _attn_sliding_case([(3000, 300), (0, 77)], 19, prefill=True)


# tree spec (ARCHITECTURE §8 "tree spec"): verify rows of a draft tree (tmask: per-row ancestor masks, index.h
# tree_key) == the W = 1 decode of each row's path (its ancestors' K / V moved to anchor + depth), bit for bit, on
# coop, coop2, the coop / coop2 split and with the verify kernel on (tree rows stay on the coop kernels)
TREE_PAR = [0, 0, 1, 2, 1, 4, 3, 3, 5, 6, 7, 9, 8, 12, 10]  # parent row of rows 1..15 (row 0 = the anchor)


def _tree_par64():
    """spec r8: a 63-node tree (the 64-row bucket), depth <= 15, parents before children; rows past 31 hang off
    paths that cross the 32-bit word of the masks."""
    par, dep, x = [], [0], 12345
    for r in range(1, 64):
        while True:
            x = (x * 1103515245 + 12345) % (1 << 31)
            p = x % r
            if dep[p] < 15:
                break
        par.append(p)
        dep.append(dep[p] + 1)
    return par


def _tree_meta(tpar=None):
    par, dep, msk = [-1] + (TREE_PAR if tpar is None else tpar), [0], [1]
    for r in range(1, len(par)):
        dep.append(dep[par[r]] + 1)
        msk.append(msk[par[r]] | (1 << r))
    anc = [[i for i in range(64) if (m >> i) & 1] for m in msk]  # the row's path in row indices (depth order)
    return dep, msk, anc


def _attn_tree_case(glob, ctx, seed, tpar=None):
    tpar = TREE_PAR if tpar is None else tpar
    n = len(tpar) + 1
    R, SW, li, Wn = 2112, 3, 1, 2048

    def make():
        g = gen(seed)
        last = ctx + n
        d = dict(q=torch.randn(n, NH, HD, generator=g).to(BF), gate=torch.randn(n, NH * HD, generator=g).to(BF))
        if glob:
            d['rows'] = _pages(g, last)
        else:
            d['kv'] = torch.randn(last, 2, NKV, HD, generator=g).to(BF)  # (positions < max(0, ctx - 2047) unused)
        return d

    def path_keys(i, r):
        """Keys of row r's W = 1 path decode: the context, then its ancestors' storage rows at anchor + depth."""
        dep, _, anc = _tree_meta(tpar)
        src = list(range(ctx)) + [ctx + a for a in anc[r]]
        if glob:
            k, v = kref.kv_page_read({nm: t[src] for nm, t in i['rows'].items()})
            return k.to(BF), v.to(BF), src
        return i['kv'][src, 0], i['kv'][src, 1], src

    def ref(i):
        dep, _, _ = _tree_meta(tpar)
        out = []
        for r in range(n):
            k, v, _ = path_keys(i, r)
            out.append(kref.attention(i['q'][r:r + 1], torch.tensor([ctx + dep[r]]), k, v, torch.arange(len(k)),
                                      window=0 if glob else Wn, gate=i['gate'][r:r + 1]))
        return {'out': torch.cat(out).view(n, NH * HD)}

    def gpu(i, rf, dev, ops):
        dep, msk, _ = _tree_meta(tpar)
        msk = [m - (1 << 64) if m >= 1 << 63 else m for m in msk]  # (int64 two's complement)
        Gl, gl = 3, 2
        Q, GATE = dev_t(i['q'], dev), dev_t(i['gate'], dev)

        def store(layout):  # layout: storage position -> source row of i (pages / ring of sequence slot 0)
            if glob:
                npg = (len(layout) + 255) // 256 + 1
                pool = {nm: torch.zeros(npg * 256, Gl, NKV, 64 if nm in 'kv' else 8, dtype=U8) for nm in
                        ('k', 'ks', 'v', 'vs')}
                perm = torch.randperm(npg, generator=gen(seed + 1))
                tbl = perm[:npg - 1].int().view(1, -1)
                p = torch.arange(len(layout))
                sl = tbl[0, p // 256].long() * 256 + p % 256
                for nm in pool:
                    pool[nm][sl, gl] = i['rows'][nm][layout].view(U8)
                return {nm: dev_t(t, dev) for nm, t in pool.items()}, dev_t(tbl, dev)
            ring = torch.zeros(1, R, SW, 2, NKV, HD, dtype=BF)
            p = torch.arange(max(0, len(layout) - R), len(layout))  # (the last R positions: 64 tree rows fit)
            ring[0, p % R, li] = i['kv'][torch.tensor(layout)[p]]
            return dev_t(ring, dev), None

        def run(st, rows, pos, tm, c2=0):
            T = len(rows)
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            J = int(kref_group(int(max(pos)))) + 1 if glob else 6
            cta = dev_t(torch.tensor([[t, t + 1, 0, T] for t in range(T)], dtype=torch.int32), dev)
            kw = dict(part_o=torch.empty(T, NH, J, HD, device=dev), part_ml=torch.empty(T, NH, J, 2, device=dev),
                      row_cta=dev_t(torch.arange(T, dtype=torch.int32), dev), row_ws=None,
                      tmask=None if tm is None else dev_t(torch.tensor(tm, dtype=torch.int64), dev))
            POS = dev_t(torch.tensor(pos, dtype=torch.int32), dev)
            RS = dev_t(torch.zeros(T, dtype=torch.int32), dev)
            if glob:
                (P, TBL) = st
                ops.attention(Q[rows], GATE[rows], out, POS, RS, cta, NKV, SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL,
                              P['k'], P['ks'], P['v'], P['vs'], TBL, gl, None, 0, None, None, None, None, None,
                              coop2_from=c2, **kw)
            else:
                ops.attention(Q[rows], GATE[rows], out, POS, RS, cta, NKV, SCALE, Wn, me.G_SLIDING, me.ATTN_SLIDING,
                              None, None, None, None, None, 0, st[0], li, None, None, None, None, None,
                              coop2_from=c2, **kw)
            return out

        res = []
        tree_st = store(list(range(ctx + n)))
        pos = [ctx + x for x in dep]
        rows = list(range(n))
        paths = torch.zeros(n, NH * HD, dtype=BF, device=dev)
        for r in range(n):
            _, _, src = path_keys(i, r)
            paths[r] = run(store(src), [r], [ctx + dep[r]], None)[0]
        res.append(close('path decode vs kref', paths, rf['out'], rel=2.0**-6, floor=2.0**-9))
        modes = [('coop', 1, 0), ('default', 3, 0)] + ([('coop2', 2, 0), ('split', 3, ctx + 8),
                                                         ('verify kernel on', 3, 1 << 32)] if glob else [])
        for name, coop, c2 in modes:
            with env(MG_ATTN_COOP=coop):
                tr = run(tree_st, rows, pos, msk, c2=c2)
            res.append(exact(f'tree rows == path decode ({name})', tr, paths))
            with env(MG_ATTN_COOP=coop, MG_ATTN_FCOMB=0):  # decode r5: combine kernel == fused (paths: fused)
                tr = run(tree_st, rows, pos, msk, c2=c2)
            res.append(exact(f'r5: tree rows, combine kernel == path decode ({name})', tr, paths))
        for ncp in ((0, 3) if glob else ()):  # decode attn r6: the persistent split-unit kernel's tree instantiation
            with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp):
                tr = run(tree_st, rows, pos, msk)
            res.append(exact(f'r6: tree rows, coop3 (P {ncp or "auto"}) == path decode', tr, paths))
            with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp, MG_ATTN_COOP3_B2=0):
                tr = run(tree_st, rows, pos, msk)
            res.append(exact(f'r13: tree rows, coop3 r6 body (P {ncp or "auto"}) == path decode', tr, paths))
            with env(MG_ATTN_COOP=4, MG_ATTN_COOP3_P=ncp, MG_ATTN_COOP3_R14=1):
                tr = run(tree_st, rows, pos, msk)
            res.append(exact(f'r14: tree rows, coop3 r14 body (P {ncp or "auto"}) == path decode', tr, paths))
        # a linear request through tmask (masks 1, 11, 111, ...) == no tmask
        lin = [(1 << (r + 1)) - 1 for r in range(n)]
        lin = [m - (1 << 64) if m >= 1 << 63 else m for m in lin]
        res.append(exact('linear masks == no tmask', run(tree_st, rows, list(range(ctx, ctx + n)), lin),
                         run(tree_st, rows, list(range(ctx, ctx + n)), None)))
        return res

    return make, ref, gpu


@case('attn tree verify global == path decode (page / group edge)', small=True)
def _ct1():
    return _attn_tree_case(True, 4090, 41)


@case('attn tree verify global == path decode (short)', small=True)
def _ct2():
    return _attn_tree_case(True, 250, 42)


@case('attn tree verify sliding == path decode (ring wrap)', small=True)
def _ct3():
    return _attn_tree_case(False, 2112 * 2 + 2100, 43)


# spec r8: 63-node trees (the 64-row bucket, 64-bit masks)
@case('r8: attn tree64 verify global == path decode (page / group edge)', small=True)
def _ct4():
    return _attn_tree_case(True, 4070, 44, _tree_par64())


@case('r8: attn tree64 verify sliding == path decode (ring wrap)', small=True)
def _ct5():
    return _attn_tree_case(False, 2112 * 2 + 2080, 45, _tree_par64())


@case('attn global prefill chunked == whole')
def _c20():
    def make():
        g = gen(20)
        n = 1200
        return dict(
            rows=_pages(g, n),
            q=torch.randn(n, NH, HD, generator=g).to(BF),
            gate=torch.randn(n, NH * HD, generator=g).to(BF),
        )

    def ref(i):
        k, v = kref.kv_page_read(i['rows'])
        n = len(k)
        return {'out': kref.attention(i['q'], torch.arange(n), k.to(BF), v.to(BF), torch.arange(n), gate=i['gate'])}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        n = len(i['q'])
        Gl, gl = 2, 0
        np_ = math.ceil(n / 256)
        pool = {nm: torch.zeros(np_ * 256, Gl, NKV, 64 if nm in 'kv' else 8, dtype=U8) for nm in ('k', 'ks', 'v', 'vs')}
        for nm in pool:
            pool[nm][:n, gl] = i['rows'][nm].view(U8)
        P = {nm: dev_t(t, dev) for nm, t in pool.items()}
        tbl = dev_t(torch.arange(np_, dtype=torch.int32)[None], dev)
        Q, GATE = dev_t(i['q'], dev), dev_t(i['gate'], dev)

        def run(c0, c1, v2=False):  # chunk rows [c0, c1) as one prefill step (v2: perf round 2's 8-warp kernel)
            T = c1 - c0
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            k = 8 if v2 else 4
            cta = torch.tensor([[t, min(t + k, T), 0, T] for t in range(0, T, k)], dtype=torch.int32)
            ws = torch.full((T * NH * (HD + 2),), float('nan'), device=dev) if v2 else None
            ops.attention(
                Q[c0:c1].contiguous(),
                GATE[c0:c1].contiguous(),
                out,
                dev_t(torch.arange(c0, c1, dtype=torch.int32), dev),
                torch.zeros(T, dtype=torch.int32, device=dev),
                dev_t(cta, dev),
                NKV,
                SCALE,
                0,
                me.G_GLOBAL,
                me.ATTN_GLOBAL,
                P['k'],
                P['ks'],
                P['v'],
                P['vs'],
                tbl,
                gl,
                None,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                ws,
                coop2_from=0,
            )
            return out

        whole = run(0, n)
        chunked = torch.cat([run(0, 333), run(333, 512), run(512, 1100), run(1100, n)])
        whole2 = run(0, n, True)
        chunked2 = torch.cat([run(0, 333, True), run(333, 512, True), run(512, 1100, True), run(1100, n, True)])
        return [
            close('prefill vs kref', whole, r['out'].view(n, -1), rel=2.0**-6, floor=2.0**-9),
            exact('chunked == whole', chunked, whole),
            exact('prefill v2 whole == v1 whole', whole2, whole),
            exact('prefill v2 chunked == whole', chunked2, whole2),
        ]

    return make, ref, gpu


def close_p8(label, got, want, vmax, rel, floor, groups=NH, rms=2.0**-10, frac=0.005):
    """fp8 kernel vs kref.attn_prefill_fp8: `close` per (row, head), except a few heads where one key's p * 256 sits
    at an e4m3 rounding midpoint and a last-ulp score difference (fp32 accumulation order of the bf16 QK^T in mode 2,
    expf) rounds it the other way: that moves one weight by one e4m3 step (<= 1/16 of p's scale) and the head by <=
    max|V8| / 16 per flip. Window fp8 #1 (random pages, mode 2): 34 elements in 1 head of 19,200 out of tolerance
    (err 0.117, a key at p = 0.65625 = 168 / 256, a midpoint); kernel and kref equally far from an fp64 unrounded
    reference (rel rms 0.023984 vs 0.023984, worst head 0.493 both). Allowed: heads failing `close` <= frac, each
    within 2 flips (max|V8| / 8), and rel rms kernel vs kref <= rms (measured 1.8e-4)."""
    got, want = got.cpu().float(), want.cpu().float()
    g, w = got.view(got.shape[0], groups, -1), want.view(want.shape[0], groups, -1)
    err = (g - w).abs()
    tol = rel * w.abs() + floor * w.reshape(len(w), -1).abs().amax(-1)[:, None, None] + 1e-30
    badh = (err > tol).any(-1)
    worst = float(err[badh].max()) if badh.any() else 0.0
    rr = float((g - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt().clamp_min(1e-30))
    ok = bool(torch.isfinite(g).all()) and float(badh.float().mean()) <= frac and worst <= vmax / 8 and rr <= rms
    return _res(label, ok, f'{int(badh.sum())} of {badh.numel()} heads outside close (worst {worst:.3g}, allowed '
                f'{vmax / 8:.3g}), rel rms {rr:.2e}', got, want)


def _real_pages(g, n):
    """Page rows shaped like the model's global layers (logs: |k| <= 9, |v| <= 36, |q| <= 43): k = weightless
    rms-norm of anisotropic noise, v ~ 0.8 N(0, 1) with a few large rows, NVFP4 as kv_page_write writes them."""
    kf = torch.randn(n, NKV, HD, generator=g) * torch.linspace(0.2, 2.0, HD)
    kf = kf / (kf.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
    vf = torch.randn(n, NKV, HD, generator=g) * 0.8
    vf[::97] *= 20.0  # outlier rows (sink-like), up to ~|v| 60
    return kf, kref.kv_page_write(kf, vf)


def _q_like(g, n, kf=None):
    """q = rms(q) * 3.87, partly aligned with keys (peaked rows) when kf is given."""
    q = torch.randn(n, NH, HD, generator=g)
    if kf is not None:
        q = q + 0.7 * kf[torch.randint(0, len(kf), (n,), generator=g)].repeat_interleave(NH // NKV, 1)
    return (q / (q.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt() * 3.87).to(BF)


def _attn_fp8_case(scen, seed):
    """fp8 prefill attention (MG_ATTN_FP8=1 / 2) vs kref.attn_prefill_fp8 (its exact contract, tolerance for the MMA
    accumulation order and expf), chunked == whole bit for bit, the flag off == the bf16 prefill kernel, decode rows
    unchanged by the flag (decode stays bf16), and the fp8 error vs the bf16 contract (info). scen: (keys, query rows
    at the end, chunk cuts, real-shaped data?)."""
    n, nq, cuts, real = scen

    def make():
        g = gen(seed)
        if real:
            kf, rows = _real_pages(g, n)
            q = _q_like(g, nq, kf[n - nq:])
        else:
            rows, q = _pages(g, n), (torch.randn(nq, NH, HD, generator=g) * 3.87).to(BF)
        return dict(rows=rows, q=q, gate=torch.randn(nq, NH * HD, generator=g).to(BF))

    def ref(i):
        k, v = kref.kv_page_read(i['rows'])
        k, v, kp = k.to(BF), v.to(BF), torch.arange(n)
        qp = torch.arange(n - nq, n)
        r = {'f8': kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL),
             'pv8': kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL, qk8=False),
             'bf16': kref.attention(i['q'], qp, k, v, kp, gate=i['gate'])}
        if real:  # (fp8x 7's f16 QK^T sums / 8's fixed K scale are sized for the model's normed k, not full-range pages)
            r['f8f'] = kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL, fast=True)
            r['f8i'] = kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL, i8=True)
            r['f8fp'] = kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL, fast=True,
                                              fast_pv=True)  # (cold prefill r9: fp8x 13)
            r['f8pc'] = kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL, fast=True,
                                              poly=True, cr=True)  # (cold prefill r12: fp8x 16)
            r['f8p'] = kref.attn_prefill_fp8(i['q'], qp, k, v, kp, gate=i['gate'], G=me.G_GLOBAL, fast=True,
                                             poly=True)  # (fp8x 17)
        return r

    def gpu(i, r, dev, ops):
        Gl, gl = 2, 1
        np_ = math.ceil(n / 256)
        pool = {nm: torch.zeros(np_ * 256, Gl, NKV, 64 if nm in 'kv' else 8, dtype=U8) for nm in ('k', 'ks', 'v', 'vs')}
        for nm in pool:
            pool[nm][:n, gl] = i['rows'][nm].view(U8)
        perm = torch.randperm(np_, generator=gen(seed + 1))
        tbl = dev_t(perm.int()[None], dev)
        P = {}
        for nm in pool:  # logical page j at physical page perm[j] (the table's slot)
            src = pool[nm].view(np_, 256, Gl, NKV, -1)
            dst = torch.empty_like(src)
            dst[perm] = src
            P[nm] = dev_t(dst.view(np_ * 256, Gl, NKV, -1), dev)
        Q, GATE = dev_t(i['q'], dev), dev_t(i['gate'], dev)
        p0 = n - nq

        PL = {nm: lmaj(t) for nm, t in P.items()}

        def run(c0, c1, decode=False, kv=False, split=None, pg=None, cr=8):
            """query rows [c0, c1) (of the nq) as one prefill step (8-row CTAs, row_ws); kv: with the kvs table (cold
            prefill: the fp8 v2 kernel under MG_ATTN_FP8=1); split: rows from there on are a second sequence"""
            pg = pg or P
            T = c1 - c0
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            pos = dev_t(torch.arange(p0 + c0, p0 + c1, dtype=torch.int32), dev)
            kvs = None
            if decode:  # every row its own decode CTA (the W = 1 buckets' coop kernels)
                J = int(kref_group(p0 + c1 - 1)) + 1
                cta = torch.tensor([[t, t + 1, t, t + 1] for t in range(T)], dtype=torch.int32)
                kw = dict(part_o=torch.empty(T, NH, J, HD, device=dev), part_ml=torch.empty(T, NH, J, 2, device=dev),
                          row_cta=dev_t(torch.arange(T, dtype=torch.int32), dev), row_ws=None)
            else:
                bs = [0, T] if split is None else [0, split - c0, T]
                cta = torch.tensor([[t, min(t + cr, b), a, b] for a, b in zip(bs, bs[1:]) for t in range(a, b, cr)],
                                   dtype=torch.int32)  # (cr: rows per CTA; 12 = model.py's r13 global table)
                kw = dict(part_o=None, part_ml=None, row_cta=None,
                          row_ws=torch.full((T * NH * (HD + 2),), float('nan'), device=dev))
                if kv:
                    kvs = torch.tensor([[a, p0 + c0 + b] for a, b in zip(bs, bs[1:])], dtype=torch.int32)
            ops.attention(Q[c0:c1].contiguous(), GATE[c0:c1].contiguous(), out, pos,
                          torch.zeros(T, dtype=torch.int32, device=dev), dev_t(cta, dev), NKV, SCALE, 0, me.G_GLOBAL,
                          me.ATTN_GLOBAL, pg['k'], pg['ks'], pg['v'], pg['vs'], tbl, gl, None, 0, None, None, None,
                          None, None, kw['part_o'], kw['part_ml'], kw['row_cta'], kw['row_ws'], 0, None, kvs)
            return out

        def chunked(kv=False, cr=8):
            b = [0] + list(cuts) + [nq]
            return torch.cat([run(a, c, kv=kv, cr=cr) for a, c in zip(b, b[1:])])

        res = []
        bf_default = run(0, nq)
        with env(MG_ATTN_FP8=0):
            res.append(exact('MG_ATTN_FP8=0 == default (bf16 prefill v2)', run(0, nq), bf_default))
        vmax = float(kref.e4m3s(kref.kv_page_read(i['rows'])[1]).float().abs().max())  # max |V8|
        for mode, key, tol in ((1, 'f8', (2.0**-6, 2.0**-8)), (2, 'pv8', (2.0**-6, 2.0**-9))):
            with env(MG_ATTN_FP8=mode):
                whole, ch = run(0, nq), chunked()
                dec = run(0, min(nq, 24), decode=True)
            want = r[key].view(nq, -1)
            res += [close_p8(f'fp8 mode {mode} vs kref.attn_prefill_fp8', whole, want, vmax, *tol),
                    exact(f'fp8 mode {mode} chunked == whole', ch, whole),
                    _res(f'fp8 mode {mode} output finite', bool(torch.isfinite(whole.float()).all()), 'finite?',
                         whole, want)]
            with env(MG_ATTN_FP8=0):
                dec0 = run(0, min(nq, 24), decode=True)
            res.append(exact(f'fp8 mode {mode}: decode rows unchanged (bf16)', dec, dec0))
            with env(MG_ATTN_FP8=mode, MG_ATTN_FP8X=10 if mode == 1 else 3):  # decode attn r7: layer-major pool
                res.append(exact(f'r7: fp8 mode {mode}: layer-major pool == token-major (kv8 fill / prefill)',
                                 run(0, nq, kv=mode == 1, pg=PL), run(0, nq, kv=mode == 1)))
            if mode == 1:  # cold prefill: the v2 kernel (e4m3 K / V scratch) == the first fp8 kernel, bit for bit
                for x in (1, 2, 3, 4, 5, 6, 9, 11):  # (3-5: r2 / r3 ping-pong; 6: r7 bulk; 9 / 11: r8 V transposed ..)
                    with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x):
                        res += [exact(f'fp8x {x} == fp8 (whole)', run(0, nq, kv=True), whole),
                                exact(f'fp8x {x} chunked == whole', chunked(kv=True), whole),
                                exact(f'fp8x {x} two sequences in one call == whole',
                                      run(0, nq, kv=True, split=cuts[1]), whole)]
                    with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x, MG_KV8_MB=2):  # 4,096-key pieces (row state carried)
                        res.append(exact(f'fp8x {x} in {math.ceil(n / 4096)} key pieces == whole',
                                         run(0, nq, kv=True), whole))
                for x, key in ((7, 'f8f'), (8, 'f8i'), (13, 'f8fp'), (16, 'f8pc'), (17, 'f8p')) if real else ():
                    with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x):
                        wx = run(0, nq, kv=True)
                        res += [close_p8(f'fp8x {x} vs kref.attn_prefill_fp8 {key}', wx, r[key].view(nq, -1), vmax,
                                         2.0**-4, 2.0**-6, rms=2.0**-6, frac=0.05),
                                exact(f'fp8x {x} chunked == whole', chunked(kv=True), wx),
                                exact(f'fp8x {x} two sequences in one call == whole',
                                      run(0, nq, kv=True, split=cuts[1]), wx)]
                    with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x, MG_KV8_MB=2):
                        res.append(exact(f'fp8x {x} in {math.ceil(n / 4096)} key pieces == whole', run(0, nq, kv=True),
                                         wx))
                    # r8: 7 + V transposed (+ deferred folds); r10 DR; r13: 18 = 10 on 3 warpgroups, on the 12-row
                    # CTAs model.py gives it (cr 12) and on 8-row ones (group 2 idle); 7 on 12-row CTAs too
                    for y, cr in ((10, 8), (12, 8), (14, 8), (15, 8), (18, 12), (18, 8), (7, 12)) if x == 7 else ():
                        tg = '' if cr == 8 else f' ({cr}-row CTAs)'
                        with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=y):
                            res += [exact(f'fp8x {y} == fp8x 7 (whole){tg}', run(0, nq, kv=True, cr=cr), wx),
                                    exact(f'fp8x {y} chunked == fp8x 7{tg}', chunked(kv=True, cr=cr), wx),
                                    exact(f'fp8x {y} two sequences in one call == fp8x 7{tg}',
                                          run(0, nq, kv=True, split=cuts[1], cr=cr), wx)]
                        with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=y, MG_KV8_MB=2):
                            res.append(exact(f'fp8x {y} in {math.ceil(n / 4096)} key pieces == fp8x 7{tg}',
                                             run(0, nq, kv=True, cr=cr), wx))
                    if x == 7:  # r13: 18's short calls take 10's key-split kernel (12-row CTAs: it loops) == 7
                        with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=18, MG_ATTN_KSPLIT_S=3):
                            res.append(exact('fp8x 18 key split S 3 (12-row CTAs, r13) == fp8x 7',
                                             run(0, nq, kv=True, cr=12), wx))
                    b16 = r['bf16'].view(nq, -1).float()
                    ex_ = float((wx.cpu().float() - b16).pow(2).mean().sqrt() / b16.pow(2).mean().sqrt())
                    e1 = float((whole.cpu().float() - b16).pow(2).mean().sqrt() / b16.pow(2).mean().sqrt())
                    res.append(_res(f'fp8x {x} vs bf16 contract within 1.1x of fp8 mode 1', ex_ <= 1.1 * e1 + 1e-4,
                                    f'rel rms {ex_:.4f} vs {e1:.4f}', wx, whole))
            if mode == 1:  # r12: key-split calls (MG_ATTN_KSPLIT, variants 3 / 10) == the unsplit launches
                res += _ksplit_checks(run, chunked, nq, cuts[1], (3, 10, 16) if real else (3,))
            b16, w = r['bf16'].view(nq, -1).float(), whole.cpu().float()
            rel = float((w - b16).pow(2).mean().sqrt() / b16.pow(2).mean().sqrt())
            krel = float((want.float() - b16).pow(2).mean().sqrt() / b16.pow(2).mean().sqrt())
            res.append((f'fp8 mode {mode} vs bf16 contract (info)', True,
                        f'rel rms err {rel:.4f} (kref {krel:.4f}), max abs {float((w - b16).abs().max()):.3g}'))
        return res

    return make, ref, gpu


def _ksplit_checks(run, chunked, nq, cut, xs):
    """r12: per variant, the key-split path (auto S, forced S 2 / 3 / 5, with 2-group pieces) == MG_ATTN_KSPLIT=0,
    whole (nq rows) / chunked / two sequences in one call (the second from row `cut`). run / chunked: an fp8 case's
    closures."""
    res = []
    for x in xs:
        with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x, MG_ATTN_KSPLIT=0):
            w0, c0, s0 = run(0, nq, kv=True), chunked(kv=True), run(0, nq, kv=True, split=cut)
        for S in (0, 2, 3, 5):
            for mb in (64, 4):  # (MG_KV8_MB 4: 2-group pieces, the group states' scratch holds T <= ~120 rows)
                tag = f'r12: fp8x {x} key split S {S or "auto"}' + (' (2-group pieces)' if mb == 4 else '')
                with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x, MG_ATTN_KSPLIT_S=S, MG_KV8_MB=mb):
                    res += [exact(f'{tag} == unsplit (whole)', run(0, nq, kv=True), w0),
                            exact(f'{tag} chunked == unsplit chunked', chunked(kv=True), c0),
                            exact(f'{tag} two sequences == unsplit', run(0, nq, kv=True, split=cut), s0)]
    return res


def _attn_ksplit_case(n, nq, cuts, seed):
    """r12 (MG_ATTN_KSPLIT): short prefill chunks at long context (key split, several 32-group pieces) == the unsplit
    launches bit for bit, variants 3 / 10, chunked / two sequences / forced S / small pieces; real-shaped K / V / q.
    No kref (the fp8 cases above hold the numerics; this one is bits only)."""

    def make():
        g = gen(seed)
        kf, rows = _real_pages(g, n)
        return dict(rows=rows, q=_q_like(g, nq, kf[n - nq:]), gate=torch.randn(nq, NH * HD, generator=g).to(BF))

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        Gl, gl, np_ = 1, 0, math.ceil(n / 256)
        P = {}
        for nm in ('k', 'ks', 'v', 'vs'):
            t = torch.zeros(np_ * 256, Gl, NKV, 64 if nm in 'kv' else 8, dtype=U8)
            t[:n, gl] = i['rows'][nm].view(U8)
            P[nm] = dev_t(lmaj(t), dev)
        tbl = dev_t(torch.arange(np_, dtype=torch.int32)[None], dev)
        Q, GATE, p0 = dev_t(i['q'], dev), dev_t(i['gate'], dev), n - nq

        def run(c0, c1, kv=True, split=None):
            T = c1 - c0
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            bs = [0, T] if split is None else [0, split - c0, T]
            cta = torch.tensor([[t, min(t + 8, b), a, b] for a, b in zip(bs, bs[1:]) for t in range(a, b, 8)],
                               dtype=torch.int32)
            kvs = torch.tensor([[a, p0 + c0 + b] for a, b in zip(bs, bs[1:])], dtype=torch.int32)
            ops.attention(Q[c0:c1].contiguous(), GATE[c0:c1].contiguous(), out,
                          dev_t(torch.arange(p0 + c0, p0 + c1, dtype=torch.int32), dev),
                          torch.zeros(T, dtype=torch.int32, device=dev), dev_t(cta, dev), NKV, SCALE, 0, me.G_GLOBAL,
                          me.ATTN_GLOBAL, P['k'], P['ks'], P['v'], P['vs'], tbl, gl, None, 0, None, None, None, None,
                          None, None, None, None, torch.full((T * NH * (HD + 2),), float('nan'), device=dev), 0, None,
                          kvs)
            return out

        def chunked(kv=True):
            b = [0] + list(cuts) + [nq]
            return torch.cat([run(a, c) for a, c in zip(b, b[1:])])

        return _ksplit_checks(run, chunked, nq, cuts[1], (3, 10))

    return make, ref, gpu


@case('attn global prefill fp8 r12: 1 / 4 / 100 / 195-row chunks at 140k (key split == unsplit)')
def _c31():
    return _attn_ksplit_case(140000, 300, (1, 5, 105), 31)


@case('attn global prefill fp8: 1,200 rows from 0 (real-shaped K / V / q)')
def _c28():
    return _attn_fp8_case((1200, 1200, (333, 512, 1100), True), 28)


@case('attn global prefill fp8: 300 rows at 8,800 (group boundaries, real-shaped)')
def _c29():
    return _attn_fp8_case((9100, 300, (7, 140, 296), True), 29)


@case('attn global prefill fp8: random pages (full e2m1 / scale range), 600 rows at 4,000')
def _c30():
    return _attn_fp8_case((4600, 600, (64, 65, 400), False), 30)


# ------------------------------------------------------------------------------------------------ sparse global attention
# ARCHITECTURE §6 "sparse global attention" (csrc/sparse.cuh, sparse.py): the summaries and the selection against
# kref (bit-exact: the selection is discrete), and the virtual tables against compacted pools (the dense kernels on
# the kept pages only, bit for bit), the full budget against dense.
@case('sparse: kv_summary (13 layers, both pool layouts, partial / zero pages) == kref', small=True)
def _csp1():
    ids = [[1, 256], [7, 256], [12, 100], [0, 256], [3, 0], [39, 1]]

    def make():
        g = gen(41)
        return dict(pk=torch.randint(0, 256, (40 * 256, 13, NKV, 64), generator=g, dtype=U8),
                    pks=torch.randint(0x28, 0x40, (40 * 256, 13, NKV, 8), generator=g, dtype=U8))

    def ref(i):
        from tests import kemu
        km = torch.zeros(40, 13, NKV, 2, HD, dtype=BF)
        kemu.Emu()._kv_summary(i['pk'], i['pks'], torch.tensor(ids, dtype=torch.int32), km)
        return {'km': km}

    def gpu(i, r, dev, ops):
        res = []
        for lm in (False, True):
            pk, pks = (dev_t(lmaj(i['pk']), dev), dev_t(lmaj(i['pks']), dev)) if lm else \
                (dev_t(i['pk'], dev), dev_t(i['pks'], dev))
            km = torch.zeros(40, 13, NKV, 2, HD, dtype=BF, device=dev)
            ops.kv_summary(pk, pks, dev_t(torch.tensor(ids, dtype=torch.int32), dev), km)
            res.append(exact(f'kv_summary ({"layer" if lm else "token"}-major) == kref', km, r['km']))
        return res

    return make, ref, gpu


def _sp_desc(units):
    """sparse.py descriptor block from [(row0, rows, table row, Plan, out row, first slot[, rows a pooled query, score
    kind[, per kv head]])] (+ the tile-count row) -> (desc, score entries)."""
    import sparse
    d, soff = torch.zeros(len(units) + 1, sparse.SD, dtype=torch.int32), 0
    for u, (r0, n, trow, p, out, slot, *x) in enumerate(units):
        if p is None:
            continue
        sub, score, heads = (list(x) + [0])[:3] if x else (n, 0, 0)
        d[u] = torch.tensor([r0, n, trow, p.ns, p.nc, p.k, p.rs, p.re, out, soff, 0, slot, sub, score, heads],
                            dtype=torch.int32)
        soff += p.nc * (1 + heads)
    t = -(-d[:-1, sparse.SD_NC] // sparse.PT)  # (skipped rows too: the kernel's search needs nondecreasing starts)
    d[:-1, sparse.SD_T0] = torch.cumsum(t, 0) - t
    d[len(units), 0] = t.sum()
    return d, max(soff, 1)


@case('sparse: selection (pool / 2 score passes / pick -> virtual tables) == kref: ties, K = all, 8,192 candidates, '
      'sub-queries, centre score, one-row blocks')
def _csp2():
    import sparse
    NP, ST = 6001, 8200

    def make():
        g = gen(42)
        a = (torch.randn(NP, 2, NKV, 1, HD, generator=g).abs() * 2).to(BF).float()
        km = torch.cat([-a, a * torch.rand(NP, 2, NKV, 1, HD, generator=g).to(BF).float()], 3)
        km[100:141] = km[50]  # equal summaries: equal bounds (ties to the lower index)
        km[0] = 0
        tbl = torch.zeros(10, ST, dtype=torch.int32)
        perm = torch.randperm(NP - 1, generator=g).to(torch.int32) + 1
        tbl[0, :NP - 1], tbl[1, :NP - 1], tbl[2, :8192] = perm, perm.flip(0), torch.arange(8192) % 6000 + 1
        P = sparse.Plan
        units = [(0, 1, 0, P(1, 4000, 256, 4001, 4009, 0), 3, 0), (1, 128, 1, P(2, 5990, 64, 5992, 6000, 0), 4, 1, 16, 0),
                 (0, 0, 0, None, 0, 9), (129, 1, 0, P(1, 300, 300, 301, 305, 0), 5, 9, 1, 1),
                 (130, 7, 0, P(40, 110, 17, 150, 151, 0), 6, 10, 3, 1),
                 (137, 64, 2, P(0, 8192, 4000, 8192, 8192, 0), 7, 13, 8, 0),
                 (140, 20, 1, P(3, 2500, 300, 2503, 2510, 0), 8, 21, 8, 1, 1)]  # (sparse r3: per kv head, rows 8 / 9)
        rows1 = [(r, 1, 0, P(1, 3000, 200, 3001, 3005, 0), 3 + j, j, 1, j % 2) for j, r in enumerate((0, 129, 200))]
        desc, nsc = _sp_desc(units)
        desc1, _ = _sp_desc(rows1)
        q = torch.randn(201, NH, HD, generator=g)
        q = (q / (q.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt() * 3.87).to(BF)
        return dict(km=km.to(BF), tbl=tbl, desc=desc, desc1=desc1, q=q, nsc=torch.tensor(nsc))

    def ref(i):
        from tests import kemu
        out = {}
        for k, inrow in (('desc', 0), ('desc1', 1)):
            t = i['tbl'].clone()
            kemu.Emu()._sparse_select(i['q'], i[k], t, i['km'], 1, None, None, None, inrow)
            out['tbl' + k[4:]] = t
        return out

    def gpu(i, r, dev, ops):
        q, km = dev_t(i['q'], dev), dev_t(i['km'], dev)
        res = []
        for run, k, inrow in ((0, 'desc', 0), (1, 'desc', 0), (0, 'desc1', 1), (1, 'desc1', 1)):
            desc, t = dev_t(i[k], dev), dev_t(i['tbl'], dev)
            qv, hm = torch.zeros(32, NH, HD, device=dev), torch.zeros(32, NH, dtype=torch.int32, device=dev)
            sc = torch.zeros(int(i['nsc']), device=dev)
            if run == 0:
                ops.sparse_select(q, desc, t, km, 1, qv, hm, sc, inrow)
                ops.sparse_select(q, desc, t, km, 1, qv, hm, sc, inrow)  # (again: the pick left hmax at 0)
            else:  # (inside a CUDA graph: the score kernels read the tile count from the descriptor block)
                gr = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(gr):
                    ops.sparse_select(q, desc, t, km, 1, qv, hm, sc, inrow)
                gr.replay()
            torch.cuda.synchronize()
            res.append(exact(f'sparse_select {"one-row block " if inrow else ""}virtual tables == kref '
                             f'({"graph" if run else "eager x2"})', t, r['tbl' + k[4:]]))
            res.append(exact(f'sparse_select {"one-row block " if inrow else ""}hmax back at 0', hm, torch.zeros_like(hm)))
        return res

    return make, ref, gpu


@case('sparse: virtual tables == compacted pools (decode coop3, fp8x10 prefill units), full budget == dense')
def _csp3():
    import sparse
    n, nq = 150000, 300

    def make():
        g = gen(43)
        kf, rows = _real_pages(g, n)
        return dict(rows=rows, qd=_q_like(g, 2, kf[n - 2:]), qp=_q_like(g, nq, kf[n - nq:]),
                    gd=torch.randn(2, NH * HD, generator=g).to(BF), gp=torch.randn(nq, NH * HD, generator=g).to(BF))

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        np_ = -(-n // 256)
        flat = {}
        for nm in ('k', 'ks', 'v', 'vs'):
            t = torch.zeros((np_ + 1) * 256, 1, NKV, 64 if nm in 'kv' else 8, dtype=U8)
            t[256:256 + n, 0] = i['rows'][nm].view(U8)  # (page 0 = the zero page; real pages 1 ..)
            flat[nm] = t

        def pool(pages):  # layer-major pool holding `pages` (flat page ids) as pages 1 .. len, + its table row
            P = {nm: dev_t(lmaj(torch.cat([t[:256]] + [t[p * 256:(p + 1) * 256] for p in pages])), dev)
                 for nm, t in flat.items()}
            return P, torch.arange(1, len(pages) + 1, dtype=torch.int32)
        Pf = {nm: dev_t(lmaj(t), dev) for nm, t in flat.items()}
        real = torch.arange(1, np_ + 1, dtype=torch.int32)
        km = torch.zeros(np_ + 1, 1, NKV, 2, HD, dtype=BF, device=dev)
        ops.kv_summary(Pf['k'], Pf['ks'], dev_t(torch.tensor([[p, 256] for p in range(1, np_ + 1)], dtype=torch.int32),
                                                 dev), km)

        def tables(rows):  # page table rows: 0 = real, then virtual rows
            t = torch.zeros(rows, np_ + 8, dtype=torch.int32)
            t[0, :np_] = real
            return dev_t(t, dev)

        def select(q, units, rows, inrow=0):
            desc, nsc = _sp_desc(units)
            t = tables(rows)
            ops.sparse_select(q, dev_t(desc, dev), t, km, 0, torch.zeros(len(units) + 1, NH, HD, device=dev),
                              torch.zeros(len(units) + 1, NH, dtype=torch.int32, device=dev),
                              torch.zeros(nsc, device=dev), inrow)
            return t

        def decode(P, tbl, q, gate, pos, rs):
            B = len(pos)
            J = int(max(pos)) // (kref.SPLIT * me.G_GLOBAL) + 1
            out = torch.zeros(B, NH * HD, dtype=BF, device=dev)
            ops.attention(q, gate, out, dev_t(torch.tensor(pos, dtype=torch.int32), dev),
                          dev_t(torch.tensor(rs, dtype=torch.int32), dev),
                          dev_t(torch.tensor([[j, j + 1, j, j + 1] for j in range(B)], dtype=torch.int32), dev), NKV,
                          SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL, P['k'], P['ks'], P['v'], P['vs'], tbl, 0, None, 0,
                          None, None, None, None, None, torch.zeros(B, NH, J, HD, device=dev),
                          torch.zeros(B, NH, J, 2, device=dev), dev_t(torch.arange(B, dtype=torch.int32), dev), None,
                          coop2_from=1)
            return out

        def prefill(P, tbl, q, gate, pos, rs, units):  # units [(r0, r1)]: <= 4 a call, CTAs inside units
            T = len(pos)
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            P_, R_ = dev_t(torch.tensor(pos, dtype=torch.int32), dev), dev_t(torch.tensor(rs, dtype=torch.int32), dev)
            for k in range(0, len(units), 4):
                grp = units[k:k + 4]
                a, b = grp[0][0], grp[-1][1]
                cta = torch.tensor([[t - a, min(t + 8, u1) - a, u0 - a, u1 - a] for u0, u1 in grp
                                    for t in range(u0, u1, 8)], dtype=torch.int32)
                kvs = torch.tensor([[u0 - a, pos[u1 - 1] + 1] for u0, u1 in grp], dtype=torch.int32)
                o = torch.zeros(b - a, NH * HD, dtype=BF, device=dev)
                ops.attention(q[a:b].contiguous(), gate[a:b].contiguous(), o, P_[a:b].contiguous(),
                              R_[a:b].contiguous(), dev_t(cta, dev), NKV, SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL, P['k'],
                              P['ks'], P['v'], P['vs'], tbl, 0, None, 0, None, None, None, None, None, None, None,
                              None, torch.full(((b - a) * NH * (HD + 2),), float('nan'), device=dev), 0, None, kvs)
                out[a:b] = o
            return out

        res = []
        Qd, Gd, Qp, Gp = (dev_t(i[k], dev) for k in ('qd', 'gd', 'qp', 'gp'))
        # decode: 2 rows (positions n - 1, n - 300), K = 48 / every candidate (forced: identity tables)
        for pages, force in ((48, False), (10 ** 6, True)):
            cf = sparse.Cfg(True, 1, pages, 1, 2048, 64, force)
            pos = [n - 1, n - 300]
            pls = [sparse.plan(p, p, p, p, cf) for p in pos]
            t = select(Qd, [(j, 1, 0, pl, 1 + j, j) for j, pl in enumerate(pls)], 3, 1)
            vpos = [p - pl.D for p, pl in zip(pos, pls)]
            got = decode(Pf, t, Qd, Gd, vpos, [1, 2])
            tag = f'sparse decode K {"all" if force else pages}'
            if force:
                for j, pl in enumerate(pls):
                    res.append(exact(f'{tag}: row {j} identity table == the real table', t[1 + j, :pl.vlen],
                                     t[0, :pl.vlen]))
                res.append(exact(f'{tag} == dense', got, decode(Pf, t, Qd, Gd, pos, [0, 0])))
                continue
            vt = t.cpu()
            for j, pl in enumerate(pls):
                Pc, tc = pool(vt[1 + j, :pl.vlen].tolist())
                want = decode(Pc, dev_t(tc[None], dev), Qd[j:j + 1].contiguous(), Gd[j:j + 1].contiguous(),
                              [vpos[j]], [0])
                res.append(exact(f'{tag} row {j}: virtual table == compacted pool', got[j:j + 1], want))
        # prefill: 300 rows at the end, 64-row units (5 -> calls of 4 + 1), fp8x 10 (prod) and 3
        for x in (10, 3):
            with env(MG_ATTN_FP8=1, MG_ATTN_FP8X=x):
                p0 = n - nq
                us = sparse.eager_units(p0, nq, 64)
                pos = list(range(p0, n))
                dense = prefill(Pf, tables(1), Qp, Gp, pos, [0] * nq, [(0, nq)])
                for pages, force in ((40, False), (10 ** 6, True)):
                    cf = sparse.Cfg(True, 1, pages, 1, 2048, 64, force)
                    pls = [sparse.plan(p0 + a, p0 + b - 1, p0, p0 + b - 1, cf) for a, b in us]
                    t = select(Qp, [(a, b - a, 0, pl, 1 + u, u) for u, ((a, b), pl) in enumerate(zip(us, pls))],
                               1 + len(us))
                    vpos = [pos[r] - pl.D for (a, b), pl in zip(us, pls) for r in range(a, b)]
                    vrs = [1 + u for u, (a, b) in enumerate(us) for _ in range(a, b)]
                    got = prefill(Pf, t, Qp, Gp, vpos, vrs, us)
                    tag = f'sparse prefill fp8x {x} K {"all" if force else pages}'
                    if force:
                        res.append(exact(f'{tag} (units, 2 calls) == dense (one call)', got, dense))
                        continue
                    vt = t.cpu()
                    for u, ((a, b), pl) in enumerate(zip(us, pls)):
                        Pc, tc = pool(vt[1 + u, :pl.vlen].tolist())
                        want = prefill(Pc, dev_t(tc[None], dev), Qp[a:b].contiguous(), Gp[a:b].contiguous(),
                                       vpos[a:b], [0] * (b - a), [(0, b - a)])
                        res.append(exact(f'{tag} unit {u}: virtual table == compacted pool', got[a:b], want))
        return res

    return make, ref, gpu


REAL_DIMS = dict(H=6656, layers=52, nh=32, nkv=2, hd=128, ffn=19968, vocab=202048, window=2048, qk_scale=3.87,
                 eps=1e-5, post_eps=1e-8, out_mult=0.19611613513818404, softcap=20.0, theta=500000.0,
                 glob=tuple(i % 4 == 3 for i in range(52)), VW=1536, VL=50, VH=16, VFFN=8960, vfull=frozenset())


class _DecG:
    """A decode-block row group (the engine's buffered request) for the bare backend."""
    buffered, logits, media, tap, taps, tree = True, 'last', None, False, None, None

    def __init__(self, j, seq, pos0, n=1):
        self.brow, self.seq, self.pos0 = j, seq, pos0
        self.hids = self.ids = [1000 + j + r for r in range(n)]


def bare_cuda(dev, ops, slots, W, pool_tokens, tmax, dims=None):
    """model.Cuda attached to a real-layout pool (13 layers, layer-major, the engine's meta buffer, tables and
    workspaces) without weights: _fill / _sp_fill / _gattn (one global layer's attention, eager or captured) run as
    in the engine. MG_SPARSE must be set before (it sizes the sparse buffers at attach)."""
    from types import SimpleNamespace

    import kvpool
    import model
    import spec
    d = model.Dims(**(dims or REAL_DIMS))
    c = object.__new__(model.Cuda)
    c.m, c.d, c.dev, c.ops, c.gpu = SimpleNamespace(), d, torch.device(dev), ops, torch.device(dev).type == 'cuda'
    c.vmma, c.c2, c.tree, c.prow, c.g12, c.n12 = model.load_verify_mma_from(), model.load_attn_variants(), spec.TREE, \
        8, False, 0
    c.graphs, c.sgraphs, c.failed, c.ws, c.sp, c.sp_dec, c.sp_calls = {}, {}, {}, None, False, False, None
    c.scale, c.dr, c.dtaps, c.mega, c.prof, c.attached = float(kref.f32(d.hd ** -0.5)), None, None, None, None, False
    pool = kvpool.KVPool(pool_tokens, dev, wid='bare', cache_dir=None)
    rings = torch.zeros(slots + 1, 8, dtype=BF, device=dev)
    logits = torch.zeros(max(slots * W, 64), 1, device=dev)
    c.attach(pool, rings, slots, tmax, logits, W, pool_tokens // 2)
    return c, pool


def sparse_engine_checks(dev, ops, ctx, rows, pool_tokens, Bs=(1, 4), budgets=('1024', '256')):
    """The sparse paths at the engine's real shapes and buffers (window sparse r2: every engine run faulted on a
    misaligned CTA table that the standalone matrix cases, with their own tensors, could not hit): a `rows`-row
    prefill chunk at context ctx and decode blocks B x 1 (eager and from a captured graph) through Cuda._gattn, fp8x
    10. Checks: the int4-read meta regions are 16-byte aligned; full budget (MG_SPARSE_FORCE) == dense bit for bit;
    each budget (plain r1 selection, and the r2 variant A) runs, is finite, graph == eager, and repeats bit for bit."""
    import kvpool
    import model
    res = []
    base = dict(MG_SPARSE='1', MG_SPARSE_FROM='16384', MG_SPARSE_FORCE='0', MG_SPARSE_SUB='0', MG_SPARSE_SCORE='0',
                MG_SPARSE_HEADS='0',
                MG_SPARSE_RECENT='2048', MG_SPARSE_SINK='1', MG_SPARSE_FRAC='0', MG_SPARSE_QB='128',
                MG_ATTN_FP8='1', MG_ATTN_FP8X='10')
    va = dict(MG_SPARSE_RECENT='8192', MG_SPARSE_SINK='4', MG_SPARSE_SCORE='1', MG_SPARSE_SUB='32')
    with env(**base):
        c, pool = bare_cuda(dev, ops, max(Bs), 1, pool_tokens, rows + 64)
    for nm in ('cta_pre', 'cta_dec', 'csp', 'sdd', 'sde', 'sum'):
        res.append((f'engine meta {nm} 16-byte aligned', c.dm[nm].data_ptr() % 16 == 0, str(c.dm[nm].data_ptr() % 16)))
    for nm, t in pool.t.items():
        kvpool._u8(t).random_(0, 256)
        if nm in ('ks', 'vs'):
            kvpool._u8(t).clamp_(0x28, 0x3f)  # (modest e4m3 scales: the f16 QK^T sums of fp8x 10 stay finite)
    seqs = [model.Seq(pool, c.rings[j]) for j in range(max(Bs))]
    for j, s in enumerate(seqs):
        assert pool.reserve(s.tbl, ctx + rows + 8 * j + 2)
        c.tbl32[j].copy_(s.tbl.t)
    c.summarize([(p, 256) for p in range(1, pool.n)])
    g = torch.Generator(device=dev).manual_seed(7)
    gi = 5
    configs = [('dense', dict(MG_SPARSE='0')), ('full budget', dict(MG_SPARSE_FORCE='1', MG_SPARSE_PAGES='100000'))]
    configs += [(f'K {k}', dict(MG_SPARSE_PAGES=k)) for k in budgets] + [(f'K {budgets[-1]} variant A',
                                                                         dict(va, MG_SPARSE_PAGES=budgets[-1]))]
    configs += [(f'K {budgets[-1]} variant A per kv head', dict(va, MG_SPARSE_PAGES=budgets[-1], MG_SPARSE_HEADS='1')),
                ('full budget per kv head', dict(MG_SPARSE_FORCE='1', MG_SPARSE_PAGES='100000', MG_SPARSE_HEADS='1'))]

    def run(groups_e, dg, B, kv, graph=False):
        with env(**dict(base, **kv)):
            off, nctap, spans, split = c._fill(groups_e, dg, B, 1 if B else 0)
            T = off + B
            q, gate, att = c.ws['q'][:T], c.ws['gate'][:T], c.ws['att'][:T]
            q.copy_((torch.randn(q.shape, generator=g, device=dev) * 0.3).to(BF))
            gate.copy_(torch.randn(gate.shape, generator=g, device=dev).to(BF))
            g.manual_seed(7)  # (the same inputs for every config)
            sp = c.sp and c.sp_dec
            att.zero_()
            fn = lambda: c._gattn(gi, T, off, B, 1 if B else 0, nctap, split, sp, None)  # noqa: E731
            if graph:
                gr = c._capture(fn)
                gr.replay()
            else:
                fn()
            if c.gpu:
                torch.cuda.synchronize()
            return att.clone(), (c.sp_calls is not None, sp)

    # prefill chunk at ctx (sequence 0)
    outs = {}
    for nm, kv in configs:
        o1, used = run([model.Rows(seqs[0], ctx, list(range(1000, 1000 + rows)))], [], 0, kv)
        outs[nm] = o1
        if nm not in ('dense',):
            res.append(exact(f'engine prefill {rows} rows at {ctx}, {nm}: repeat == first', run(
                [model.Rows(seqs[0], ctx, list(range(1000, 1000 + rows)))], [], 0, kv)[0], o1))
            res.append((f'engine prefill {nm}: sparse calls ran, finite', used[0] and bool(torch.isfinite(o1.float()).all()),
                        str(used)))
    res.append(exact(f'engine prefill {rows} rows at {ctx}: full budget == dense', outs['full budget'], outs['dense']))
    res.append(exact(f'engine prefill {rows} rows at {ctx}: full budget per kv head == dense', outs['full budget per kv head'],
                     outs['dense']))
    for B in Bs:  # decode blocks B x 1
        dg = [_DecG(j, seqs[j], ctx + rows + 8 * j) for j in range(B)]
        outs = {}
        for nm, kv in configs:
            e1, used = run([], dg, B, kv)
            outs[nm] = e1
            if nm != 'dense':
                res.append(exact(f'engine decode B={B} at {ctx + rows}, {nm}: graph == eager', run([], dg, B, kv, True)[0],
                                 e1))
                res.append((f'engine decode B={B} {nm}: sparse ran, finite', used[1] and bool(torch.isfinite(e1.float()).all()),
                            str(used)))
        res.append(exact(f'engine decode B={B}: full budget == dense', outs['full budget'], outs['dense']))
        res.append(exact(f'engine decode B={B}: full budget per kv head == dense', outs['full budget per kv head'],
                         outs['dense']))
    return res


@case('sparse engine shapes: 2,040-row chunk at 300k, decode B = 1 / 4 (graphs), real meta / pool / tables')
def _csp4():
    def make():
        return {}

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        return sparse_engine_checks(dev, ops, 300000, 2040, 1 << 21)

    return make, ref, gpu


def _attn_slide8_case(seqs, cuts, seed):
    """cold prefill r11 (MG_ATTN_SLIDE8=1): sliding prefill rows on the fp8 ping-pong kernel (variant 10 + SL) vs
    kref.attn_prefill_fp8(fast, window, G = 1) (tolerance as fp8x 7's); several sequences in one call == each alone
    and chunked == whole bit for bit; the flag off and the fallback (MG_KV8_MB=0) == the bf16 PF kernel; the error vs
    the bf16 contract no worse than kref's. seqs: (pos0, n) with model-shaped rows (rms-normed k in rotated
    coordinates, q = rms(q) x 3.87 near keys, v with outlier rows); cuts: row cuts of sequence 0, each piece one chunk
    (its window from the ring, its rows from the scratch, as the engine runs it)."""
    R, SW, li, W = 2112, 3, 1, 2048

    def make():
        g = gen(seed)
        out = []
        for p0, n in seqs:
            lo = max(0, p0 - (W - 1))
            kf = torch.randn(p0 + n - lo, NKV, HD, generator=g) * torch.linspace(0.2, 2.0, HD)
            kf = (kf / (kf.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt())[..., torch.randperm(HD, generator=g)]
            vf = torch.randn(p0 + n - lo, NKV, HD, generator=g) * 0.8
            vf[::97] *= 20.0
            out.append(dict(kv=torch.stack([kf, vf], 1).to(BF), lo=lo, p0=p0, q=_q_like(g, n, kf[-n:]),
                            gate=torch.randn(n, NH * HD, generator=g).to(BF)))
        return out

    def ref(i):
        r = {}
        for j, s in enumerate(i):
            n = len(s['q'])
            qp, kp = torch.arange(s['p0'], s['p0'] + n), torch.arange(s['lo'], s['p0'] + n)
            k, v = s['kv'][:, 0], s['kv'][:, 1]
            r[f'f8{j}'] = kref.attn_prefill_fp8(s['q'], qp, k, v, kp, gate=s['gate'], G=1, fast=True, window=W)
            r[f'bf{j}'] = kref.attention(s['q'], qp, k, v, kp, window=W, gate=s['gate'])
        return r

    def gpu(i, r, dev, ops):
        def call(parts):
            """parts: (seq j, rows [a, b)) as the sequences of one prefill call (8-row CTAs, row_ws, kvs)"""
            ring = torch.zeros(len(parts), R, SW, 2, NKV, HD, dtype=BF)
            q, gate, pos, rs, scr, cta, kvs, o = [], [], [], [], [], [], [], 0
            for e, (j, a, b) in enumerate(parts):
                s = i[j]
                pa, pb = s['p0'] + a, s['p0'] + b
                old = torch.arange(max(0, pa - (W - 1)), pa)
                ring[e, old % R, li] = s['kv'][old - s['lo']]
                scr.append(s['kv'][pa - s['lo']:pb - s['lo']])
                q.append(s['q'][a:b])
                gate.append(s['gate'][a:b])
                pos.append(torch.arange(pa, pb, dtype=torch.int32))
                rs.append(torch.full((b - a,), e, dtype=torch.int32))
                cta += [[t, min(t + 8, o + b - a), o, o + b - a] for t in range(o, o + b - a, 8)]
                kvs.append([o, pb])
                o += b - a
            sc = torch.cat(scr)
            out = torch.zeros(o, NH * HD, dtype=BF, device=dev)
            ops.attention(dev_t(torch.cat(q), dev), dev_t(torch.cat(gate), dev), out, dev_t(torch.cat(pos), dev),
                          dev_t(torch.cat(rs), dev), dev_t(torch.tensor(cta, dtype=torch.int32), dev), NKV, SCALE, W,
                          me.G_SLIDING, me.ATTN_SLIDING, None, None, None, None, None, 0, dev_t(ring, dev), li,
                          dev_t(sc[:, 0], dev), dev_t(sc[:, 1], dev), None, None, None, None, None, None,
                          torch.full((o * NH * (HD + 2),), float('nan'), device=dev), 0, None,
                          torch.tensor(kvs, dtype=torch.int32))
            return out

        ns = [len(s['q']) for s in i]
        allp = [(j, 0, n) for j, n in enumerate(ns)]
        want = torch.cat([r[f'f8{j}'] for j in range(len(i))]).view(sum(ns), -1)
        b16 = torch.cat([r[f'bf{j}'] for j in range(len(i))]).view(sum(ns), -1).float()
        vmax = float(max(kref.e4m3s(s['kv'][:, 1].float()).float().abs().max() for s in i))
        res = []
        bf_default = call(allp)
        with env(MG_ATTN_SLIDE8=0):
            res.append(exact('MG_ATTN_SLIDE8=0 == default (bf16 PF)', call(allp), bf_default))
        with env(MG_ATTN_SLIDE8=1, MG_KV8_MB=0):  # (the piece can't fit: run_slide8 declines)
            res.append(exact('slide8 fallback (MG_KV8_MB=0) == bf16 PF', call(allp), bf_default))
        with env(MG_ATTN_SLIDE8=1):
            whole = call(allp)
            res += [close_p8('slide8 vs kref.attn_prefill_fp8 fast window', whole, want, vmax, 2.0**-4, 2.0**-6,
                             rms=2.0**-6, frac=0.05),
                    _res('slide8 output finite', bool(torch.isfinite(whole.float()).all()), 'finite?', whole, want)]
            o = 0
            for j, n in enumerate(ns):
                res.append(exact(f'slide8 sequence {j} alone == in the {len(ns)}-sequence call', call([(j, 0, n)]),
                                 whole[o:o + n]))
                o += n
            b = [0] + list(cuts) + [ns[0]]
            res.append(exact('slide8 chunked == whole (sequence 0)',
                             torch.cat([call([(0, x, y)]) for x, y in zip(b, b[1:])]), whole[:ns[0]]))
        w = whole.cpu().float()
        rel = float((w - b16).pow(2).mean().sqrt() / b16.pow(2).mean().sqrt())
        krel = float((want.float() - b16).pow(2).mean().sqrt() / b16.pow(2).mean().sqrt())
        res.append(_res('slide8 vs bf16 contract within 1.1x of kref fast window', rel <= 1.1 * krel + 1e-4,
                        f'rel rms {rel:.4f} (kref {krel:.4f})', whole, want))
        return res

    return make, ref, gpu


@case('attn sliding prefill fp8 (MG_ATTN_SLIDE8): ctx 0 / window-full / ring wrap, chunks')
def _c31():
    return _attn_slide8_case([(3000, 1100), (0, 700), (2112 * 3 + 7, 130)], (5, 333, 512, 900), 31)


@case('attn ViT bidirectional (window + full sets)', small=True)
def _c21():
    def make():
        g = gen(21)
        n = 1500
        p = torch.randperm(700, generator=g)
        # window A fix: the sets partition the rows (as the ViT's do); overlapping sets wrote the shared rows from two
        # CTAs in any order while kref kept the last set's
        return dict(
            q=torch.randn(n, 16, 96, generator=g).to(BF),
            k=torch.randn(n, 16, 96, generator=g).to(BF),
            v=torch.randn(n, 16, 96, generator=g).to(BF),
            sets=[p[3:], torch.arange(700, n), p[:3]],
        )

    def ref(i):
        out = torch.zeros(len(i['q']), 16, 96, dtype=BF)
        for sel in i['sets']:
            out[sel] = kref.attention(i['q'][sel], None, i['k'][sel], i['v'][sel], torch.arange(len(sel)), causal=False)
        return {'out': out}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        idx = torch.cat(i['sets']).int()
        ctas, o = [], 0
        for sel in i['sets']:
            for t in range(0, len(sel), 64):
                ctas.append([o + t, o + min(t + 64, len(sel)), o, o + len(sel)])
            o += len(sel)
        Q = dev_t(i['q'], dev)
        out = torch.zeros(len(i['q']), 16 * 96, dtype=BF, device=dev)
        ops.attention(
            Q,
            None,
            out,
            None,
            None,
            dev_t(torch.tensor(ctas, dtype=torch.int32), dev),
            16,
            float(torch.tensor(96**-0.5, dtype=torch.float32)),
            0,
            me.G_VIT,
            me.ATTN_VIT,
            None,
            None,
            None,
            None,
            None,
            0,
            None,
            0,
            None,
            None,
            dev_t(i['k'], dev),
            dev_t(i['v'], dev),
            dev_t(idx, dev),
            None,
            None,
            None,
            None,
            coop2_from=0,
        )
        sel = torch.cat(i['sets']).unique()
        # floor 2^-8 (window A fix): ~700 near-uniform keys cancel to outputs far below |v|, so bf16(p)'s rounding
        # dominates; kref itself is 1.63x of a 2^-9 floor from the same softmax with fp32 p, and the kernel (bf16 p
        # against the running 64-key max, §6) was 1.36x from kref, matched by a CPU model of the kernel
        return [
            close('ViT attention vs kref', out.cpu().view(-1, 16, 96)[sel], r['out'][sel], rel=2.0**-6, floor=2.0**-8)
        ]

    return make, ref, gpu


# ============================================================================================================ #9
@case('sampler', small=True)
def _c22():
    V = 202048
    rows = [  # temp, top_p, top_k, min_p, rep, freq, pres, seed, step, extras
        dict(temp=0.0),
        dict(temp=1.0, top_p=0.95, top_k=64),
        dict(temp=0.7, top_p=0.9, top_k=0),
        dict(temp=1.0, top_p=1.0, top_k=0, min_p=0.05),
        dict(temp=1.0, top_k=1),
        dict(temp=1.3, top_k=500, top_p=0.5),
        dict(temp=1.0, rep=1.3, freq=0.4, pres=0.6, pen=True),
        dict(temp=1.0, bias=True, ban=True, bits=True, lp=5),
        dict(temp=0.0, lp=20, ties=True),
        dict(temp=1.0, top_p=0.0, top_k=0),
    ]

    def make():
        g = gen(22)
        x = torch.randn(len(rows), V, generator=g) * 3
        x[8, 100:110] = 50.0  # ties at the top
        extra = dict(
            bias=torch.randn(V, generator=g),
            counts=torch.randint(0, 3, (V,), generator=g).int(),
            seen=torch.rand(V, generator=g) < 0.01,
            bits=torch.randint(-(2**31), 2**31 - 1, ((V + 31) // 32,), generator=g, dtype=torch.int64).int(),
            ban=[200001, 200008, 5],
        )
        return dict(x=x, extra=extra)

    def ref(i):
        out = {}
        e = i['extra']
        for j, p in enumerate(rows):
            x = kref.process_logits(
                i['x'][j],
                bias=e['bias'] if p.get('bias') else None,
                counts=e['counts'] if p.get('pen') else None,
                seen=e['seen'] if p.get('pen') else None,
                rep=p.get('rep', 1.0),
                freq=p.get('freq', 0.0),
                pres=p.get('pres', 0.0),
                ban=e['ban'] if p.get('ban') else (),
                bits=e['bits'] if p.get('bits') else None,
            )
            thr = kref.sample_threshold(x, p['temp'], p.get('top_p', 1.0), p.get('top_k', 0), p.get('min_p', 0.0))
            out[f'x{j}'] = x
            out[f'thr{j}'] = thr
            out[f'tok{j}'] = torch.tensor(kref.sample_pick(x, p['temp'], thr, 1000 + j, 7 * j))
            if p.get('lp'):
                lt, top = kref.logprobs(x, int(out[f'tok{j}']), p['lp'])
                out[f'lpt{j}'] = torch.tensor(lt)
                out[f'lpi{j}'] = torch.tensor([a for a, _ in top])
                out[f'lpv{j}'] = torch.tensor([b for _, b in top])
        return out

    def gpu(i, r, dev, ops):
        n = len(rows)
        e = i['extra']
        L = dev_t(i['x'], dev)

        def col(key, default, dt=torch.float32):
            return dev_t(torch.tensor([p.get(key, default) for p in rows], dtype=dt), dev)

        keep = {
            n_: dev_t(t, dev)
            for n_, t in (('bias', e['bias']), ('counts', e['counts']), ('seen', e['seen'].to(U8)), ('bits', e['bits']))
        }

        def ptrs(key, flag):
            return dev_t(
                torch.tensor([keep[key].data_ptr() if p.get(flag) else 0 for p in rows], dtype=torch.int64), dev
            )

        ban = torch.full((n, 3), -1, dtype=torch.int32)
        for j, p in enumerate(rows):
            if p.get('ban'):
                ban[j] = torch.tensor(e['ban'], dtype=torch.int32)
        lpk = col('lp', -1, torch.int32)
        tok = torch.empty(n, dtype=torch.int32, device=dev)
        thr = torch.empty(n, device=dev)
        lpt, lpi, lpv = (
            torch.empty(n, device=dev),
            torch.empty(n, 20, dtype=torch.int32, device=dev),
            torch.empty(n, 20, device=dev),
        )
        ops.sample(
            L,
            col('temp', 0.0),
            col('top_p', 1.0),
            col('top_k', 0, torch.int32),
            col('min_p', 0.0),
            col('rep', 1.0),
            col('freq', 0.0),
            col('pres', 0.0),
            dev_t(torch.tensor([1000 + j for j in range(n)]), dev),
            dev_t(torch.tensor([7 * j for j in range(n)]), dev),
            ptrs('bias', 'bias'),
            ptrs('counts', 'pen'),
            ptrs('seen', 'pen'),
            ptrs('bits', 'bits'),
            dev_t(ban, dev),
            dev_t(torch.tensor([p.get('lp', -1) for p in rows], dtype=torch.int32), dev),
            tok,
            thr,
            lpt,
            lpi,
            lpv,
        )
        torch.cuda.synchronize()
        del lpk
        res = []
        for j, p in enumerate(rows):
            res.append(exact(f'row {j} processed logits', L[j], r[f'x{j}']))
            res.append(exact(f'row {j} token', tok[j].long(), r[f'tok{j}']))
            if p['temp'] > 0:
                res.append(close(f'row {j} threshold', thr[j : j + 1], r[f'thr{j}'].view(1), rel=1e-6, floor=0))
            if p.get('lp'):
                k = p['lp']
                res.append(close(f'row {j} logprob(tok)', lpt[j : j + 1], r[f'lpt{j}'].view(1), rel=1e-5, floor=1e-6))
                res.append(exact(f'row {j} top-{k} ids', lpi[j, :k].long(), r[f'lpi{j}']))
                res.append(close(f'row {j} top-{k} logprobs', lpv[j, :k], r[f'lpv{j}'], rel=1e-5, floor=1e-6))
        return res

    return make, ref, gpu


@case('sampler v2 (spec r6, multi-CTA) == sampler_kernel: tokens, thresholds, processed rows', small=True)
def _c22b():
    rows = [dict(temp=0.0), dict(temp=1.0, top_p=0.95, top_k=64), dict(temp=0.7, top_p=0.9), dict(temp=1.0, min_p=0.05),
            dict(temp=1.0, top_k=1), dict(temp=1.3, top_k=500, top_p=0.5), dict(temp=1.0, rep=1.3, freq=0.4, pres=0.6,
                                                                                 pen=True),
            dict(temp=1.0, bias=True, ban=True, bits=True), dict(temp=0.0, ties=True), dict(temp=1.0, top_p=0.0),
            dict(temp=1.0, top_p=0.999999), dict(temp=0.0, ban=True, bits=True), dict(temp=2.0, top_p=0.3, ties=True)]

    def make():
        g = gen(222)
        x = torch.randn(len(rows), 202048, generator=g) * 3
        x[8, 100:110] = 50.0
        x[12] = x[12].round()  # (many equal values: radix ties at the k-th, tie masses)
        return dict(x=x, bias=torch.randn(202048, generator=g), counts=torch.randint(0, 3, (202048,), generator=g).int(),
                    seen=torch.rand(202048, generator=g) < 0.01,
                    bits=torch.randint(-(2**31), 2**31 - 1, ((202048 + 31) // 32,), generator=g,
                                       dtype=torch.int64).int())

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        res = []
        n = len(rows)
        keep = {k: dev_t(i[k] if k != 'seen' else i[k].to(U8), dev) for k in ('bias', 'counts', 'seen', 'bits')}
        for t in keep.values() if hasattr(ops, 'register') else ():  # (emulated ops: pointer arrays resolve here)
            ops.register(t)
        for V in (202048, 5000, 300):
            def col(key, default, dt=torch.float32):
                return dev_t(torch.tensor([p.get(key, default) for p in rows], dtype=dt), dev)

            def ptrs(key, flag):
                return dev_t(torch.tensor([keep[key].data_ptr() if p.get(flag) else 0 for p in rows],
                                          dtype=torch.int64), dev)
            ban = torch.full((n, 3), -1, dtype=torch.int32)
            for j, p in enumerate(rows):
                if p.get('ban'):
                    ban[j] = torch.tensor([min(200001, V - 1), min(200008, V - 2), 5], dtype=torch.int32)
            args = [col('temp', 0.0), col('top_p', 1.0), col('top_k', 0, torch.int32), col('min_p', 0.0),
                    col('rep', 1.0), col('freq', 0.0), col('pres', 0.0),
                    dev_t(torch.tensor([1000 + j for j in range(n)]), dev), dev_t(torch.tensor([7 * j for j in range(n)]),
                                                                              dev),
                    ptrs('bias', 'bias'), ptrs('counts', 'pen'), ptrs('seen', 'pen'), ptrs('bits', 'bits'),
                    dev_t(ban, dev), dev_t(torch.tensor([5 if j in (1, 7) else 20 if j == 8 else -1 for j in range(n)],
                                                         dtype=torch.int32), dev)]
            out = {}
            ws = torch.empty(n * 16384, dtype=U8, device=dev)
            for tag, extra in (('v1', ()), ('v2', (ws, 7)), ('v2 exact mode', (ws, 7))):
                L = dev_t(i['x'][:, :V], dev).clone()  # (processed in place)
                tok, thr = torch.empty(n, dtype=torch.int32, device=dev), torch.empty(n, device=dev)
                lpt, lpi, lpv = (torch.zeros(n, device=dev), torch.zeros(n, 20, dtype=torch.int32, device=dev),
                                 torch.zeros(n, 20, device=dev))
                ops.sample(L, *args, tok, thr, lpt, lpi, lpv, *extra)
                out[tag] = (L, tok, thr, lpt, lpi, lpv)
            for tag in ('v2',):
                for nm, a, b in zip(('processed rows', 'tokens', 'thresholds', 'logprob(token)', 'top-k ids',
                                     'top-k logprobs'), out[tag], out['v1']):
                    res.append(exact(f'V={V}: sampler {tag} {nm} == v1', a, b))
            if V == 202048:  # (greedy-only call: mode 0 runs pass 0 + the merge)
                L0, L1 = dev_t(i['x'][:4, :V], dev).clone(), dev_t(i['x'][:4, :V], dev).clone()
                z = [torch.zeros(4, device=dev) for _ in range(3)] + [torch.ones(4, device=dev)] * 0
                ga = [z[0], torch.ones(4, device=dev), torch.zeros(4, dtype=torch.int32, device=dev), z[1],
                      torch.ones(4, device=dev), z[2], torch.zeros(4, device=dev), torch.zeros(4, dtype=torch.int64,
                                                                                               device=dev),
                      torch.zeros(4, dtype=torch.int64, device=dev), None, None, None, None, None, None]
                t0, t1 = torch.empty(4, dtype=torch.int32, device=dev), torch.empty(4, dtype=torch.int32, device=dev)
                ops.sample(L0, *ga, t0, None, None, None, None)
                ops.sample(L1, *ga, t1, None, None, None, None, ws, 0)
                res.append(exact('greedy-only call (mode 0): tokens == v1', t1, t0))
        return res

    return make, ref, gpu


# =========================================================================================================== #10
@case('ViT dequant + linear + norms + rope + pool + shuffle', small=True)
def _c23():
    n, Wd, hw, h, w = 300, 1536, 100, 10, 10

    def make():
        g = gen(23)
        return dict(
            w8=torch.randint(0, 0x7E, (512, Wd), generator=g, dtype=U8).view(F8),
            e8=torch.randint(120, 132, (512, Wd // 32), generator=g, dtype=U8),
            w4=rand_nvfp4(g, 256, Wd),
            x=torch.randn(n, Wd, generator=g),
            lw=1 + 0.1 * torch.randn(Wd, generator=g),
            lb=0.1 * torch.randn(Wd, generator=g),
            bias=torch.randn(512, generator=g),
            px=torch.rand(n, 1176, generator=g),
            pw=torch.randn(Wd, 1176, generator=g).to(BF).float() * 0.02,
            table=torch.randn(1024, Wd, generator=g),
            idx=torch.randint(0, 1024, (hw, 4), generator=g),
            wt=torch.rand(hw, 4, generator=g),
            qkv=torch.randn(n, 3, 16, 96, generator=g),
            cos=torch.rand(hw, 96, generator=g),
            sin=torch.rand(hw, 96, generator=g),
            frames=torch.randn(2 * h * w, 64, generator=g),
        )

    def ref(i):
        w8 = kref.mxfp8_dequant(i['w8'], i['e8']).to(BF)
        w4 = kref.nvfp4_dequant(*i['w4']).to(BF)
        xb = i['x'].to(BF)
        r = dict(
            w8=w8,
            w4=w4,
            lin=kref.vit_linear(xb, w8, i['bias']),
            lin4=kref.vit_linear(xb, w4, torch.zeros(256), 0.37),
            gelu=kref.gelu(kref.vit_linear(xb, w8, i['bias'])).to(BF),
            ln=kref.layer_norm(i['x'], i['lw'], i['lb']),
            patch=kref.patch_embed(i['px'], i['pw'], i['table'], i['idx'].repeat(3, 1)[:n], i['wt'].repeat(3, 1)[:n]),
            pool=kref.video_pool(i['frames'], 2, h, w),
            shuf=kref.pixel_shuffle(i['frames'][: h * w], h, w).to(BF),
        )
        qkv = i['qkv']
        rows = torch.arange(n) % hw
        r['q'] = kref.rope(qkv[:, 0], i['cos'][rows], i['sin'][rows]).to(BF)
        r['k'] = kref.rope(qkv[:, 1], i['cos'][rows], i['sin'][rows]).to(BF)
        r['v'] = qkv[:, 2].to(BF)
        return r

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        w8 = torch.empty(512, Wd, dtype=BF, device=dev)
        ops.dequant_mxfp8(dev_t(i['w8'].view(U8), dev), dev_t(i['e8'], dev), w8)
        res.append(exact('dequant mxfp8', w8, r['w8']))
        w4 = torch.empty(256, Wd, dtype=BF, device=dev)
        ops.dequant_nvfp4(dev_t(i['w4'][0], dev), dev_t(i['w4'][1].view(U8), dev), w4)
        res.append(exact('dequant nvfp4', w4, r['w4']))
        xb = dev_t(i['x'].to(BF), dev)
        out = torch.empty(n, 512, device=dev)
        ops.vit_gemm(xb, w8, dev_t(i['bias'], dev), 1.0, me.VE_F32, out, None)
        res.append(close('vit_gemm + bias', out, r['lin']))
        o4 = torch.empty(n, 256, device=dev)
        ops.vit_gemm(xb, w4, None, 0.37, me.VE_F32, o4, None)
        res.append(close('vit_gemm x ws2', o4, r['lin4']))
        res_in = torch.randn(n, 512).to(dev)
        acc = res_in.clone()
        ops.vit_gemm(xb, w8, dev_t(i['bias'], dev), 1.0, me.VE_RESID, acc, None)
        res.append(close('vit_gemm residual', acc - res_in, r['lin'], rel=2.0**-7))
        gb = torch.empty(n, 512, dtype=BF, device=dev)
        ops.vit_gemm(xb, w8, dev_t(i['bias'], dev), 1.0, me.VE_GELU_BF16, None, gb)
        res.append(close('vit_gemm gelu bf16', gb, r['gelu'], rel=2.0**-7))
        # spec perf: the few-row kernel (64-row chunks), and its rows independent of M / the chunk they land in
        od = torch.empty(n, 512, device=dev)
        ops.vit_gemm(xb, w8, dev_t(i['bias'], dev), 1.0, me.VE_F32_DEC, od, None)
        res.append(close('vit_gemm DEC + bias (M 300)', od, r['lin']))
        od4 = torch.empty(n, 256, device=dev)
        ops.vit_gemm(xb, w4, None, 0.37, me.VE_F32_DEC, od4, None)
        res.append(close('vit_gemm DEC x ws2', od4, r['lin4']))
        for a0, m in ((0, 1), (0, 16), (64, 17), (100, 64)):
            part = torch.empty(m, 512, device=dev)
            ops.vit_gemm(xb[a0:a0 + m].contiguous(), w8, dev_t(i['bias'], dev), 1.0, me.VE_F32_DEC, part, None)
            res.append(exact(f'vit_gemm DEC rows {a0}..{a0 + m} alone == in M 300', part, od[a0:a0 + m]))
        ln = torch.empty(n, Wd, device=dev)
        ops.layer_norm(dev_t(i['x'], dev), dev_t(i['lw'], dev), dev_t(i['lb'], dev), 1e-5, ln, None)
        res.append(exact('layer_norm', ln, r['ln']))
        pe = torch.empty(n, Wd, device=dev)
        ops.patch_embed(
            dev_t(i['px'], dev),
            dev_t(i['pw'], dev),
            dev_t(i['table'], dev),
            dev_t(i['idx'].int(), dev),
            dev_t(i['wt'], dev),
            hw,
            pe,
        )
        res.append(close('patch_embed', pe, r['patch'], rel=1e-5, floor=1e-6))
        q, k, v = (torch.empty(n, 16, 96, dtype=BF, device=dev) for _ in range(3))
        ops.vit_qkv_post(dev_t(i['qkv'], dev), dev_t(i['cos'], dev), dev_t(i['sin'], dev), hw, q, k, v)
        res += [exact('vit rope q', q, r['q']), exact('vit rope k', k, r['k']), exact('vit v', v, r['v'])]
        pool = torch.empty(2 * (h // 2) * (w // 2), 64, device=dev)
        ops.video_pool(dev_t(i['frames'], dev), 2, h, w, pool)
        res.append(exact('video_pool', pool, r['pool']))
        sh = torch.empty((h // 2) * (w // 2), 256, dtype=BF, device=dev)
        ops.pixel_shuffle(dev_t(i['frames'][: h * w], dev), 1, h, w, sh)
        res.append(exact('pixel_shuffle', sh, r['shuf']))
        return res

    return make, ref, gpu


# =========================================================================================================== #11
@case('drafter conv / q-k norm + RoPE / embed / top-16 / codebook scores', small=True)
def _c25():
    n, H, V, R = 32, 6656, 3000, 256

    def make():
        g = gen(25)
        proj = torch.randn(n, 2, 2, H // 16, generator=g)  # [n, side, tap, group] (kernel_projection output)
        return dict(
            y=torch.randn(n, H, generator=g),
            proj=proj,
            base=torch.randn(2, 2, H, generator=g),
            qx=torch.randn(16, 32, 128, generator=g) * 3,
            qw=1 + 0.1 * torch.randn(128, generator=g),
            pos=torch.arange(9000, 9016),
            codes=rand_nvfp4(g, V, H, 0x40),
            ids=torch.randint(0, V, (16,), generator=g),
            logits=torch.randn(15, 202048, generator=g).round(decimals=1),
            u=torch.randn(15, 16, generator=g),
            gg=torch.randn(15, R, generator=g),
            pcb=torch.randn(V, R, generator=g).to(BF),
            scb=torch.randn(V, R, generator=g).to(BF),
            pid=torch.randint(0, V, (15, 16), generator=g),
            cid=torch.randint(0, V, (15, 16), generator=g),
            cw=(torch.randn(4 * (H // 16), H, generator=g) * 0.02).to(BF),  # conv kernel_projection (spec perf)
        )

    def ref(i):
        r = {
            'conv0': kref.drafter_conv(i['y'], i['proj'][:, 0], i['base'][0]),
            'conv1': kref.drafter_conv(i['y'], i['proj'][:, 1], i['base'][1]),
            'qk': kref.drafter_qk(i['qx'], i['qw'], i['pos']),
            'emb': kref.drafter_embed(i['codes'][0][i['ids']], i['codes'][1][i['ids']], 0.37),
        }
        r['top_v'], r['top_i'] = kref.selector_top(i['logits'])
        r['S'] = kref.codebook_scores(i['u'], i['gg'], i['pcb'][i['pid']], i['scb'][i['cid']])
        r['coef'] = kref.mm(i['y'].to(BF).float(), i['cw'].float().T)
        return r

    def gpu(i, r, dev, ops):
        res = []
        Y, PR, B = dev_t(i['y'], dev), dev_t(i['proj'], dev), dev_t(i['base'], dev)
        for side in (0, 1):
            out = torch.empty(n, H, device=dev)
            ops.drafter_conv(Y, PR[:, side], B[side], out)  # strided views, as the kernel_projection output gives them
            res.append(exact(f'drafter_conv side {side}', out, r[f'conv{side}']))
        inv = dev_t(1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128), dev)
        of = torch.empty(16, 32, 128, device=dev)
        ob = torch.empty(16, 32, 128, dtype=BF, device=dev)
        ops.head_norm_rope(
            dev_t(i['qx'], dev), dev_t(i['qw'], dev), 1e-5, inv, dev_t(i['pos'].int(), dev), ob, of, None, 0, 0, None
        )
        res.append(close('drafter_qk fp32 (sin / cos 1 ulp)', of, r['qk'], rel=1e-6, floor=1e-7))
        res.append(close('drafter_qk bf16', ob, r['qk'].to(BF), rel=2.0**-7, floor=0))
        x = torch.empty(16, H, device=dev)
        ops.drafter_embed(
            dev_t(i['ids'].int(), dev), dev_t(i['codes'][0], dev), dev_t(i['codes'][1].view(U8), dev), 0.37, x
        )
        res.append(exact('drafter_embed (no norm)', x, r['emb']))
        tv, ti = torch.empty(15, 16, device=dev), torch.empty(15, 16, dtype=torch.int64, device=dev)
        ops.topk_rows(dev_t(i['logits'], dev), 16, tv, ti)
        res += [
            exact('selector top-16 values', tv, r['top_v']),
            exact('selector top-16 ids (ties: lowest id)', ti, r['top_i']),
        ]
        S = torch.empty(15, 16, 16, device=dev)
        ops.codebook_scores(
            dev_t(i['u'], dev),
            dev_t(i['gg'], dev),
            dev_t(i['pcb'], dev),
            dev_t(i['scb'], dev),
            dev_t(i['pid'], dev),
            dev_t(i['cid'], dev),
            S,
        )
        res.append(close('codebook_scores', S, r['S'], rel=1e-5, floor=1e-6))
        import musegine_ext as me

        yb, cw = dev_t(i['y'].to(BF), dev), dev_t(i['cw'], dev)
        coef = torch.empty(n, cw.shape[0], device=dev)
        ops.vit_gemm(yb, cw, None, 1.0, me.VE_F32_DEC, coef, None)
        res.append(close('conv kernel_projection 1664x6656 (vit_gemm DEC, M 32)', coef, r['coef']))
        c16 = torch.empty(16, cw.shape[0], device=dev)
        ops.vit_gemm(yb[:16].contiguous(), cw, None, 1.0, me.VE_F32_DEC, c16, None)
        res.append(exact('conv kernel_projection M 16 == rows of M 32', c16, coef[:16]))
        return res

    return make, ref, gpu


@case('drafter attention (block of 16, 32 q / 8 kv heads, window 2048)', small=True)
def _c26():
    R, DL, DKV, li, W = 2112, 5, 8, 3, 2048
    anchors = [5000, 100, 2111 * 2]

    def make():
        g = gen(26)
        out = []
        for p in anchors:
            lo = max(0, p - (W - 1))
            out.append(
                dict(
                    p=p,
                    lo=lo,
                    old=torch.randn(p - lo, 2, DKV, HD, generator=g).to(BF),
                    blk=torch.randn(16, 2, DKV, HD, generator=g).to(BF),
                    q=torch.randn(16, 32, HD, generator=g).to(BF),
                )
            )
        return out

    def ref(i):
        r = {}
        for j, s in enumerate(i):
            kv = torch.cat([s['old'], s['blk']])
            kpos = torch.arange(s['lo'], s['p'] + 16)
            r[f'out{j}'] = kref.attention(
                s['q'], torch.arange(s['p'], s['p'] + 16), kv[:, 0], kv[:, 1], kpos, window=W, block=s['p']
            )
        return r

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        ring = torch.zeros(len(i), R, DL, 2, DKV, HD, dtype=BF)
        for j, s in enumerate(i):
            ring[j, torch.arange(s['lo'], s['p']) % R, li] = s['old']
        blk = torch.cat([s['blk'] for s in i])
        q = torch.cat([s['q'] for s in i])
        pos = torch.cat([torch.arange(s['p'], s['p'] + 16) for s in i]).int()
        slot = torch.arange(len(i)).repeat_interleave(16).int()
        cta = torch.tensor([[16 * j, 16 * j + 16, 16 * j, 16 * j + 16] for j in range(len(i))], dtype=torch.int32)
        out = torch.zeros(len(q), 32 * HD, dtype=BF, device=dev)
        ops.attention(
            dev_t(q, dev),
            None,
            out,
            dev_t(pos, dev),
            dev_t(slot, dev),
            dev_t(cta, dev),
            DKV,
            SCALE,
            W,
            me.G_SLIDING,
            3,
            None,
            None,
            None,
            None,
            None,
            0,
            dev_t(ring, dev),
            li,
            dev_t(blk[:, 0], dev),
            dev_t(blk[:, 1], dev),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            coop2_from=0,
        )
        want = torch.cat([r[f'out{j}'] for j in range(len(i))]).view(len(q), -1)
        return [close('drafter attention vs kref (block=p)', out, want, rel=2.0**-6, floor=2.0**-9)]

    return make, ref, gpu


@case('drafter head (raw lm_head 202048x6656 + top-16) and bf16 SwiGLU')
def _c27():
    N, K, F = 202048, 6656, 19968

    def make():
        g = gen(27)
        w, ws = rand_nvfp4(g, N, K)
        return dict(
            w=w, ws=ws, ws2=0.0123, h=torch.randn(15, K, generator=g), gu=torch.randn(16, 2 * F, generator=g) * 4
        )

    def ref(i):
        u, ids = kref.drafter_head(i['h'], i['w'], i['ws'], i['ws2'])
        return dict(
            u=u,
            ids=ids,
            logits=kref.gemm_w4a16(i['h'].to(BF), i['w'], i['ws'], i['ws2']),
            m=kref.swiglu_epilogue(i['gu'], F)[0],
        )

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        pc, ps = repack_w4a16(ops, i['w'], i['ws'], dev)
        lg = torch.empty(15, N, device=dev)
        ops.gemm_w4a16(pc, ps, dev_t(i['h'].to(BF), dev), i['ws2'], 0.0, me.EPI_PLAIN, None, lg, me.GEMM_DECODE)
        tv, ti = torch.empty(15, 16, device=dev), torch.empty(15, 16, dtype=torch.int64, device=dev)
        ops.topk_rows(lg, 16, tv, ti)
        own_v, own_i = kref.selector_top(lg.cpu())
        m = torch.empty(16, F, dtype=BF, device=dev)
        ops.swiglu_bf16(dev_t(i['gu'], dev), m)
        return [
            close('raw head logits vs kref', lg, r['logits']),
            exact('top-16 of own logits: values', tv, own_v),
            exact('top-16 of own logits: ids', ti, own_i),
            close('top-16 values vs kref', tv, r['u']),
            close('swiglu bf16 (expf 1 ulp)', m, r['m'], rel=2.0**-7, floor=0),
        ]

    return make, ref, gpu


# drafter r2 (ARCHITECTURE §8 "drafter r2"): every fused piece of the round == the ops it replaces, on the device
DR2_GEMMS = (('dqkv', 6144, 6656), ('do', 6656, 4096), ('dgu', 39936, 6656), ('ddown', 6656, 19968),
             ('dlm', 202048, 6656), ('dfc', 6656, 33280), ('dkv', 2048, 6656))  # (spec r6: + the extend's fc / k|v)
DR2_VARIANTS = (1, 1 | 16, 1 | 32, 1 | 64, 1 | 16 | 64, 1 | 32 | 64, 1 | 256 | 512, 1 | 256 | 512 | 128)


def _dr2_attn_inputs(g, anchors, R=2112, DL=5, li=2, W=2048):
    """Drafter attention in the round's layout: per request 17 rows, a leading anchor row (position lo + 2047) then
    the block p .. p + 15; restricted contexts (lo > p - 2047) put stale random rows below lo in the ring."""
    A = len(anchors)
    ring = torch.randn(A, R, DL, 2, 8, HD, generator=g).to(BF)
    q = torch.randn(17 * A, 32, HD, generator=g).to(BF)
    blk = torch.randn(17 * A, 2, 8, HD, generator=g).to(BF)
    pos, cta = [], []
    for j, (p, lo) in enumerate(anchors):
        pos += [lo + W - 1] + list(range(p, p + 16))
        cta.append([17 * j, 17 * j + 17, 17 * j + 1, 17 * j + 17])
    return dict(ring=ring, q=q, blk=blk, pos=torch.tensor(pos, dtype=torch.int32), li=li, W=W,
                slot=torch.arange(A).repeat_interleave(17).int(), cta=torch.tensor(cta, dtype=torch.int32),
                rcta=torch.arange(A).repeat_interleave(17).int(), anchors=anchors)


def _dr2_attention(ops, a, dev, me):
    n = len(a['q'])
    out = torch.zeros(n, 32 * HD, dtype=BF, device=dev)
    po = torch.zeros(n, 32, 6, HD, device=dev)
    pm = torch.zeros(n, 32, 6, 2, device=dev)
    D = {k: dev_t(a[k], dev) for k in ('q', 'pos', 'slot', 'cta', 'rcta', 'ring')}
    blk = dev_t(a['blk'], dev)
    ops.attention(D['q'], None, out, D['pos'], D['slot'], D['cta'], 8, SCALE, a['W'], me.G_SLIDING, 3, None, None,
                  None, None, None, 0, D['ring'], a['li'], blk[:, 0].contiguous(), blk[:, 1].contiguous(), None, None,
                  None, po, pm, D['rcta'], None, 0)
    return out


@case('drafter r2: fused round pieces == the old ops (top-16, walk, resnorm, q|k|v post, conv bf16, codebook x0, '
      'anchor-free attention, forced ws GEMMs)')
def _c32():
    H, V, R = 6656, 202048, 256

    def make():
        g = gen(32)
        return dict(
            logits=torch.randn(60, V, generator=g).round(decimals=1),  # (ties: the lowest ids must win)
            S=(torch.randn(4, 15, 16, 16, generator=g) * 3).round(decimals=1),
            cand=torch.randint(0, V, (4, 15, 16), generator=g),
            seed=torch.tensor([0, 12345, 0xFFFFFFFF, 7]), step=torch.tensor([0, 1000, 99999, 3]),
            temp=torch.tensor([0.0, 1.0, 0.7, 1e-3]),
            x=torch.randn(32, H, generator=g), res=torch.randn(32, H, generator=g) * 4,
            gain=1 + 0.1 * torch.randn(H, generator=g),
            qkv=torch.randn(32, 48 * 128, generator=g) * 3, qn=1 + 0.1 * torch.randn(128, generator=g),
            kn=1 + 0.1 * torch.randn(128, generator=g), bpos=torch.arange(32).int() + 5000,
            y=torch.randn(32, H, generator=g), proj=torch.randn(32, 2, 2, H // 16, generator=g),
            base=torch.randn(2, 2, H, generator=g),
            u=torch.randn(30, 16, generator=g), gg=torch.randn(30, R, generator=g),
            pcb=torch.randn(3000, R, generator=g).to(BF), scb=torch.randn(3000, R, generator=g).to(BF),
            cid=torch.randint(0, 3000, (30, 16), generator=g), x0=torch.tensor([17, 2999]),
            attn=_dr2_attn_inputs(g, [(5000, 5000 - 2047), (6000, 6000 - 900), (100, 0)]),
        )

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        res = []
        # top-16: two-stage == topk_rows_kernel (and == kref on 15 rows)
        lg = dev_t(i['logits'], dev)
        scr = torch.empty(60 * 64 * 2 * 16, device=dev)
        for B, Vv in ((15, V), (60, V), (15, 5000), (15, 300)):
            x = lg[:B, :Vv].contiguous()
            v0, i0 = torch.empty(B, 16, device=dev), torch.empty(B, 16, dtype=torch.int64, device=dev)
            v1, i1 = torch.empty_like(v0), torch.empty_like(i0)
            with env(MG_DR2_TOPK=0):
                ops.topk_rows(x, 16, v0, i0, scr)
            with env(MG_DR2_TOPK=1):
                ops.topk_rows(x, 16, v1, i1, scr)
            res += [exact(f'top-16 B={B} V={Vv}: two-stage values == topk_rows', v1, v0),
                    exact(f'top-16 B={B} V={Vv}: two-stage ids == topk_rows', i1, i0)]
            if B == 15 and Vv == V:
                kv, ki = kref.selector_top(i['logits'][:15])
                res += [exact('top-16 two-stage == kref values', v1, kv), exact('top-16 two-stage == kref ids', i1, ki)]
        # walk: drafter_walk == kref.drafter_walk's torch ops on the device (greedy, T 1 / 0.7 / 1e-3)
        S, cand = dev_t(i['S'], dev), dev_t(i['cand'], dev)
        sd, st, tp = dev_t(i['seed'], dev), dev_t(i['step'], dev), dev_t(i['temp'], dev)
        for A in (1, 4):
            want = [torch.zeros(A, 15, dtype=torch.int64, device=dev), torch.zeros(A, 15, device=dev),
                    torch.zeros(A, 15, 16, 16, device=dev)]
            got = [torch.zeros_like(t) for t in want]
            kref.drafter_walk(S[:A], cand[:A], sd[:A], st[:A], tp[:A], torch.arange(15, device=dev), *want)
            ops.drafter_walk(S[:A].contiguous(), cand[:A].contiguous(), sd[:A], st[:A], tp[:A], *got)
            for nm, a, b in zip(('ids', 'conf', 'Z'), got, want):
                res.append(exact(f'walk A={A}: {nm} == torch ops', a, b))
        # fused residual add + norm == copy_ / add_ + prenorm + fp32 copy
        X, G = dev_t(i['x'], dev), dev_t(i['gain'], dev)
        for first in (1, 0):
            r0, r1 = dev_t(i['res'], dev).clone(), dev_t(i['res'], dev).clone()
            h0, h1 = torch.empty(32, H, dtype=BF, device=dev), torch.empty(32, H, dtype=BF, device=dev)
            f1 = torch.empty(32, H, device=dev)
            (r0.copy_ if first else r0.add_)(X)
            ops.prenorm(r0, G, 1e-5, 1, h0, None, None, None)
            ops.drafter_resnorm(X, r1, G, 1e-5, first, h1, f1)
            res += [exact(f'resnorm first={first}: res', r1, r0), exact(f'resnorm first={first}: h', h1, h0),
                    exact(f'resnorm first={first}: hf == float(h)', f1, h0.float())]
        # q|k|v post into the 17-row groups == head_norm_rope x 3 + copies
        qkv, qn, kn, bp = dev_t(i['qkv'], dev), dev_t(i['qn'], dev), dev_t(i['kn'], dev), dev_t(i['bpos'], dev)
        inv = dev_t(1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128), dev)
        old = [torch.zeros(34, h, 128, dtype=BF, device=dev) for h in (32, 8, 8)]
        new = [torch.zeros_like(t) for t in old]
        for (lo, hi, w, rot), dst in zip(((0, 32, qn, True), (32, 40, kn, True), (40, 48, None, False)), old):
            tmp = torch.empty(32, hi - lo, 128, dtype=BF, device=dev)
            ops.head_norm_rope(qkv.view(32, 48, 128)[:, lo:hi], w, 1e-5, inv if rot else None, bp, tmp, None, None, 0, 0,
                               None)
            dst.view(2, 17, hi - lo, 128)[:, 1:] = tmp.view(2, 16, hi - lo, 128)
        ops.drafter_qkv_post(qkv, qn, kn, 1e-5, inv, bp, 32, 8, *new)
        for nm, a, b in zip('qkv', new, old):
            res.append(exact(f'q|k|v post: {nm} (17-row groups) == head_norm_rope + copy', a, b))
        # conv with a bf16 output == conv + cast
        Y, PR, BS = dev_t(i['y'], dev), dev_t(i['proj'], dev), dev_t(i['base'], dev)
        for side in (0, 1):
            o0 = torch.empty(32, H, device=dev)
            ops.drafter_conv(Y, PR[:, side], BS[side], o0)
            ob, o1 = torch.empty(32, H, dtype=BF, device=dev), torch.empty(32, H, device=dev)
            ops.drafter_conv(Y, PR[:, side], BS[side], None, ob)
            res.append(exact(f'conv side {side}: bf16 out == cast', ob, o0.to(BF)))
            ops.drafter_conv(Y, PR[:, side], BS[side], o1, ob)
            res += [exact(f'conv side {side}: both outs fp32', o1, o0), exact(f'conv side {side}: both outs bf16', ob,
                                                                              o0.to(BF))]
        # codebook scores with the predecessors built in == two copies + codebook_scores
        U, GG, PC, SC = dev_t(i['u'], dev), dev_t(i['gg'], dev), dev_t(i['pcb'], dev), dev_t(i['scb'], dev)
        cid, x0 = dev_t(i['cid'], dev), dev_t(i['x0'], dev)
        pred = torch.empty(30, 16, dtype=torch.int64, device=dev)
        pred.view(2, 15, 16)[:, 0] = x0.view(2, 1)
        pred.view(2, 15, 16)[:, 1:] = cid.view(2, 15, 16)[:, :-1]
        S0, S1 = torch.empty(30 * 256, device=dev), torch.empty(30 * 256, device=dev)
        ops.codebook_scores(U, GG, PC, SC, pred, cid, S0)
        ops.codebook_scores(U, GG, PC, SC, torch.zeros_like(pred), cid, S1, x0)
        res.append(exact('codebook scores x0 == pred copies', S1, S0))
        # attention: the anchor row only sets the key range (block 2) == attending it (block 1), real rows
        a = i['attn']
        with env(MG_DR2_ATTN=0):
            o0 = _dr2_attention(ops, a, dev, me)
        with env(MG_DR2_ATTN=1):
            o1 = _dr2_attention(ops, a, dev, me)
        real = torch.ones(len(a['q']), dtype=torch.bool)
        real[::17] = False
        res.append(exact('drafter attention, anchor row skipped == attended (block rows)', o1[real.to(dev)],
                         o0[real.to(dev)]))
        for j, (p, lo) in enumerate(a['anchors']):  # (and the block rows vs kref over [lo, p) + the block)
            ctx = a['ring'][j, torch.arange(lo, p) % a['ring'].shape[1], a['li']]
            k = torch.cat([ctx[:, 0], a['blk'][17 * j + 1:17 * j + 17, 0]])
            vv = torch.cat([ctx[:, 1], a['blk'][17 * j + 1:17 * j + 17, 1]])
            want = kref.attention(a['q'][17 * j + 1:17 * j + 17], torch.arange(p, p + 16), k, vv,
                                  torch.arange(lo, p + 16), window=a['W'], block=p)
            res.append(close(f'drafter attention block 2, request {j} (lo {lo}, p {p}) vs kref', o1[17 * j + 1:17 * j + 17],
                             want.reshape(16, -1), rel=2.0**-6, floor=2.0**-9))
        # drafter GEMMs: every decode config and the forced ws kernel == the decode default, bit for bit
        for nm, N, K in DR2_GEMMS:
            w, sc = _rand_w(dev, N, K, False, ops=ops)
            for T in ((15,) if nm == 'dlm' else (16,)) + (32,):
                xx = (torch.randn(T, K, device=dev) * 0.5).to(BF)
                base = None
                for var in DR2_VARIANTS:
                    out = torch.empty(T, N, device=dev)
                    ops.gemm_w4a16(w, sc, xx, 0.0123, 0.0, me.EPI_PLAIN, None, out, var)
                    if base is None:
                        base = out
                    else:
                        res.append(exact(f'gemm {nm} {N}x{K} T={T} variant {var} == decode', out, base))
            del w, sc
            torch.cuda.empty_cache()
        return res

    return make, ref, gpu


# ========================================================================================= graph + PDL capture
@case('CUDA graph + PDL capture == eager (decode-shaped chain)', small=True)
def _c24():
    H, F, T = 1536, 1024, 4

    def make():
        g = gen(24)
        return dict(
            wgu=rand_nvfp4(g, 2 * F, H),
            wd=rand_nvfp4(g, H, F),
            x=torch.randn(T, H, generator=g),
            gain=1 + 0.1 * torch.randn(H, generator=g),
            v=torch.randn(H, generator=g),
        )

    def ref(i):
        return {}

    def gpu(i, r, dev, ops):
        import musegine_ext as me

        gc, gs_ = repack_w4a4(ops, *i['wgu'], dev, swiglu=True)
        dc, ds = repack_w4a4(ops, *i['wd'], dev)
        X0, G, Vv = dev_t(i['x'], dev), dev_t(i['gain'], dev), dev_t(i['v'] / i['v'].norm(), dev)
        bufs = dict(
            x=X0.clone(),
            c=torch.empty(T, H // 2, dtype=U8, device=dev),
            s=torch.empty(T, H // 16, dtype=U8, device=dev),
            g=torch.empty(T, device=dev),
            m=torch.empty(T, F, dtype=BF, device=dev),
            amax=torch.empty(T, F // 128, device=dev),
            dc=torch.empty(T, F // 2, dtype=U8, device=dev),
            ds=torch.empty(T, F // 16, dtype=U8, device=dev),
            dg=torch.empty(T, device=dev),
            y=torch.empty(T, H, device=dev),
        )

        def step(b):
            ops.prenorm(b['x'], G, 1e-5, 2, None, b['c'], b['s'], b['g'])
            ops.gemm_w4a4(gc, gs_, b['c'], b['s'], b['g'], 0.01, me.EPI_SWIGLU, b['m'], b['amax'], 0)
            ops.down_act_quant(b['m'], b['amax'], b['dc'], b['ds'], b['dg'])
            ops.gemm_w4a4(dc, ds, b['dc'], b['ds'], b['dg'], 0.01, me.EPI_PLAIN, b['y'], None, 0)
            ops.post_edit_residual(b['x'], b['y'], Vv, None, 1.0, G, 1e-8, None, 0, None, 0.0, None, None, None, None)

        for _ in range(3):
            step(bufs)
        eager = bufs['x'].clone()
        bufs['x'].copy_(X0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            step(bufs)  # warm
        torch.cuda.current_stream().wait_stream(s)
        bufs['x'].copy_(X0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode='thread_local'):
            step(bufs)
        bufs['x'].copy_(X0)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        return [exact('graph replay x3 == eager x3', bufs['x'], eager)]

    return make, ref, gpu


# ============================================================================================================ run
def ref_path(c):
    safe = ''.join(ch if ch.isalnum() else '_' for ch in c.name)
    return os.path.join(REF_DIR, safe + '.pt')


def _ref_src(c):
    """hash of the case's ref() source: a cached reference made by an older ref() is recomputed (window r7: the fp8
    cases' cache predated r['f8f'] -> KeyError). Caches without the tag (older runs) are trusted as before."""
    import hashlib
    import inspect

    return hashlib.sha1(inspect.getsource(c.ref).encode()).hexdigest()[:12]


def get_ref(c, inputs, compute_ok=True):
    p = ref_path(c)
    if os.path.exists(p):
        r = torch.load(p)
        if r.pop('_src', None) in (None, _ref_src(c)) or not compute_ok:
            return r
    if not compute_ok:
        return None
    r = c.ref(inputs)
    os.makedirs(REF_DIR, exist_ok=True)
    torch.save(dict(r, _src=_ref_src(c)), p)
    return r


def only_names(arg):
    """--only NAME[,NAME]: exact case names, comma-separated (a name that itself holds a comma is matched whole)."""
    names, buf, known = set(), '', {c.name for c in CASES}
    for part in arg.split(','):
        buf = f'{buf},{part}' if buf else part
        if buf.strip() in known:
            names.add(buf.strip())
            buf = ''
    if buf:
        raise SystemExit(f'--only: no case named {buf.strip()!r} (see --list)')
    return names


def selected(args):
    only = only_names(args.only) if args.only else None
    cs = [
        c
        for c in CASES
        if (not args.small or c.small)
        and (not args.k or any(k in c.name for k in args.k))
        and (only is None or c.name in only)
    ]
    return cs


DUMP_CAP = 50 << 20  # --dump: total bytes saved across the run


def dump_case(d, c, inputs, failed, budget):
    """Save the failing checks' kernel / kref tensors, then the inputs, while the byte budget lasts (a tensor that
    doesn't fit is recorded by shape only). Returns the bytes left."""
    def take(t):
        nonlocal budget
        if not torch.is_tensor(t):
            return t
        n = t.numel() * t.element_size()
        if n > budget:
            return f'skipped (cap): {t.dtype} {tuple(t.shape)}'
        budget -= n
        return t.detach().cpu().clone()

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(walk(v) for v in x)
        return take(x)

    checks = {label: {'kernel': take(g), 'kref': take(w)} for label, g, w in failed}
    out = {'case': c.name, 'checks': checks, 'inputs': walk(inputs)}
    os.makedirs(d, exist_ok=True)
    torch.save(out, os.path.join(d, os.path.basename(ref_path(c))))
    return budget


def run_cases(cases, dev, dump=None):
    global FAILED
    import musegine_ext as me

    ops = me.ops
    total_bad = 0
    budget = DUMP_CAP
    for c in cases:
        t0 = time.time()
        inputs = c.make()
        r = get_ref(c, inputs)
        FAILED = [] if dump else None
        try:
            res = c.gpu(inputs, r, dev, ops)
            torch.cuda.synchronize()
        except Exception as e:  # a launch / shape error fails the case, the matrix continues
            res = [('exception', False, f'{type(e).__name__}: {e}')]
        bad = [x for x in res if not x[1]]
        total_bad += len(bad)
        if dump and bad:
            budget = dump_case(dump, c, inputs, FAILED, budget)
        FAILED = None
        print(f'[{"PASS" if not bad else "FAIL"}] {c.name}  ({len(res)} checks, {time.time() - t0:.1f} s)')
        for label, ok, detail in res:
            if not ok or os.environ.get('MG_VERBOSE'):
                print(f'    {"ok  " if ok else "FAIL"} {label}: {detail}')
    return total_bad


def sanitizer():
    for c in (
        shutil.which('compute-sanitizer'),
        os.path.join(os.environ.get('CUDA_HOME', '/usr/local/cuda'), 'bin', 'compute-sanitizer'),
        os.path.join(ROOT, 'third_party/cuda-13.2/nvidia/cu13/compute-sanitizer/compute-sanitizer'),
    ):
        if c and os.path.exists(c):
            return c
    return None


# ============================================================================================ perf round 1 bench
R5_OFF = dict(MG_QKVG_FUSE=0, MG_ATTN_FCOMB=0, MG_GLUE_QBLK=0, MG_POST_XPRE=0)  # decode r5's switches off
R4_OFF = dict(MG_GEMM_WS=0, MG_PDL_EARLY_COMB=1, **R5_OFF)  # decode r4's (and r5's) switches off (older rounds' rows)
R2_OFF = dict(MG_ATTN_PREFILL_V2=0, MG_L2_PF_DEEP_MB=0, **R4_OFF)  # perf round 2's switches off
OLD = dict(MG_GLUE_V1=1, MG_ATTN_COOP=0, MG_L2_PF_MB=0, MG_PDL_EARLY=0, **R2_OFF)  # every perf round 1 switch off
NEW = dict(MG_GLUE_V1=0, MG_ATTN_COOP=1, MG_L2_PF_MB=8, MG_PDL_EARLY=1, **R2_OFF)  # = round 1
R2 = dict(MG_GLUE_V1=0, MG_ATTN_COOP=2, MG_L2_PF_MB=8, MG_PDL_EARLY=2, MG_ATTN_PREFILL_V2=1, MG_L2_PF_DEEP_MB=16, **R4_OFF)
# perf round 3 defaults: PDL early / deep prefetch back to round 1, coop / coop2 per row by context
R3 = dict(MG_GLUE_V1=0, MG_ATTN_COOP=3, MG_L2_PF_MB=8, MG_PDL_EARLY=1, MG_ATTN_PREFILL_V2=1, MG_L2_PF_DEEP_MB=0, **R4_OFF)
R4 = dict(R3, MG_GEMM_WS=1, MG_PDL_EARLY_COMB=2)  # decode r4 as built (its window reverted both to R3's values)
R4D = dict(R3)  # the defaults decode r5 started from (= R3: ws off, combine release 1)
R5 = dict(R3, MG_QKVG_FUSE=1, MG_ATTN_FCOMB=1, MG_GLUE_QBLK=1, MG_POST_XPRE=1)  # decode r5 defaults
BENCH_OUT = os.path.join(ROOT, 'data', 'gpu_bench.json')
ATTN_OUT = os.path.join(ROOT, 'data', 'attn_variants.json')
SWEEP_CTX = (32768, 65536, 131072, 262144, 524288, (1 << 20) - 64)
SWEEP_B = (1, 2, 4)


def crossover(ms):
    """{ctx: (coop us, coop2 us)} -> the smallest swept context from which coop2 is faster at every larger one
    (None: never)."""
    c2 = None
    for ctx in sorted(ms, reverse=True):
        if ms[ctx][1] >= ms[ctx][0]:
            break
        c2 = ctx
    return c2


class Bench:
    """us per call of a launch sequence, replayed from a CUDA graph of `reps` copies (the extension's PDL edges
    inside it); flush=True puts a 256 MB memset before each copy (L2 cold, as in a real step where ~15 GB of weights
    stream between two uses) and subtracts the memset's own time."""

    def __init__(self, dev):
        self.dev = dev
        self.junk = torch.empty(256 << 20, dtype=U8, device=dev)
        self._flush_us = None

    def _graph_us(self, fn, reps):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()  # warm (smem opt-ins happen outside the capture)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, capture_error_mode='thread_local'):
            for _ in range(reps):
                fn()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(5):
            a.record()
            gr.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3 / reps)
        del gr
        return sorted(ts)[2]

    def us(self, fn, flush=True, reps=20):
        if not flush:
            return self._graph_us(fn, reps)
        if self._flush_us is None:
            self._flush_us = self._graph_us(lambda: self.junk.zero_(), reps)

        def f():
            self.junk.zero_()
            fn()
        return self._graph_us(f, reps) - self._flush_us


def _rand_w(dev, n, k, a4, swiglu=False, ops=None):
    """Random NVFP4 weight generated on the device, repacked (A4 / A16 tile order)."""
    import musegine_ext as me

    c = torch.randint(0, 256, (n, k // 2), dtype=U8, device=dev)
    sc = torch.randint(0x20, 0x40, (n, k // 16), dtype=U8, device=dev)
    pc, ps = torch.empty_like(c), torch.empty_like(sc)
    mp = me.ROWS_SWIGLU if swiglu else me.ROWS_PLAIN
    ops.repack(c, pc, me.REPACK_W4A4 if a4 else me.REPACK_W4A16, k, mp, n // 2)
    ops.repack(sc, ps, me.REPACK_W4A4_SCALES if a4 else me.REPACK_W4A16_SCALES, k, mp, n // 2)
    torch.cuda.synchronize()  # (repack -> GEMM needs a sync: ops_gemm.cu)
    return pc, ps


class Layer:
    """One decode layer of the real shapes at B requests x W = 1 (model.Cuda._run's launches), random weights,
    sliding (ring) or global (NVFP4 pages at context ctx)."""

    def __init__(self, dev, ops, B, glob, ctx, gl=1, lm=False):
        import musegine_ext as me

        self.ops, self.B, self.glob, self.ctx = ops, B, glob, ctx
        self.gl, self.gli = gl, gl // 2  # decode attn r6: pool layers (13 = the engine's strided per-layer layout)
        H, F, NQ = 6656, 19968, NH * HD
        z = lambda *sh, dt=torch.float32: torch.zeros(*sh, dtype=dt, device=dev)  # noqa: E731
        self.w = dict(qkvg=_rand_w(dev, (2 * NH + 2 * NKV) * HD, H, False, ops=ops), o=_rand_w(dev, H, NQ, False, ops=ops),
                      gu=_rand_w(dev, 2 * F, H, True, True, ops=ops), down=_rand_w(dev, H, F, True, ops=ops))
        self.x0, self.h0 = torch.randn(B, H, device=dev), torch.randn(B, H, device=dev).to(BF)
        self.b = dict(x=self.x0.clone(), h=self.h0.clone(), acc=z(B, (2 * NH + 2 * NKV) * HD),
                      q=z(B, NH, HD, dt=BF), gate=z(B, NQ, dt=BF), att=z(B, NQ, dt=BF), y=z(B, H),
                      a=z(B, H // 2, dt=U8), as_=z(B, H // 16, dt=U8), gs=z(B), m=z(B, F, dt=BF), amax=z(B, F // 128),
                      dc=z(B, F // 2, dt=U8), ds=z(B, F // 16, dt=U8), dg=z(B))
        self.gain = [1 + 0.1 * torch.randn(H, device=dev) for _ in range(4)]
        v = torch.randn(H, device=dev)
        self.v = v / v.norm()
        self.pos = torch.full((B,), ctx, dtype=torch.int32, device=dev)
        self.rs = torch.arange(B, dtype=torch.int32, device=dev)
        self.flg = torch.ones(B, dtype=torch.int32, device=dev)
        self.cta = torch.tensor([[j, j + 1, j, j + 1] for j in range(B)], dtype=torch.int32, device=dev)
        self.rc = torch.arange(B, dtype=torch.int32, device=dev)
        self.J = ctx // (kref.SPLIT * me.G_GLOBAL) + 1 if glob else 6
        import model  # perf round 3: the engine's coop2_from for B (data/attn_variants.json, else the default)
        self.c2 = model.coop2_from(model.load_attn_variants(), B)
        self.po = z(B, NH, self.J, HD)
        self.pm = z(B, NH, self.J, 2)
        self.inv = 1.0 / 500000.0 ** (torch.arange(0, HD, 2, dtype=torch.float32, device=dev) / HD)
        if glob:
            npg = ctx // 256 + 1
            self.pages = [torch.randint(0, 256, (B * npg * 256 + 256, gl, NKV, n), dtype=U8, device=dev)
                          for n in (64, 8, 64, 8)]
            for t in self.pages[1::2]:
                t.clamp_(0x28, 0x3f)  # (modest e4m3 scales)
            if lm:  # decode attn r7: the layer-major pool (kvpool MG_KV_LAYOUT=layer)
                self.pages = [lmaj(t) for t in self.pages]
            self.tbl = (1 + torch.arange(B * npg, dtype=torch.int32, device=dev)).view(B, npg)
        else:
            self.ring = (torch.randn(B + 1, 2112, 1, 2, NKV, HD, device=dev) * 0.5).to(BF)

    def attention(self):
        import musegine_ext as me

        b, o = self.b, self.ops
        if self.glob:
            pk, pks, pv, pvs = self.pages
            o.attention(b['q'], b['gate'], b['att'], self.pos, self.rs, self.cta, NKV, SCALE, 0, me.G_GLOBAL,
                        me.ATTN_GLOBAL, pk, pks, pv, pvs, self.tbl, self.gli, None, 0, None, None, None, None, None, self.po,
                        self.pm, self.rc, None, coop2_from=self.c2)
        else:
            o.attention(b['q'], b['gate'], b['att'], self.pos, self.rs, self.cta, NKV, SCALE, 2048, me.G_SLIDING,
                        me.ATTN_SLIDING, None, None, None, None, None, 0, self.ring, 0, None, None, None, None, None,
                        self.po, self.pm, self.rc, None, coop2_from=0)

    def qkvg_post(self):
        b = self.b
        if self.glob:
            pk, pks, pv, pvs = self.pages
            self.ops.qkvg_post(b['acc'], NH, NKV, 3.87, 1e-5, None, self.pos, self.rs, self.flg, b['q'], b['gate'],
                               None, 0, pk, pks, pv, pvs, self.tbl, self.gli, None, None, None, None, None, None, None,
                               None)
        else:
            self.ops.qkvg_post(b['acc'], NH, NKV, 3.87, 1e-5, self.inv, self.pos, self.rs, self.flg, b['q'], b['gate'],
                               self.ring, 0, None, None, None, None, None, 0, None, None, None, None, None, None, None,
                               None)

    def qkvg(self):  # decode r5: GEMM + qkvg_post as one op (two kernels under MG_QKVG_FUSE=0), as model.Cuda
        import musegine_ext as me

        b, (w, s) = self.b, self.w['qkvg']
        var = me.GEMM_DECODE | me.GEMM_WS
        if self.glob:
            pk, pks, pv, pvs = self.pages
            self.ops.qkvg_gemm(w, s, b['h'], 0.01, var, b['acc'], NH, NKV, 3.87, 1e-5, None, self.pos, self.rs,
                               self.flg, b['q'], b['gate'], None, 0, pk, pks, pv, pvs, self.tbl, 0, None, None, None,
                               None, None, None, None, None)
        else:
            self.ops.qkvg_gemm(w, s, b['h'], 0.01, var, b['acc'], NH, NKV, 3.87, 1e-5, self.inv, self.pos, self.rs,
                               self.flg, b['q'], b['gate'], self.ring, 0, None, None, None, None, None, 0, None, None,
                               None, None, None, None, None, None)

    def gemm(self, name):
        import musegine_ext as me

        b, (w, s), o = self.b, self.w[name], self.ops
        if name == 'qkvg':  # (decode r4: model.Cuda._var adds GEMM_WS to q|k|v|gate / o; MG_GEMM_WS=0 = before)
            o.gemm_w4a16(w, s, b['h'], 0.01, 0.0, me.EPI_PLAIN, None, b['acc'], me.GEMM_DECODE | me.GEMM_WS)
        elif name == 'o':  # (model.Cuda._var: o / gu carry the round 2 deep-prefetch bit; MG_L2_PF_DEEP_MB=0 = round 1)
            o.gemm_w4a16(w, s, b['att'], 0.01, 0.0, me.EPI_PLAIN, None, b['y'],
                         me.GEMM_DECODE | me.GEMM_PF_DEEP | me.GEMM_WS)
        elif name == 'gu':
            o.gemm_w4a4(w, s, b['a'], b['as_'], b['gs'], 0.01, me.EPI_SWIGLU, b['m'], b['amax'],
                        me.GEMM_DECODE | me.GEMM_PF_DEEP)
        else:
            o.gemm_w4a4(w, s, b['dc'], b['ds'], b['dg'], 0.01, me.EPI_PLAIN, b['y'], None, me.GEMM_DECODE)

    def post(self, which):
        b, g = self.b, self.gain
        if which == 'attn':
            self.ops.post_edit_residual(b['x'], b['y'], self.v, None, 0.5, g[0], 1e-6, None, 2, g[1], 1e-6, None,
                                        b['a'], b['as_'], b['gs'])
        else:
            self.ops.post_edit_residual(b['x'], b['y'], self.v, None, 0.5, g[2], 1e-6, None, 1, g[3], 1e-6, b['h'],
                                        None, None, None)

    def daq(self):
        b = self.b
        self.ops.down_act_quant(b['m'], b['amax'], b['dc'], b['ds'], b['dg'])

    def reset(self):
        self.b['x'].copy_(self.x0)
        self.b['h'].copy_(self.h0)

    def run(self):
        self.qkvg()
        self.attention()
        self.gemm('o')
        self.post('attn')
        self.gemm('gu')
        self.daq()
        self.gemm('down')
        self.post('mlp')


class Prefill:
    """One layer's prefill attention of a `rows`-row chunk at context ctx (real head shapes): global (NVFP4 pages) or
    sliding (ring + the chunk's scratch rows). The CTA table / row_ws follow MG_ATTN_PREFILL_V2 as model.py does."""

    def __init__(self, dev, ops, ctx, rows, glob):
        self.ops, self.glob, self.ctx, self.rows = ops, glob, ctx, rows
        n = ctx + rows
        self.q = torch.randn(rows, NH, HD, device=dev).to(BF)
        self.gate = torch.randn(rows, NH * HD, device=dev).to(BF)
        self.out = torch.zeros(rows, NH * HD, dtype=BF, device=dev)
        self.pos = torch.arange(ctx, n, dtype=torch.int32, device=dev)
        self.rs = torch.zeros(rows, dtype=torch.int32, device=dev)
        self.ws = torch.zeros(rows * NH * (HD + 2), device=dev)
        self.cta = {k: torch.tensor([[t, min(t + k, rows), 0, rows] for t in range(0, rows, k)], dtype=torch.int32,
                                    device=dev) for k in (4, 8, 12)}
        if glob:
            npg = n // 256 + 1
            self.pages = [torch.randint(0, 256, (npg * 256, 1, NKV, m), dtype=U8, device=dev) for m in (64, 8, 64, 8)]
            for t in self.pages[1::2]:
                t.clamp_(0x28, 0x3f)
            self.tbl = torch.arange(npg, dtype=torch.int32, device=dev)[None]
        else:
            self.ring = (torch.randn(2, 2112, 1, 2, NKV, HD, device=dev) * 0.5).to(BF)
            self.ks = (torch.randn(rows, NKV, HD, device=dev) * 0.5).to(BF)
            self.vs = (torch.randn(rows, NKV, HD, device=dev) * 0.5).to(BF)

    def tflop(self):  # QK^T + PV MMA work (13 global layers' formula per layer: 32 heads x 128 x 4 per key)
        keys = sum(min(p + 1, 2048) if not self.glob else p + 1 for p in range(self.ctx, self.ctx + self.rows))
        return NH * HD * 4 * keys / 1e12

    def run(self):
        import musegine_ext as me

        v2 = os.environ.get('MG_ATTN_PREFILL_V2', '1') != '0'
        cta, ws = (self.cta[8], self.ws) if v2 else (self.cta[4], None)
        if v2 and self.glob and os.environ.get('MG_ATTN_FP8') == '1' and os.environ.get('MG_ATTN_FP8X') == '18':
            cta = self.cta[12]  # (cold prefill r13: model.py's 12-row global CTAs, rows >= G12_MIN)
        o = self.ops
        if self.glob:
            pk, pks, pv, pvs = self.pages
            kvs = torch.tensor([[0, self.ctx + self.rows]], dtype=torch.int32) if v2 else None  # (as model.py)
            o.attention(self.q, self.gate, self.out, self.pos, self.rs, cta, NKV, SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL,
                        pk, pks, pv, pvs, self.tbl, 0, None, 0, None, None, None, None, None, None, None, None, ws, 0,
                        None, kvs)
        else:
            kvs = torch.tensor([[0, self.ctx + self.rows]], dtype=torch.int32) if v2 else None  # (MG_ATTN_SLIDE8)
            o.attention(self.q, self.gate, self.out, self.pos, self.rs, cta, NKV, SCALE, 2048, me.G_SLIDING,
                        me.ATTN_SLIDING, None, None, None, None, None, 0, self.ring, 0, self.ks, self.vs, None, None,
                        None, None, None, None, ws, 0, None, kvs)


def bench2(bn, ab, dev, ops, checks):
    """perf round 2: round 1 (R2_OFF) vs round 2 per changed op, prefill attention with its achieved TFLOPS, the
    deep-prefetch budget sweep, whole layers; plus the prefill v2 == v1 bit check at the bench shapes."""
    r12 = ((NEW, R2),)
    S1 = Layer(dev, ops, 1, False, 5000)
    ab('r2: gemm o T=1 (alone)', lambda: S1.gemm('o'), pairs=r12)
    ab('r2: pair attention -> gemm o', lambda: (S1.attention(), S1.gemm('o')), pairs=r12)
    ab('r2: pair attention -> gemm o, PDL early 1 vs 2', lambda: (S1.attention(), S1.gemm('o')),
       pairs=((dict(R2, MG_PDL_EARLY=1), R2),))
    ab('r2: qkvg_post -> attention -> gemm o', lambda: (S1.qkvg_post(), S1.attention(), S1.gemm('o')), pairs=r12)
    ab('r2: pair post_attn -> gemm gu', lambda: (S1.post('attn'), S1.gemm('gu')), pairs=r12)
    ab('r2: layer sliding B=1 (9 launches)', S1.run, flush=False, pairs=r12)
    for mb in (8, 12, 24, 32):  # deep budget sweep (R2 = 16)
        ab(f'r2: pair attention -> gemm o, deep {mb} MB vs 16', lambda: (S1.attention(), S1.gemm('o')),
           pairs=((dict(R2, MG_L2_PF_DEEP_MB=mb), R2),))
        ab(f'r2: pair post_attn -> gemm gu, deep {mb} MB vs 16', lambda: (S1.post('attn'), S1.gemm('gu')),
           pairs=((dict(R2, MG_L2_PF_DEEP_MB=mb), R2),))
    for ctx, Bs in ((131072, (1, 4)), ((1 << 20) - 64, (1, 4))):
        for B in Bs:
            G1 = Layer(dev, ops, B, True, ctx)
            ab(f'r2: attn global decode ctx {ctx} B={B} (+combine)', G1.attention, pairs=r12)
            if B == 1 and ctx == 131072:
                ab(f'r2: layer global ctx {ctx} B=1', G1.run, flush=False, pairs=r12)
            del G1
            torch.cuda.empty_cache()
    for ctx, glob in ((0, True), (32768, True), (131072, True), (32768, False)):
        P = Prefill(dev, ops, ctx, 2048, glob)
        nm = f'r2: prefill attn {"global" if glob else "sliding"} 2048 rows at {ctx}'
        ab(nm, P.run, flush=False, pairs=r12)
        t0, t1 = ab.last
        print(f'      {P.tflop() / (t0 * 1e-6):.0f} -> {P.tflop() / (t1 * 1e-6):.0f} TFLOPS', flush=True)
        with env(**NEW):
            P.run()
            want = P.out.clone()
        with env(**R2):
            P.out.zero_()
            P.run()
        checks.append(exact(f'{nm}: v2 == v1', P.out, want))
        print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
        del P
        torch.cuda.empty_cache()


def bench3(bn, ab, dev, ops, checks, attn_path=ATTN_OUT):
    """perf round 3: coop vs coop2 global decode attention over SWEEP_CTX x SWEEP_B -> data/attn_variants.json
    (the engine's per-bucket coop2_from); the per-row split at the chosen crossover vs the better kernel; prefill
    chunk 2,040 vs 2,048 rows (510 vs 512 CTAs on 170 SMs); round 2's PDL early / deep prefetch vs round 3's
    defaults at layer level (kept only above +2%)."""
    import json

    import model

    sweep = {}
    for B in SWEEP_B:
        ms = {}
        for ctx in SWEEP_CTX:
            G1 = Layer(dev, ops, B, True, ctx)
            ab(f'r3: attn global ctx {ctx} B={B} coop vs coop2', G1.attention,
               pairs=((dict(R3, MG_ATTN_COOP=1), dict(R3, MG_ATTN_COOP=2)),))
            ms[ctx] = ab.last
            del G1
            torch.cuda.empty_cache()
        sweep[B] = ms
    table = {str(B): crossover(ms) for B, ms in sweep.items()}
    with open(attn_path, 'w') as f:
        json.dump(dict(coop2_from=table, note='keys from which coop2 beats coop per B (null: never); '
                       'model.load_attn_variants', sweep={str(B): {str(c): [round(a, 2), round(b, 2)]
                                                                 for c, (a, b) in ms.items()}
                                                          for B, ms in sweep.items()}), f, indent=1)
    print(f'  coop2_from {table} -> {attn_path}', flush=True)
    tab = model.load_attn_variants(attn_path)
    for B, ctx in ((1, 131072), (1, (1 << 20) - 64), (4, 131072)):  # the split as the engine runs it vs the best
        G1 = Layer(dev, ops, B, True, ctx)
        G1.c2 = model.coop2_from(tab, B)
        best = dict(R3, MG_ATTN_COOP=1 if min(sweep[B][ctx]) == sweep[B][ctx][0] else 2)
        ab(f'r3: attn global ctx {ctx} B={B} best kernel vs auto split', G1.attention, pairs=((best, R3),))
        with env(**dict(R3, MG_ATTN_COOP=1)):
            G1.attention()
            want = G1.b['att'].clone()
        with env(**R3):
            G1.b['att'].zero_()
            G1.attention()
        checks.append(exact(f'r3: auto split ctx {ctx} B={B} == coop', G1.b['att'], want))
        print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
        del G1
        torch.cuda.empty_cache()
    for ctx, glob in ((32768, True), (131072, True), (32768, False), (131072, False)):
        res = {}
        for rows in (2048, 2040):
            P = Prefill(dev, ops, ctx, rows, glob)
            with env(**R3):
                res[rows] = (bn.us(P.run, False), P.tflop())
            del P
            torch.cuda.empty_cache()
        (t8, f8), (t0, f0) = res[2048], res[2040]
        nm = f'r3: prefill attn {"global" if glob else "sliding"} at {ctx}, us/row 2048 vs 2040'
        print(f'  {nm}: {t8 / 2048:.2f} vs {t0 / 2040:.2f} (x{(t8 / 2048) / (t0 / 2040):.3f}; '
              f'{f8 / (t8 * 1e-6):.0f} vs {f0 / (t0 * 1e-6):.0f} TFLOPS)', flush=True)
        ab.rows.append(dict(name=nm, old_us=round(t8 / 2048, 3), new_us=round(t0 / 2040, 3)))
    S1 = Layer(dev, ops, 1, False, 5000)
    G1 = Layer(dev, ops, 1, True, 131072)
    for nm, fn in (('layer sliding B=1', S1.run), ('layer global ctx 131072 B=1', G1.run),
                   ('pair attention -> gemm o', lambda: (S1.attention(), S1.gemm('o')))):
        ab(f'r3: {nm}, PDL early 2 vs 1', fn, flush=nm.startswith('pair'), pairs=((dict(R3, MG_PDL_EARLY=2), R3),))
        ab(f'r3: {nm}, deep 16 MB vs off', fn, flush=nm.startswith('pair'),
           pairs=((dict(R3, MG_L2_PF_DEEP_MB=16), R3),))
    del S1, G1
    torch.cuda.empty_cache()


BENCH_DRAFTER_OUT = os.path.join(ROOT, 'data', 'gpu_bench_drafter.json')


def bench_drafter(dev, out_path=BENCH_DRAFTER_OUT, variants_path=None):
    """--bench-drafter (drafter r2): (1) the round's W4A16 GEMMs per matrix (q|k|v, o, gate|up, down, raw lm_head) at
    the round sizes of A = 1 / 2 / 4 requests over the decode configs + the forced ws kernel, L2 cold, bit-equal
    across configs; the fastest per (matrix, n-tile bucket) -> data/drafter_variants.json (model.load_variants merges
    it); (2) each fused piece old vs new (graph-timed). -> data/gpu_bench_drafter.json"""
    import json

    import model
    import musegine_ext as me

    ops, bn, rows, checks = me.ops, Bench(dev), [], []
    table, timing = {}, {}
    variants_path = variants_path or model.DRAFTER_VARIANTS
    torch.manual_seed(0)
    with torch.no_grad():
        for nm, N, K in DR2_GEMMS:
            w, sc = _rand_w(dev, N, K, False, ops=ops)
            for T in ((4, 8, 16, 32, 64) if nm in ('dfc', 'dkv') else tuple((15 if nm == 'dlm' else 16) * A
                                                                             for A in (1, 2, 4))):  # (extend: B W rows)
                xx = (torch.randn(T, K, device=dev) * 0.5).to(BF)
                out = torch.empty(T, N, device=dev)
                best, ref = None, None
                for var in DR2_VARIANTS:
                    us = bn.us(lambda: ops.gemm_w4a16(w, sc, xx, 0.0123, 0.0, me.EPI_PLAIN, None, out, var))
                    timing[f'{nm}:{T}:{var}'] = round(us, 1)
                    if ref is None:
                        ref = out.clone()
                    elif not torch.equal(out, ref):
                        checks.append((f'gemm {nm} T={T} variant {var} == variant 1', False, 'differs'))
                    if best is None or us < best[0]:
                        best = (us, var)
                gb = (N * K // 2 + N * K // 16) / 1e9
                print(f'  gemm {nm:5s} {N}x{K} T={T:3d}: decode {timing[f"{nm}:{T}:1"]:7.1f} us, best {best[0]:7.1f} us '
                      f'(variant {best[1]}, {gb / (best[0] * 1e-6):.2f} TB/s)', flush=True)
                table[f'{nm}:{model.nt_bucket(T)}'] = best[1]
                rows.append(dict(name=f'gemm {nm} T={T} decode vs best', old_us=timing[f'{nm}:{T}:1'],
                                 new_us=round(best[0], 1), variant=best[1]))
            del w, sc
            torch.cuda.empty_cache()
        with open(variants_path, 'w') as f:
            json.dump(dict(variants=table, timing_us=timing, at=time.strftime('%Y-%m-%d %H:%M'),
                           note='drafter r2: tests/gpu_kernels.py --bench-drafter (model.DRAFTER_GEMMS + dlm)'), f,
                      indent=1)
        print(f'  drafter GEMM variants -> {os.path.relpath(variants_path, ROOT)}: {table}', flush=True)

        def ab(name, old, new, flush=False):
            t0, t1 = bn.us(old, flush), bn.us(new, flush)
            rows.append(dict(name=name, old_us=round(t0, 2), new_us=round(t1, 2)))
            print(f'  {name:56s} old {t0:8.2f} us   new {t1:8.2f} us   x{t0 / max(t1, 1e-9):.2f}', flush=True)

        H, V = 6656, 202048
        for A in (1, 4):
            n16, n15 = 16 * A, 15 * A
            lg = torch.randn(n15, V, device=dev)
            v, ii = torch.empty(n15, 16, device=dev), torch.empty(n15, 16, dtype=torch.int64, device=dev)
            scr = torch.empty(n15 * 64 * 2 * 16, device=dev)

            def tk(on):
                def f():
                    with env(MG_DR2_TOPK=on):
                        ops.topk_rows(lg, 16, v, ii, scr)
                return f
            ab(f'dr2: top-16 A={A}', tk(0), tk(1))
            S = torch.randn(A, 15, 16, 16, device=dev)
            cand = torch.randint(0, V, (A, 15, 16), device=dev)
            sd, st = torch.arange(A, device=dev), torch.arange(A, device=dev) + 7
            tp = torch.full((A,), 0.7, device=dev)
            outs = [torch.empty(A, 15, dtype=torch.int64, device=dev), torch.empty(A, 15, device=dev),
                    torch.empty(A, 15, 16, 16, device=dev)]
            jj = torch.arange(15, device=dev)
            ab(f'dr2: walk A={A} (T 0.7, tree Z)', lambda: kref.drafter_walk(S, cand, sd, st, tp, jj, *outs),
               lambda: ops.drafter_walk(S, cand, sd, st, tp, *outs))
            X, res = torch.randn(n16, H, device=dev), torch.randn(n16, H, device=dev)
            G = torch.ones(H, device=dev)
            h, hf = torch.empty(n16, H, dtype=BF, device=dev), torch.empty(n16, H, device=dev)

            def rn_old():
                res.add_(X)
                ops.prenorm(res, G, 1e-5, 1, h, None, None, None)
                hf.copy_(h)
            ab(f'dr2: residual add + norm + fp32 copy A={A}', rn_old,
               lambda: ops.drafter_resnorm(X, res, G, 1e-5, 0, h, hf))
            qkv = torch.randn(n16, 48 * 128, device=dev)
            qn = torch.ones(128, device=dev)
            inv = 1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32, device=dev) / 128)
            bp = torch.arange(n16, dtype=torch.int32, device=dev) + 4000
            qa, ka, va = (torch.zeros(17 * A, hh, 128, dtype=BF, device=dev) for hh in (32, 8, 8))
            qb, kb, vb = (torch.zeros(n16, hh, 128, dtype=BF, device=dev) for hh in (32, 8, 8))

            def qp_old():
                ops.head_norm_rope(qkv.view(n16, 48, 128)[:, :32], qn, 1e-5, inv, bp, qb, None, None, 0, 0, None)
                ops.head_norm_rope(qkv.view(n16, 48, 128)[:, 32:40], qn, 1e-5, inv, bp, kb, None, None, 0, 0, None)
                ops.head_norm_rope(qkv.view(n16, 48, 128)[:, 40:], None, 1e-5, None, bp, vb, None, None, 0, 0, None)
                for d_, s_ in ((qa, qb), (ka, kb), (va, vb)):
                    d_.view(A, 17, -1)[:, 1:].copy_(s_.view(A, 16, -1))
            ab(f'dr2: q|k|v epilogue A={A}', qp_old,
               lambda: ops.drafter_qkv_post(qkv, qn, qn, 1e-5, inv, bp, 32, 8, qa, ka, va))
            Y, PR, BS = torch.randn(n16, H, device=dev), torch.randn(n16, 2, 2, H // 16, device=dev), torch.randn(
                2, 2, H, device=dev)
            a32, abf = torch.empty(n16, H, device=dev), torch.empty(n16, H, dtype=BF, device=dev)

            def cv_old():
                ops.drafter_conv(Y, PR[:, 0], BS[0], a32)
                abf.copy_(a32)
            ab(f'dr2: conv + bf16 copy A={A}', cv_old, lambda: ops.drafter_conv(Y, PR[:, 0], BS[0], None, abf))
            g = gen(33)
            anchors = [(5000 + 100 * j, 5000 + 100 * j - 2047) for j in range(A)]
            at = _dr2_attn_inputs(g, anchors)
            at = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in at.items()}  # (no H2D in a capture)

            def att(on):
                def f():
                    with env(MG_DR2_ATTN=on):
                        _dr2_attention(ops, at, dev, me)
                return f
            ab(f'dr2: drafter attention + combine A={A} (anchor row skipped)', att(0), att(1))
        # spec r6: the multi-CTA sampler vs sampler_kernel (no logprobs), greedy / T = 1 top-p 0.95, 1 / 16 / 32 rows
        V = 202048
        for n in (1, 16, 32):
            for nm, tv, tpv in (('greedy', 0.0, 1.0), ('T=1 top_p 0.95', 1.0, 0.95)):
                L = torch.randn(n, V, device=dev) * 3
                f32 = lambda v: torch.full((n,), v, device=dev)  # noqa: E731
                sa = [f32(tv), f32(tpv), torch.zeros(n, dtype=torch.int32, device=dev), f32(0.0), f32(1.0), f32(0.0),
                      f32(0.0), torch.arange(n, device=dev), torch.arange(n, device=dev), None, None, None, None, None,
                      None]
                tok = torch.empty(n, dtype=torch.int32, device=dev)
                ws = torch.empty(n * 16384, dtype=U8, device=dev)
                mode = 0 if tv == 0 else 7
                ab(f'r6: sampler {nm} rows={n}', lambda: ops.sample(L, *sa, tok, None, None, None, None),
                   lambda: ops.sample(L, *sa, tok, None, None, None, None, ws, mode))
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, variants=table, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f,
                  indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {os.path.relpath(out_path, ROOT)}')
    return 1 if bad else 0


BENCH_DECODE_OUT = os.path.join(ROOT, 'data', 'gpu_bench_decode.json')


def bench_decode(dev, out_path=BENCH_DECODE_OUT):
    """--bench-decode (decode r4): round 3 vs the r4 defaults (warp-specialized q|k|v|gate / o GEMMs, combine early
    release) per GEMM alone, per edge, per whole layer; r4 with the deep o prefetch / combine release 1 / the WS
    kernel off; plus 3 layers r4 graph == every switch off eager, bit for bit. -> data/gpu_bench_decode.json"""
    import json

    import musegine_ext as me

    ops, bn, rows, checks = me.ops, Bench(dev), [], []

    def ab(name, fn, flush=True, pairs=((R3, R4),)):
        for old, new in pairs:
            with env(**old):
                t0 = bn.us(fn, flush)
            with env(**new):
                t1 = bn.us(fn, flush)
            rows.append(dict(name=name, old_us=round(t0, 2), new_us=round(t1, 2)))
            print(f'  {name:56s} old {t0:8.2f} us   new {t1:8.2f} us   x{t0 / max(t1, 1e-9):.2f}', flush=True)

    torch.manual_seed(0)
    with torch.no_grad():
        S1, S4 = Layer(dev, ops, 1, False, 5000), Layer(dev, ops, 4, False, 5000)
        G1 = Layer(dev, ops, 1, True, 131072)
        for nm in ('qkvg', 'o'):
            ab(f'r4: gemm {nm} T=1 (alone)', lambda nm=nm: S1.gemm(nm))
            ab(f'r4: gemm {nm} T=4 (alone)', lambda nm=nm: S4.gemm(nm))
        edges = (('pair post_mlp -> gemm qkvg', lambda: (S1.post('mlp'), S1.gemm('qkvg'))),
                 ('pair attention -> gemm o', lambda: (S1.attention(), S1.gemm('o'))),
                 ('qkvg_post -> attention -> gemm o', lambda: (S1.qkvg_post(), S1.attention(), S1.gemm('o'))))
        for nm, fn in edges:
            ab(f'r4: {nm}', fn)
        for nm, fn in (('layer sliding B=1', S1.run), ('layer sliding B=4', S4.run),
                       ('layer global ctx 131072 B=1', G1.run)):
            ab(f'r4: {nm}', fn, flush=False)
        for nm, fn in edges[1:] + (('layer sliding B=1', S1.run),):
            fl = not nm.startswith('layer')
            ab(f'r4: {nm}, deep 16 MB vs 8', fn, flush=fl, pairs=((R4, dict(R4, MG_L2_PF_DEEP_MB=16)),))
            ab(f'r4: {nm}, comb release 1 vs 2', fn, flush=fl, pairs=((dict(R4, MG_PDL_EARLY_COMB=1), R4),))
            ab(f'r4: {nm}, ws off vs on', fn, flush=fl, pairs=((dict(R4, MG_GEMM_WS=0), R4),))
        for nm, glob, ctx in (('sliding', False, 5000), ('global 128k', True, 131072)):
            L = Layer(dev, ops, 1, glob, ctx)
            with env(**OLD):
                L.reset()
                for _ in range(3):
                    L.run()
                want = L.b['x'].clone()
            with env(**R4):
                L.reset()
                L.run()  # warm
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, capture_error_mode='thread_local'):
                    L.run()
                L.reset()
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize()
            checks.append(exact(f'r4: layer {nm} x3: r4 graph == old eager', L.b['x'], want))
            del L, gr
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {out_path}')
    return 1 if bad else 0


BENCH_DECODE5_OUT = os.path.join(ROOT, 'data', 'gpu_bench_decode5.json')


def bench_decode5(dev, out_path=BENCH_DECODE5_OUT):
    """--bench-decode5 (decode r5, glue fusion): the r4 defaults (R4D) vs r5 (R5) per fused edge (L2 cold), per whole
    layer (graph, L2 warm as in a step), each r5 switch off alone at layer level; plus layers r5 graph x3 == every
    switch off eager x3, bit for bit. -> data/gpu_bench_decode5.json"""
    import json

    import musegine_ext as me

    ops, bn, rows, checks = me.ops, Bench(dev), [], []

    def ab(name, fn, flush=True, pairs=((R4D, R5),)):
        for old, new in pairs:
            with env(**old):
                t0 = bn.us(fn, flush)
            with env(**new):
                t1 = bn.us(fn, flush)
            rows.append(dict(name=name, old_us=round(t0, 2), new_us=round(t1, 2)))
            print(f'  {name:60s} old {t0:8.2f} us   new {t1:8.2f} us   x{t0 / max(t1, 1e-9):.2f}', flush=True)

    torch.manual_seed(0)
    with torch.no_grad():
        S1, S4 = Layer(dev, ops, 1, False, 5000), Layer(dev, ops, 4, False, 5000)
        G1s, G1 = Layer(dev, ops, 1, True, 3000), Layer(dev, ops, 1, True, 131072)
        for nm, fn in (('qkvg(+post) T=1 sliding', S1.qkvg), ('qkvg(+post) T=4 sliding', S4.qkvg),
                       ('qkvg(+post) T=1 global', G1s.qkvg),
                       ('pair post_mlp -> qkvg(+post)', lambda: (S1.post('mlp'), S1.qkvg())),
                       ('qkvg(+post) -> attention sliding', lambda: (S1.qkvg(), S1.attention())),
                       ('attention sliding (+combine) -> gemm o', lambda: (S1.attention(), S1.gemm('o'))),
                       ('attention global ctx 3000 (+combine) -> gemm o', lambda: (G1s.attention(), G1s.gemm('o'))),
                       ('attention global ctx 128k (+combine) -> gemm o', lambda: (G1.attention(), G1.gemm('o'))),
                       ('attention sliding B=4 (+combine) -> gemm o', lambda: (S4.attention(), S4.gemm('o'))),
                       ('post_attn alone T=1', lambda: S1.post('attn')),
                       ('pair gemm o -> post_attn', lambda: (S1.gemm('o'), S1.post('attn'))),
                       ('pair post_attn -> gemm gu', lambda: (S1.post('attn'), S1.gemm('gu'))),
                       ('o -> post_attn -> gu', lambda: (S1.gemm('o'), S1.post('attn'), S1.gemm('gu'))),
                       ('post_attn alone T=4', lambda: S4.post('attn'))):
            ab(f'r5: {nm}', fn)
        layers = (('layer sliding B=1', S1.run), ('layer sliding B=4', S4.run), ('layer global ctx 3000 B=1', G1s.run),
                  ('layer global ctx 131072 B=1', G1.run))
        for nm, fn in layers:
            ab(f'r5: {nm}', fn, flush=False)
        for nm, fn in layers[:1] + layers[2:3]:
            for k in R5_OFF:
                ab(f'r5: {nm}, {k}=0 vs r5', fn, flush=False, pairs=((dict(R5, **{k: 0}), R5),))
        del S4, G1s
        torch.cuda.empty_cache()
        for nm, glob, ctx in (('sliding', False, 5000), ('global ctx 3000', True, 3000), ('global 128k', True, 131072)):
            L = Layer(dev, ops, 1, glob, ctx)
            with env(**OLD):
                L.reset()
                for _ in range(3):
                    L.run()
                want = L.b['x'].clone()
            with env(**R5):
                L.reset()
                L.run()  # warm
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, capture_error_mode='thread_local'):
                    L.run()
                L.reset()
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize()
            checks.append(exact(f'r5: layer {nm} x3: r5 graph == old eager', L.b['x'], want))
            print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
            del L, gr
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {out_path}')
    return 1 if bad else 0


BENCH_DECODE6_OUT = os.path.join(ROOT, 'data', 'gpu_bench_decode6.json')
# decode r6 configs (each on top of the current defaults): MG_XPF 0 = before r6; 1 = pre-wait links (default);
# 2 = + tail links; ws = the warp-specialized W4A16 kernel (chain-free once o / q|k|v|gate sit in L2)
D6 = dict(off=dict(MG_XPF=0), x1=dict(MG_XPF=1), x1ws=dict(MG_XPF=1, MG_GEMM_WS=1), x2=dict(MG_XPF=2),
          x2ws=dict(MG_XPF=2, MG_GEMM_WS=1), x2ws_h0=dict(MG_XPF=2, MG_GEMM_WS=1, MG_XPF_HINT=0),
          x2ws_gu24=dict(MG_XPF=2, MG_GEMM_WS=1, MG_XPF_GU_MB=24))
D6_BYTES = {'qkvg': 8704 * 6656 * 9 // 16, 'o': 6656 * 4096 * 9 // 16, 'gu': 39936 * 6656 * 9 // 16,
            'down': 6656 * 19968 * 9 // 16}  # codes + e4m3 scales


def xpf_chain(ops, Ls):
    """model.Cuda._xpf_links over bench layers (the last down feeds the first q|k|v|gate: the chain repeats)."""
    H, F = 6656, 19968
    ops.xpf_clear()
    for i, L in enumerate(Ls):
        q = Ls[(i + 1) % len(Ls)].w['qkvg']
        mb = lambda k, v: int(os.environ.get(k, v))  # noqa: E731  (read at link time: re-link per config)
        ops.xpf_link(L.w['o'][0], L.w['gu'][0], L.w['gu'][1], H, 1, mb('MG_XPF_GU_MB', 12), 0, mb('MG_XPF_O_MB', 16))
        ops.xpf_link(L.w['gu'][0], L.w['down'][0], L.w['down'][1], F, 1, mb('MG_XPF_DOWN_MB', 8), 1, 0)
        ops.xpf_link(L.w['down'][0], q[0], q[1], H, 0, mb('MG_XPF_QKVG_MB', 32), 1, 0)


BENCH_SKINNY_OUT = os.path.join(ROOT, 'data', 'gpu_bench_skinny.json')


def bench_skinny(dev, out_path=BENCH_SKINNY_OUT):
    """--bench-skinny (spec r8): each decode GEMM of the real shapes alone (L2 cold) at T = 1 / 16 / 32 / 48 / 64 rows,
    old kernels (MG_SKINNY=0) vs the skinny ones (default; W4A16 also per forced token-group count MG_SKINNY_G), us
    and TB/s of the weight bytes, and the outputs new == old bit for bit on random activations. ->
    data/gpu_bench_skinny.json"""
    import json

    import musegine_ext as me

    ops, bn, rows, checks = me.ops, Bench(dev), [], []
    H = 6656
    nbytes = dict(D6_BYTES, lm_head=202048 * H * 9 // 16)

    def t(name, fn, cfg, nb):
        with env(**cfg):
            us = bn.us(fn, True)
        rows.append(dict(name=name, us=round(us, 2), tbs=round(nb / us / 1e6, 3)))
        print(f'  {name:60s} {us:9.2f} us  {nb / us / 1e6:5.2f} TB/s', flush=True)
        return us

    torch.manual_seed(0)
    with torch.no_grad():
        lm = _rand_w(dev, 202048, H, False, ops=ops)
        for T in (1, 16, 32, 48, 64):
            S = Layer(dev, ops, T, False, 5000)
            g = torch.Generator(device='cpu').manual_seed(T)
            for k, v in S.b.items():  # random activations for the bit checks (codes, e4m3 scales in range, gs > 0)
                if v.dtype == U8:
                    v.copy_(torch.randint(0x10 if k in ('as_', 'ds') else 0, 0x40 if k in ('as_', 'ds') else 256,
                                          v.shape, generator=g, dtype=torch.uint8))
                elif k in ('gs', 'dg'):
                    v.fill_(0.5)
                elif v.dtype == BF:
                    v.copy_(torch.randn(v.shape, generator=g).to(BF))
            lgo = torch.empty(T, 202048, device=dev)
            fns = dict(qkvg=lambda: S.gemm('qkvg'), o=lambda: S.gemm('o'), gu=lambda: S.gemm('gu'),
                       down=lambda: S.gemm('down'),
                       lm_head=lambda: ops.gemm_w4a16(lm[0], lm[1], S.b['h'], 0.01, 20.0, me.EPI_SOFTCAP, None, lgo,
                                                      me.GEMM_DECODE))
            outk = dict(qkvg='acc', o='y', gu='m', down='y')
            for nm, fn in fns.items():
                res = {}
                cfgs = [('old', dict(MG_SKINNY=0)), ('new', {})]
                if T > 16 and nm in ('qkvg', 'o', 'lm_head'):
                    cfgs += [(f'new G={G}', dict(MG_SKINNY_G=G)) for G in (1, 2, 4, 8) if 8 * G <= T * 2]
                for cn, cfg in cfgs:
                    us = t(f'r8: {nm} T={T} {cn}', fn, cfg, nbytes[nm])
                    with env(**cfg):
                        fn()
                    torch.cuda.synchronize()
                    res[cn] = ((lgo if nm == 'lm_head' else S.b[outk[nm]]).clone(), us)
                for cn, (o_, _) in res.items():
                    if cn != 'old':
                        ok = torch.equal(o_, res['old'][0])
                        checks.append((f'r8: {nm} T={T} {cn} == old', ok))
                        if not ok:
                            print(f'  MISMATCH r8: {nm} T={T} {cn} != old', flush=True)
                if T > 1:
                    print(f'  r8: {nm} T={T}: old {res["old"][1]:.1f} us -> new {res["new"][1]:.1f} us '
                          f'(x{res["old"][1] / res["new"][1]:.2f})', flush=True)
            del S
    bad = [n for n, ok in checks if not ok]
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(name=n, ok=ok) for n, ok in checks]), f, indent=1)
    print(f'{"ALL PASS" if not bad else f"{len(bad)} FAILED: {bad}"} -> {os.path.relpath(out_path, ROOT)}')
    return 1 if bad else 0


def bench_decode6(dev, out_path=BENCH_DECODE6_OUT):
    """--bench-decode6 (decode r6): per decode GEMM alone (L2 cold) us and TB/s of its weight bytes, down / gate|up
    CTA-shape x prefetch-depth rows; the edit's cost (post kernels and a layer with / without it); the o -> gate|up
    edge and a 4-layer chain (distinct weights, the chain's graph repeated: weights stream as in a step) for every
    D6 config; plus the chain under x2ws (graph) == MG_XPF=0 eager, bit for bit. -> data/gpu_bench_decode6.json"""
    import json

    import musegine_ext as me

    ops, bn, rows, checks = me.ops, Bench(dev), [], []

    def t(name, fn, flush=True, cfg=None, nbytes=None):
        with env(**(cfg or {})):
            us = bn.us(fn, flush)
        tb = f'  {nbytes / us / 1e6:5.2f} TB/s' if nbytes else ''
        rows.append(dict(name=name, us=round(us, 2), tbs=round(nbytes / us / 1e6, 3) if nbytes else None))
        print(f'  {name:64s} {us:9.2f} us{tb}', flush=True)
        return us

    torch.manual_seed(0)
    with torch.no_grad():
        Ls = [Layer(dev, ops, 1, False, 5000) for _ in range(4)]
        L4 = [Layer(dev, ops, 4, False, 5000) for _ in range(2)]
        S1, S4 = Ls[0], L4[0]
        ops.xpf_clear()
        for nm in ('qkvg', 'o', 'gu', 'down'):  # (Layer.gemm: the engine's variant bits)
            for T, S in ((1, S1), (4, S4)):
                t(f'r6: gemm {nm} T={T} alone', lambda S=S, nm=nm: S.gemm(nm), nbytes=D6_BYTES[nm])
        b = S1.b
        for T, S in ((1, S1), (16, None)):
            if S is None:
                S = Layer(dev, ops, 16, False, 5000)
            b = S.b
            for warps, pf in ((1, 0), (2, 0), (1, 64), (2, 64)):  # cfg 1 = 2 warps, 2 = 4 warps; 64 = PF 4
                var = me.GEMM_DECODE | (warps << 4) | pf
                t(f'r6: gemm down T={T} {2 * warps} warps PF {4 if pf else 8}',
                  lambda S=S, b=b, var=var: ops.gemm_w4a4(S.w['down'][0], S.w['down'][1], b['dc'], b['ds'], b['dg'],
                                                          0.01, me.EPI_PLAIN, b['y'], None, var),
                  nbytes=D6_BYTES['down'])
            for pf in (0, 64):
                var = me.GEMM_DECODE | pf
                t(f'r6: gemm gu T={T} PF {4 if pf else 8}',
                  lambda S=S, b=b, var=var: ops.gemm_w4a4(S.w['gu'][0], S.w['gu'][1], b['a'], b['as_'], b['gs'], 0.01,
                                                          me.EPI_SWIGLU, b['m'], b['amax'], var),
                  nbytes=D6_BYTES['gu'])
        # the edit: post kernels with v / without (timing only: without it is another model)
        for which in ('attn', 'mlp'):
            t(f'r6: post_{which} T=1 edit on', lambda w=which: S1.post(w))
            v0 = S1.v
            S1.v = None
            t(f'r6: post_{which} T=1 edit off', lambda w=which: S1.post(w))
            S1.v = v0
        t('r6: layer sliding B=1 edit on', S1.run, flush=False)
        v0, S1.v = S1.v, None
        t('r6: layer sliding B=1 edit off', S1.run, flush=False)
        S1.v = v0
        # the o -> gate|up edge and the chains, per config (links re-made per config: their MB env is read at link time)
        edge = lambda: (S1.attention(), S1.gemm('o'), S1.post('attn'), S1.gemm('gu'))  # noqa: E731
        chain1 = lambda: [L.run() for L in Ls]  # noqa: E731
        chain4 = lambda: [L.run() for L in L4]  # noqa: E731
        res = {}
        for cn, cfg in D6.items():
            with env(**cfg):
                xpf_chain(ops, Ls)
            res[cn] = (t(f'r6: attention -> o -> post_attn -> gu [{cn}]', edge, cfg=cfg),
                       t(f'r6: 4 layers B=1 [{cn}] (us / layer = /4)', chain1, flush=False, cfg=cfg) / 4)
            with env(**cfg):
                xpf_chain(ops, L4)
            t(f'r6: 2 layers B=4 [{cn}] (us / layer = /2)', chain4, flush=False, cfg=cfg)
        base = res['off'][1]
        for cn, (_, per) in res.items():
            print(f'  r6: layer B=1 {cn:10s} {per:8.2f} us  x{base / per:.3f}  (step ~{52 * per / 1e3 + 0.5:.2f} ms)')
        # bits: the 4-layer chain under x2ws (graph, links) == MG_XPF=0 eager
        for L in Ls:
            L.reset()
        with env(MG_XPF=0, MG_GEMM_WS=0):
            ops.xpf_clear()
            chain1()
            want = [L.b['x'].clone() for L in Ls]
        with env(**D6['x2ws']):
            xpf_chain(ops, Ls)
            for L in Ls:
                L.reset()
            chain1()  # warm
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, capture_error_mode='thread_local'):
                chain1()
            for L in Ls:
                L.reset()
            gr.replay()
            torch.cuda.synchronize()
        for i, L in enumerate(Ls):
            checks.append(exact(f'r6: chain layer {i}: x2ws graph == xpf off eager', L.b['x'], want[i]))
            print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
        ops.xpf_clear()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {out_path}')
    return 1 if bad else 0


BENCH_DATTN_OUT = os.path.join(ROOT, 'data', 'gpu_bench_dattn.json')


def bench_dattn(dev, out_path=BENCH_DATTN_OUT):
    """--bench-dattn (decode attn r6): global decode attention (+ combine) per layer, old (MG_ATTN_COOP=3: coop /
    coop2 by data/attn_variants.json), r6 (4: the persistent split-unit kernel, default body) and new (its decode attn
    r14 body, MG_ATTN_COOP3_R14=1), L2 cold, at 128k / 512k / 1M x
    B = 1 / 2 / 4 (+ short B = 1 points and the engine's 13-layer page layout at 128k / 1M B = 1), each with new ==
    old (and == coop) bit for bit. -> data/gpu_bench_dattn.json"""
    import json

    import musegine_ext as me

    ops, bn, rows, checks = me.ops, Bench(dev), [], []
    old, new = dict(R3), dict(R3, MG_ATTN_COOP=4, MG_ATTN_COOP3_R14=1)
    pts = [(B, c, 1) for c in (131072, 524288, (1 << 20) - 64) for B in (1, 2, 4)]
    pts += [(1, 8192, 1), (1, 32768, 1), (1, 131072, 13), (1, (1 << 20) - 64, 13)]
    pts += [(1, 131072, -13), (1, (1 << 20) - 64, -13)]  # (-13: the same pool layer-major, decode attn r7)
    torch.manual_seed(0)
    with torch.no_grad():
        for B, ctx, gl in pts:
            L = Layer(dev, ops, B, True, ctx, gl=abs(gl), lm=gl < 0)
            L.b['q'].copy_((torch.randn_like(L.b['q'], dtype=torch.float32) * 2).to(BF))
            outs = {}
            r6 = dict(R3, MG_ATTN_COOP=4, MG_ATTN_COOP3_B2=0)  # (coop3's default r6 body; new = decode attn r14's)
            for nm, kv in (('coop', dict(R3, MG_ATTN_COOP=1)), ('old', old), ('r6', r6), ('new', new)):
                with env(**kv):
                    L.b['att'].zero_()
                    L.attention()
                    outs[nm] = L.b['att'].clone()
            name = f'global decode attn ctx {ctx} B={B}' + (f' (Gl {gl})' if gl > 1 else ' (Gl 13 layer-major)' if gl < 0 else '')
            for nm in ('old', 'r6', 'new'):
                checks.append(exact(f'{name}: {nm} == coop', outs[nm], outs['coop']))
                print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
            with env(**old):
                t0 = bn.us(L.attention)
            with env(**r6):
                t6 = bn.us(L.attention)
            with env(**new):
                t1 = bn.us(L.attention)
            gb = B * ctx * NKV * 144 / 1e9  # NVFP4 K + V codes and scales a layer reads
            print(f'  {name:48s} r14 vs r6 body: {t6:8.2f} -> {t1:8.2f} us x{t6 / max(t1, 1e-9):.2f} '
                  f'({gb / (t6 * 1e-6) / 1e3:.2f} -> {gb / (t1 * 1e-6) / 1e3:.2f} TB/s)', flush=True)
            rows.append(dict(name=name, B=B, ctx=ctx, gl=gl, old_us=round(t0, 2), r6_us=round(t6, 2), new_us=round(t1, 2),
                             old_tbs=round(gb / (t0 * 1e-6) / 1e3, 3), new_tbs=round(gb / (t1 * 1e-6) / 1e3, 3)))
            print(f'  {name:48s} old {t0:8.2f} us   new {t1:8.2f} us   x{t0 / max(t1, 1e-9):.2f}   '
                  f'({gb / (t0 * 1e-6) / 1e3:.2f} -> {gb / (t1 * 1e-6) / 1e3:.2f} TB/s; 13 layers {13 * t0 / 1e3:.2f} '
                  f'-> {13 * t1 / 1e3:.2f} ms)', flush=True)
            del L
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {out_path}')
    return 1 if bad else 0


def bench(dev, out_path=BENCH_OUT):
    """--bench: old (every perf round 1 switch off) vs new, per op, per glue -> GEMM pair, per whole layer; plus
    the layer's output new (graph) == old (eager) bit for bit. -> data/gpu_bench.json"""
    import json

    import musegine_ext as me

    ops = me.ops
    bn = Bench(dev)
    rows, checks = [], []

    def ab(name, fn, flush=True, pairs=((OLD, NEW),)):
        for old, new in pairs:
            with env(**old):
                t0 = bn.us(fn, flush)
            with env(**new):
                t1 = bn.us(fn, flush)
            rows.append(dict(name=name, old_us=round(t0, 2), new_us=round(t1, 2)))
            ab.last = (t0, t1)
            print(f'  {name:48s} old {t0:8.2f} us   new {t1:8.2f} us   x{t0 / max(t1, 1e-9):.2f}', flush=True)

    ab.rows = rows

    torch.manual_seed(0)
    with torch.no_grad():
        S1 = Layer(dev, ops, 1, False, 5000)
        for nm, fn in (('glue post_attn (+act quant) T=1', lambda: S1.post('attn')),
                       ('glue post_mlp (+next prenorm) T=1', lambda: S1.post('mlp')),
                       ('glue down_act_quant T=1', S1.daq), ('glue qkvg_post sliding T=1', S1.qkvg_post)):
            ab(nm, fn)
        for nm in ('qkvg', 'o', 'gu', 'down'):
            ab(f'gemm {nm} T=1 (alone)', lambda nm=nm: S1.gemm(nm))
        ab('pair post_mlp -> gemm qkvg', lambda: (S1.post('mlp'), S1.gemm('qkvg')))
        ab('pair attention -> gemm o', lambda: (S1.attention(), S1.gemm('o')))
        ab('pair post_attn -> gemm gu', lambda: (S1.post('attn'), S1.gemm('gu')))
        ab('pair down_act_quant -> gemm down', lambda: (S1.daq(), S1.gemm('down')))
        for B in (1, 4):
            L = S1 if B == 1 else Layer(dev, ops, 4, False, 5000)
            ab(f'attn sliding decode B={B} (+combine)', L.attention)
            ab(f'layer sliding B={B} (9 launches)', L.run, flush=False)
            del L
        for ctx, Bs in ((512, (1, 4)), (131072, (1, 4)), ((1 << 20) - 64, (1, 4))):
            for B in Bs:
                G1 = Layer(dev, ops, B, True, ctx)
                ab(f'attn global decode ctx {ctx} B={B} (+combine)', G1.attention)
                if B == 1 and ctx in (512, 131072):
                    ab(f'layer global ctx {ctx} B=1', G1.run, flush=False)
                del G1
                torch.cuda.empty_cache()
        bench2(bn, ab, dev, ops, checks)
        bench3(bn, ab, dev, ops, checks)
        # bits: 3 layers, the round 3 defaults (graph replay) == every switch off (eager)
        for nm, glob, ctx in (('sliding', False, 5000), ('global 128k', True, 131072)):
            L = Layer(dev, ops, 1, glob, ctx)
            with env(**OLD):
                L.reset()
                for _ in range(3):
                    L.run()
                want = L.b['x'].clone()
            with env(**R3):
                L.reset()
                L.run()  # warm
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, capture_error_mode='thread_local'):
                    L.run()
                L.reset()
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize()
            checks.append(exact(f'layer {nm} x3: new graph == old eager', L.b['x'], want))
            checks.append((f'layer {nm} output finite', bool(torch.isfinite(want).all()), 'finite?'))
            print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
            del L, gr
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {out_path}')
    return 1 if bad else 0


BENCH_FP8_OUT = os.path.join(ROOT, 'data', 'gpu_bench_fp8.json')


def bench_fp8(dev, out_path=BENCH_FP8_OUT):
    """--bench-fp8: one global layer's prefill attention for a 2,040-row chunk (the engine's MG_CHUNK) at context 0 /
    32k / 128k / 256k: bf16 (MG_ATTN_FP8=0) vs fp8 mode 1 (QK^T + P V) vs mode 2 (P V), us per chunk and achieved
    TFLOPS; plus, at each shape, fp8 output finite and the flag off == the default bits. -> data/gpu_bench_fp8.json"""
    import json

    import musegine_ext as me

    ops, bn = me.ops, Bench(dev)
    rows, checks = [], []
    torch.manual_seed(0)
    with torch.no_grad():
        for ctx in (0, 32768, 131072, 262144):
            P = Prefill(dev, ops, ctx, 2040, True)
            t = {}
            for mode in (0, 1, 2):
                with env(**R3, MG_ATTN_FP8=mode):
                    t[mode] = bn.us(P.run, False, reps=2 if ctx >= 131072 else 10)
            tf = P.tflop()
            r = dict(name=f'fp8: prefill attn global 2040 rows at {ctx}', bf16_us=round(t[0], 1), fp8_us=round(t[1], 1),
                     pv8_us=round(t[2], 1), bf16_tflops=round(tf / (t[0] * 1e-6)), fp8_tflops=round(tf / (t[1] * 1e-6)),
                     pv8_tflops=round(tf / (t[2] * 1e-6)), fp8_x=round(t[0] / t[1], 3), pv8_x=round(t[0] / t[2], 3))
            rows.append(r)
            print(f"  {r['name']:44s} bf16 {t[0]:9.1f} us ({r['bf16_tflops']} TF)  fp8 {t[1]:9.1f} "
                  f"({r['fp8_tflops']} TF, x{r['fp8_x']})  pv8 {t[2]:9.1f} ({r['pv8_tflops']} TF, x{r['pv8_x']})",
                  flush=True)
            with env(**R3):
                P.run()
                want = P.out.clone()
            with env(**R3, MG_ATTN_FP8=0):
                P.out.zero_()
                P.run()
            checks.append(exact(f'ctx {ctx}: MG_ATTN_FP8=0 == default', P.out, want))
            with env(**R3, MG_ATTN_FP8=1):
                P.out.zero_()
                P.run()
            checks.append((f'ctx {ctx}: fp8 output finite', bool(torch.isfinite(P.out.float()).all()), 'finite?'))
            for c in checks[-2:]:
                print(f'  [{"PASS" if c[1] else "FAIL"}] {c[0]}: {c[2]}', flush=True)
            del P
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {os.path.relpath(out_path, ROOT)}')
    return 1 if bad else 0


BENCH_COLD_OUT = os.path.join(ROOT, 'data', 'gpu_bench_cold.json')
BENCH_KSPLIT_OUT = os.path.join(ROOT, 'data', 'gpu_bench_ksplit.json')


def bench_ksplit(dev, out_path=BENCH_KSPLIT_OUT):
    """--bench-ksplit (r12 / r12b): one global layer's fp8 prefill attention (MG_ATTN_FP8=1), rows x context, old
    (MG_ATTN_KSPLIT=0) vs new (the key split where gp_splits picks it) vs new256 (MG_KSPLIT_MB=256: 512-1,512-row
    calls may split too), eager, the configs interleaved over 3 rounds (median: window r12 timed old then new and
    read a 2-4% 'regression' on 2,040-row chunks, whose launches are identical), each == old bit for bit; variant
    10 (prod) everywhere, 3 (code default) at 128k / 512k. -> data/gpu_bench_ksplit.json"""
    import json

    import musegine_ext as me

    ops, rows, checks = me.ops, [], []
    torch.manual_seed(0)
    cfg = {'old': dict(MG_ATTN_KSPLIT=0), 'new': dict(MG_ATTN_KSPLIT=1), 'new256': dict(MG_ATTN_KSPLIT=1, MG_KSPLIT_MB=256)}
    with torch.no_grad():
        for ctx in (32768, 131072, 262144, 524288, (1 << 20) - 2048):
            for nr in (1, 4, 64, 100, 300, 512, 1000, 1512, 2040):
                P = Prefill(dev, ops, ctx, nr, True)
                P.q.copy_((torch.randn(nr, NH, HD, device=dev) * 0.3).to(BF))  # (f16 QK^T sums stay finite)
                names = ('old', 'new', 'new256') if 512 <= nr <= 1512 else ('old', 'new')
                for x in (10, 3) if ctx in (131072, 524288) else (10,):
                    t, outs = {nm: [] for nm in names}, {}
                    for _ in range(3):
                        for nm in names:
                            with env(**R3, MG_ATTN_FP8=1, MG_ATTN_FP8X=x, **cfg[nm]):
                                t[nm].append(_eager_us(P.run, 2 if ctx >= 131072 else 5))
                    for nm in names:
                        t[nm] = sorted(t[nm])[1]
                        with env(**R3, MG_ATTN_FP8=1, MG_ATTN_FP8X=x, **cfg[nm]):
                            P.out.zero_()
                            P.run()
                            outs[nm] = P.out.clone()
                    name = f'r12: fp8x {x} prefill attn {nr} rows at {ctx}'
                    bad = ''
                    for nm in names[1:]:
                        checks.append(exact(f'{name}: {nm} == old', outs[nm], outs['old']))
                        bad += '' if checks[-1][1] else f'   {nm} BITS DIFFER: {checks[-1][2]}'
                    rows.append(dict(name=name, x=x, rows=nr, ctx=ctx, **{f'{nm}_us': round(t[nm], 1) for nm in names}))
                    print(f'  {name:48s}' + ''.join(f'  {nm} {t[nm]:9.1f} us' + (f' x{t["old"] / t[nm]:.2f}' if nm != 'old'
                                                                                else '') for nm in names)
                          + f'   (13 layers {13 * t["old"] / 1e3:.1f} -> {13 * min(t.values()) / 1e3:.1f} ms){bad}',
                          flush=True)
                del P
                torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {out_path}')
    return 1 if bad else 0

BENCH_SPARSE_OUT = os.path.join(ROOT, 'data', 'gpu_bench_sparse.json')


def bench_sparse(dev, out_path=BENCH_SPARSE_OUT):
    """--bench-sparse (sparse global attention): one global layer's attention, dense vs sparse (the selection op +
    the same kernels over virtual tables) at 128k / 512k / ~1M, budgets K = 256 / 512 / 1,024 pages (sink 1, recent
    2,048): decode (coop3, B = 1 / 4, graph replay, L2 cold) and a 2,040-row fp8x 10 prefill chunk (eager, 128-row
    units in calls of 4; + the prefill selection with 32-row sub-queries and the centre score). Random pages (the
    selection's cost, not its choices). -> data/gpu_bench_sparse.json"""
    import json

    import musegine_ext as me
    import sparse

    ops, bn, rows = me.ops, Bench(dev), []
    torch.manual_seed(0)
    budgets = (256, 512, 1024)

    def pages(npg):
        P = [torch.randint(0, 256, (npg + 1, 1, 256, NKV, m), dtype=U8, device=dev) for m in (64, 8, 64, 8)]
        for t in P[1::2]:
            t.clamp_(0x28, 0x3f)
        km = torch.zeros(npg + 1, 1, NKV, 2, HD, dtype=BF, device=dev)
        ids = torch.stack([torch.arange(1, npg + 1), torch.full((npg,), 256)], 1).to(torch.int32).to(dev)
        ops.kv_summary(P[0], P[1], ids, km)
        return P, km

    def select_args(units, nslot):
        desc, nsc = _sp_desc(units)
        return (dev_t(desc, dev), torch.zeros(nslot, NH, HD, device=dev),
                torch.zeros(nslot, NH, dtype=torch.int32, device=dev), torch.zeros(nsc, device=dev))

    with torch.no_grad():
        for ctx in (131072, 524288, (1 << 20) - 2048):
            for B in (1, 4):  # ---- decode
                npg = ctx // 256 + 1
                P, km = pages(B * npg)
                tb = torch.zeros(2 * B, npg + 8, dtype=torch.int32)
                for j in range(B):
                    tb[j, :npg] = 1 + j * npg + torch.arange(npg)
                tbl = dev_t(tb, dev)
                q = (torch.randn(B, NH, HD, device=dev) * 2).to(BF)
                gate = torch.randn(B, NH * HD, device=dev).to(BF)
                out = torch.zeros(B, NH * HD, dtype=BF, device=dev)
                J = ctx // (kref.SPLIT * me.G_GLOBAL) + 1
                po, pm = torch.zeros(B, NH, J, HD, device=dev), torch.zeros(B, NH, J, 2, device=dev)
                cta = dev_t(torch.tensor([[j, j + 1, j, j + 1] for j in range(B)], dtype=torch.int32), dev)
                rc = dev_t(torch.arange(B, dtype=torch.int32), dev)
                pos = dev_t(torch.full((B,), ctx, dtype=torch.int32), dev)
                rs = dev_t(torch.arange(B, dtype=torch.int32), dev)

                def att(pos_, rs_):
                    ops.attention(q, gate, out, pos_, rs_, cta, NKV, SCALE, 0, me.G_GLOBAL, me.ATTN_GLOBAL, P[0], P[1],
                                  P[2], P[3], tbl, 0, None, 0, None, None, None, None, None, po, pm, rc, None,
                                  coop2_from=1)
                t_d = bn.us(lambda: att(pos, rs))
                row = dict(kind='decode', ctx=ctx, B=B, dense_us=round(t_d, 1))
                for K in budgets:
                    pl = sparse.plan(ctx, ctx, ctx, ctx, sparse.Cfg(True, 1, K, 1, 2048, 128, False))
                    if pl is None:  # (K >= the candidates: dense)
                        continue
                    desc, qv, hm, sc = select_args([(j, 1, j, pl, B + j, j) for j in range(B)], B + 1)
                    vpos = dev_t(torch.full((B,), ctx - pl.D, dtype=torch.int32), dev)
                    vrs = dev_t(torch.arange(B, 2 * B, dtype=torch.int32), dev)
                    t_sel = bn.us(lambda: ops.sparse_select(q, desc, tbl, km, 0, qv, hm, sc, 1))
                    ops.sparse_select(q, desc, tbl, km, 0, qv, hm, sc, 1)
                    t_att = bn.us(lambda: att(vpos, vrs))
                    row[f'K{K}_select_us'], row[f'K{K}_attn_us'] = round(t_sel, 1), round(t_att, 1)
                    print(f'  decode ctx {ctx:8d} B={B} K {K:5d}: dense {t_d:8.1f} us   sparse {t_sel:6.1f} select + '
                          f'{t_att:7.1f} attn = {t_sel + t_att:8.1f} us  x{t_d / (t_sel + t_att):.2f}  (13 layers '
                          f'{13 * t_d / 1e3:.2f} -> {13 * (t_sel + t_att) / 1e3:.2f} ms)', flush=True)
                rows.append(row)
                del P, km
                torch.cuda.empty_cache()
            nr = 2040  # ---- prefill chunk
            npg = (ctx + nr) // 256 + 1
            P, km = pages(npg)
            q = (torch.randn(nr, NH, HD, device=dev) * 0.3).to(BF)
            gate = torch.randn(nr, NH * HD, device=dev).to(BF)
            out = torch.zeros(nr, NH * HD, dtype=BF, device=dev)
            ws = torch.zeros(nr * NH * (HD + 2), device=dev)
            us = sparse.eager_units(ctx, nr, 128)
            tb = torch.zeros(1 + len(us), npg + 8, dtype=torch.int32)
            tb[0, :npg] = 1 + torch.arange(npg)
            tbl = dev_t(tb, dev)
            pos = torch.arange(ctx, ctx + nr, dtype=torch.int32)

            def calls(units, keys, vpos, vrs):
                vp, vr = dev_t(vpos, dev), dev_t(vrs, dev)
                cl = []
                for k in range(0, len(units), 4):
                    grp = units[k:k + 4]
                    a, b = grp[0][0], grp[-1][1]
                    cta = dev_t(torch.tensor([[t - a, min(t + 8, u1) - a, u0 - a, u1 - a] for u0, u1 in grp
                                              for t in range(u0, u1, 8)], dtype=torch.int32), dev)
                    kvs = torch.tensor([[u0 - a, keys[k + i]] for i, (u0, _) in enumerate(grp)], dtype=torch.int32)
                    cl.append((a, b, cta, kvs))

                def run():
                    for a, b, cta, kvs in cl:
                        ops.attention(q[a:b], gate[a:b], out[a:b], vp[a:b], vr[a:b], cta, NKV, SCALE, 0, me.G_GLOBAL,
                                      me.ATTN_GLOBAL, P[0], P[1], P[2], P[3], tbl, 0, None, 0, None, None, None, None,
                                      None, None, None, None, ws[:(b - a) * NH * (HD + 2)], 0, None, kvs)
                return run
            with env(**R3, MG_ATTN_FP8=1, MG_ATTN_FP8X=10):
                dense = calls([(0, nr)], [ctx + nr], pos, torch.zeros(nr, dtype=torch.int32))
                t_d = _eager_us(dense, 2)
                row = dict(kind='prefill', ctx=ctx, rows=nr, dense_us=round(t_d, 1))
                for K in budgets:
                    cf = sparse.Cfg(True, 1, K, 1, 2048, 128, False)
                    pls = [sparse.plan(ctx + a, ctx + b - 1, ctx, ctx + b - 1, cf) for a, b in us]
                    desc, qv, hm, sc = select_args([(a, b - a, 0, pl, 1 + u, u) for u, ((a, b), pl) in
                                                    enumerate(zip(us, pls))], len(us) + 1)
                    d4, qv4, hm4, sc4 = select_args([(a, b - a, 0, pl, 1 + u, 4 * u, 32, 1) for u, ((a, b), pl) in
                                                     enumerate(zip(us, pls))], 4 * len(us) + 1)
                    row[f'K{K}_select_sub32_centre_us'] = round(
                        _eager_us(lambda: ops.sparse_select(q, d4, tbl, km, 0, qv4, hm4, sc4, 0), 5), 1)
                    if all(pl is None for pl in pls):  # (K >= the candidates: dense)
                        continue
                    vpos = torch.cat([pos[a:b] - (pl.D if pl else 0) for (a, b), pl in zip(us, pls)])
                    vrs = torch.cat([torch.full((b - a,), 1 + u if pl else 0, dtype=torch.int32)
                                     for u, ((a, b), pl) in enumerate(zip(us, pls))])
                    run = calls(us, [ctx + b - (pl.D if pl else 0) for (a, b), pl in zip(us, pls)], vpos, vrs)
                    t_sel = _eager_us(lambda: ops.sparse_select(q, desc, tbl, km, 0, qv, hm, sc, 0), 5)
                    t_att = _eager_us(run, 2)
                    row[f'K{K}_select_us'], row[f'K{K}_attn_us'] = round(t_sel, 1), round(t_att, 1)
                    print(f'  prefill {nr} rows at {ctx:8d} K {K:5d}: dense {t_d / 1e3:8.2f} ms   sparse {t_sel / 1e3:6.2f} '
                          f'select + {t_att / 1e3:7.2f} attn  x{t_d / (t_sel + t_att):.2f}  (13 layers '
                          f'{13 * t_d / 1e6:.2f} -> {13 * (t_sel + t_att) / 1e6:.2f} s a chunk)', flush=True)
            rows.append(row)
            del P, km
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows), f, indent=1)
    print(f'-> {out_path}')
    return 0


def _eager_us(fn, reps):
    """us per call, eager (the fp8 v2 kernel allocates its scratch and never runs inside a graph capture)."""
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / reps


XS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)  # MG_ATTN_FP8X values --bench-cold times
XN = {1: 'v2', 2: 'v2 pipe', 3: 'pingpong', 4: 'pp ilv', 5: 'pp ilv skip', 6: 'pp bulk', 7: 'pp bulk f16qk',
      8: 'pp bulk s8qk', 9: 'pp vt lean', 10: 'pp f16qk vt', 11: 'pp vt lean defer', 12: 'pp f16qk vt defer',
      13: 'pp f16qk f16pv vt', 14: 'pp f16qk vt dr', 15: 'pp f16qk vt dr+fold', 16: 'pp f16qk vt poly cr',
      17: 'pp f16qk vt poly', 18: 'pp f16qk vt 3wg'}
NUMX = (7, 8, 10, 12, 13, 14, 15, 16, 17, 18)  # variants with their own numerics (cold prefill r7): compared to v1 by rel rms, never auto-picked
SAMEAS = {10: 7, 12: 7, 14: 7, 15: 7, 18: 7}  # (cold prefill r8 / r10 / r13: these must equal 7 bit for bit)


def bench_cold(dev, out_path=BENCH_COLD_OUT):
    """--bench-cold (cold prefill): the tensor-pipe peaks per MMA kind (the ceilings of the floor analysis), then one
    global layer's fp8 prefill attention for a 2,040-row chunk at context 0 / 32k / 128k / 256k / 512k: the first
    fp8 kernel (MG_ATTN_FP8X=0) vs v2 two-stage (1) vs v2 pipelined (2) vs v2 ping-pong (3, cold prefill r2), eager us
    and TFLOPS, each v2 output == the first kernel's bit for bit. Suggests MG_ATTN_FP8X (the fastest at >= 128k).
    -> data/gpu_bench_cold.json"""
    import json

    import musegine_ext as me

    ops = me.ops
    skip = {int(x) for x in os.environ.get('MG_BENCH_FP8X_SKIP', '').split(',') if x.strip()}
    XS = tuple(x for x in globals()['XS'] if x == 0 or x not in skip)  # (window_attn8.sh: variants failing the matrix)
    rows, srows, checks, peaks = [], [], [], {}
    torch.manual_seed(0)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    with torch.no_grad():
        for kind, name in ((0, 'bf16'), (1, 'e4m3'), (2, 'nvfp4')):
            out, iters = torch.empty(nsm * 4 * 256, device=dev), 4096
            us = _eager_us(lambda out=out, kind=kind, iters=iters: ops.mma_peak(out, kind, iters), 5)
            peaks[name] = round(nsm * 4 * 8 * 8 * iters * (4096 << kind) / (us * 1e-6) / 1e12)
            print(f'  peak {name:6s} {peaks[name]} TFLOPS (mma.sync, fp32 accumulate, {nsm} SMs)', flush=True)
        out, iters = torch.empty(nsm * 4 * 256, device=dev), 4096  # cold prefill r7: e4m3 with f16 accumulate
        us = _eager_us(lambda out=out, iters=iters: ops.mma_peak(out, 7, iters), 5)
        peaks['e4m3_f16acc'] = round(nsm * 4 * 8 * 8 * iters * 8192 / (us * 1e-6) / 1e12)
        print(f"  peak e4m3   {peaks['e4m3_f16acc']} TFLOPS (mma.sync, f16 accumulate: fp8x 7's QK^T)", flush=True)
        us = _eager_us(lambda out=out, iters=iters: ops.mma_peak(out, 8, iters), 5)  # r7b: s8 -> s32 (fp8x 8)
        peaks['s8'] = round(nsm * 4 * 8 * 8 * iters * 8192 / (us * 1e-6) / 1e12)
        print(f"  peak s8     {peaks['s8']} TOPS (mma.sync, s32 accumulate: fp8x 8's QK^T)", flush=True)
        for kind, ch in ((3, 8), (4, 4), (5, 2), (6, 1)):  # cold prefill r3: one e4m3 warp per sub-partition
            out, iters = torch.empty(nsm * 128, device=dev), 4096
            us = _eager_us(lambda out=out, kind=kind, iters=iters: ops.mma_peak(out, kind, iters), 5)
            peaks[f'e4m3_1warp_{ch}ch'] = round(nsm * 4 * ch * iters * 8192 / (us * 1e-6) / 1e12)
            print(f"  peak e4m3, 1 warp / sub-partition, {ch} chains: {peaks[f'e4m3_1warp_{ch}ch']} TFLOPS", flush=True)
        for ctx in (0, 32768, 131072, 262144, 524288):
            P = Prefill(dev, ops, ctx, 2040, True)
            t, outs = {}, {}
            for x in XS:
                with env(**R3, MG_ATTN_FP8=1, MG_ATTN_FP8X=x):
                    t[x] = _eager_us(P.run, 2 if ctx >= 131072 else 10)
                    P.out.zero_()
                    P.run()
                    outs[x] = P.out.clone()
            tf = P.tflop()
            r = dict(name=f'cold: fp8 prefill attn global 2040 rows at {ctx}', fp8_us=round(t[0], 1),
                     fp8_tflops=round(tf / (t[0] * 1e-6)))
            for x in XS[1:]:
                r.update({f'x{x}_us': round(t[x], 1), f'x{x}_tflops': round(tf / (t[x] * 1e-6)),
                          f'x{x}_x': round(t[0] / t[x], 3)})
            rows.append(r)
            print(f"  {r['name']:48s} fp8 {t[0]:9.1f} us ({r['fp8_tflops']} TF)" + ''.join(
                f"  {XN[x]} {t[x]:9.1f} ({r[f'x{x}_tflops']} TF, x{r[f'x{x}_x']})" for x in XS[1:]), flush=True)
            for x in XS[1:]:
                if x in SAMEAS and SAMEAS[x] in outs:
                    checks.append(exact(f'ctx {ctx}: fp8x {x} == fp8x {SAMEAS[x]}', outs[x], outs[SAMEAS[x]]))
                elif x in NUMX:
                    a, b = outs[x].float(), outs[0].float()
                    rr = float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30))
                    checks.append((f'ctx {ctx}: fp8x {x} ~ fp8 (rel rms <= 2^-5, finite)',
                                   bool(torch.isfinite(a).all()) and rr <= 2.0**-5, f'rel rms {rr:.2e}'))
                else:
                    checks.append(exact(f'ctx {ctx}: fp8x {x} == fp8', outs[x], outs[0]))
                print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
            del P
            torch.cuda.empty_cache()
        for ctx in (0, 32768, 131072):  # cold prefill r3: sliding (bf16 ring) prefill attention, plain loads vs
            P = Prefill(dev, ops, ctx, 2040, False)  # cp.async; r11: fp8 (MG_ATTN_SLIDE8, fill + attention)
            t, outs = {}, {}
            for pf, s8 in ((0, 0), (1, 0), (1, 1)):
                with env(**R3, MG_ATTN_RING_PF=pf, MG_ATTN_SLIDE8=s8):
                    t[pf + s8] = _eager_us(P.run, 10)
                    P.out.zero_()
                    P.run()
                    outs[pf + s8] = P.out.clone()
            tf = P.tflop()
            r = dict(name=f'cold: sliding prefill attn 2040 rows at {ctx}', plain_us=round(t[0], 1),
                     pf_us=round(t[1], 1), plain_tflops=round(tf / (t[0] * 1e-6)), pf_tflops=round(tf / (t[1] * 1e-6)),
                     pf_x=round(t[0] / t[1], 3), slide8_us=round(t[2], 1), slide8_tflops=round(tf / (t[2] * 1e-6)),
                     slide8_x=round(t[1] / t[2], 3))
            srows.append(r)
            print(f"  {r['name']:48s} plain {t[0]:8.1f} us ({r['plain_tflops']} TF)  cp.async {t[1]:8.1f} "
                  f"({r['pf_tflops']} TF, x{r['pf_x']})  fp8 slide8 {t[2]:8.1f} ({r['slide8_tflops']} TF, "
                  f"x{r['slide8_x']} vs cp.async)", flush=True)
            checks.append(exact(f'sliding ctx {ctx}: ring pf == plain', outs[1], outs[0]))
            print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
            a, b = outs[2].float(), outs[1].float()
            rr = float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30))
            checks.append((f'sliding ctx {ctx}: slide8 ~ bf16 (rel rms <= 2^-4, finite)',
                           bool(torch.isfinite(a).all()) and rr <= 2.0**-4, f'rel rms {rr:.2e}'))
            print(f'  [{"PASS" if checks[-1][1] else "FAIL"}] {checks[-1][0]}: {checks[-1][2]}', flush=True)
            del P
            torch.cuda.empty_cache()
    long = [r for r in rows if not r['name'].endswith(' 0') and not r['name'].endswith(' 32768')]
    ok = {x: all(c[1] for c in checks if c[0].endswith(f'fp8x {x} == fp8')) for x in XS[1:]}
    tot = {x: sum(r[f'x{x}_us' if x else 'fp8_us'] for r in long) for x in XS}
    best = min((x for x in XS if x == 0 or (ok[x] and x not in NUMX)), key=lambda x: tot[x])
    print(f'  suggested MG_ATTN_FP8X={best}', flush=True)
    ok7 = {x: all(c[1] for c in checks if c[0].endswith(f'fp8x {x} == fp8x 7')) for x in SAMEAS if x in XS}
    best7 = min([7] * (7 in XS) + [x for x in ok7 if ok7[x]], key=lambda x: tot[x], default=7)
    print(f'  suggested with prod numerics (== fp8x 7): MG_ATTN_FP8X={best7}', flush=True)
    with open(out_path, 'w') as f:
        json.dump(dict(peaks=peaks, rows=rows, sliding=srows, suggested_fp8x=best, suggested_fp8x_prod=best7,
                       checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {os.path.relpath(out_path, ROOT)}')
    return 1 if bad else 0


NCU_TARGETS = ('pp128k', 'slide32k', 'gu', 'qkvg', 'dattn1m', 'dattn512k4')  # cold prefill r4 (window_ncu.sh); decode
# attn r14: coop3 at 1M B = 1 and 512k B = 4 (the 2M pool) on the engine's 13-layer layer-major pool
# (MG_ATTN_COOP3_R14 from the caller's env)


def _ncu_fn(dev, name):
    """One launch target for the profilers: the fp8 ping-pong global prefill attention at 128k (MG_ATTN_FP8X=3), the
    sliding prefill attention at 32k (cp.async ring), the W4A4 gate|up and bf16-activation q|k|v|gate prefill GEMMs
    (engine defaults), each a 2,040-row chunk. Returns (fn, keep-alive)."""
    import musegine_ext as me

    ops = me.ops
    if name in ('dattn1m', 'dattn512k4'):
        b4 = name == 'dattn512k4'
        L = Layer(dev, ops, 4 if b4 else 1, True, 524288 if b4 else (1 << 20) - 64, gl=13, lm=True)
        return L.attention, L
    if name in ('pp128k', 'slide32k'):
        P = Prefill(dev, ops, 131072 if name == 'pp128k' else 32768, 2040, name == 'pp128k')
        return P.run, P
    T, H, F = 2040, 6656, 19968
    if name == 'gu':
        N, K = 2 * F, H
        pc, ps = _rand_w(dev, N, K, True, True, ops=ops)
        A = torch.randint(0, 256, (T, K // 2), dtype=U8, device=dev)
        AS = torch.randint(0x30, 0x40, (T, K // 16), dtype=U8, device=dev)
        GS = torch.ones(T, device=dev)
        out, amax = torch.empty(T, N // 2, dtype=BF, device=dev), torch.empty(T, N // 256, device=dev)
        keep = (pc, ps, A, AS, GS, out, amax)
        return (lambda: ops.gemm_w4a4(pc, ps, A, AS, GS, 0.01, me.EPI_SWIGLU, out, amax, me.GEMM_PREFILL)), keep
    N, K = (2 * NH + 2 * NKV) * HD, H
    pc, ps = _rand_w(dev, N, K, False, ops=ops)
    X = torch.randn(T, K, device=dev).to(BF)
    out = torch.empty(T, N, device=dev)
    keep = (pc, ps, X, out)
    return (lambda: ops.gemm_w4a16(pc, ps, X, 0.01, 0.0, me.EPI_PLAIN, None, out, me.GEMM_PREFILL)), keep


def ncu_target(dev, name):
    """--ncu-target NAME: run the target twice (warm-up, then the launch ncu profiles: --launch-skip 1). MG_NCU_FP8X
    picks the fp8 attention variant (default 3; cold prefill r13 profiles 10 and 18)."""
    x = int(os.environ.get('MG_NCU_FP8X', 3))
    dec = dict(MG_ATTN_COOP=4) if name.startswith('dattn') else {}  # (decode attn r14: coop3; R14 from the env)
    with torch.no_grad(), env(**{**R3, **dec}, MG_ATTN_FP8=1, MG_ATTN_FP8X=x, MG_KV8_MB=128):  # (128k: one key piece)
        fn, keep = _ncu_fn(dev, name)
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
    del keep
    return 0


ATTN_PROF_OUT = os.path.join(ROOT, 'data', 'gpu_attn_prof.json')
PROF_NAMES = (('wait for turn', 'load issue', 'turn (QK^T i + P V i-1)', 'arrive + folds', 'softmax', 'prologue / epilogue',
               '-'),
              ('wait K + barrier', 'V issue', 'QK^T', 'wait V + barrier', 'K issue', 'softmax + P V',
               'folds / prologue / epilogue'),
              # decode attn r6: attn_coop3_kernel (MG_ATTN_COOP=4)
              ('wait stage + barrier', 'issue + cursor', 'K dequant + barrier', 'QK^T + max + barrier',
               'V dequant + p + barrier', 'psum + P V', 'unit end / prologue'))
# r13: the 2-barrier coop3 body (MG_ATTN_COOP3_B2=1)
PROF_NAMES_B2 = ('wait stage + barrier', 'issue + cursor', 'K dequant (own rows)', 'QK^T + scores', 'V dequant + barrier',
                 'max + p + psum + P V', 'unit end / prologue')
# decode attn r14: the r14 coop3 body (MG_ATTN_COOP3_R14=1)
PROF_NAMES_R14 = ('wait stage (own warp)', 'issue (after barrier 1)', 'K to regs + QK^T', 'max + barrier 1',
                  'V dequant + p + barrier 2', 'psum + P V', 'unit end / prologue')


def attn_prof(dev, out_path=ATTN_PROF_OUT, decode_only=False):
    """--attn-prof (cold prefill r4, the fallback where ncu can't run): the clock()-instrumented ping-pong (128k) and
    sliding (32k) prefill kernels (MG_ATTN_PROF=1), per-phase SM cycles per warp per sub-chunk and their shares, next
    to the e4m3 / bf16 MMA-only cycles a sub-chunk would take at the measured peaks (data/gpu_bench_cold.json) and the
    SM clock. -> data/gpu_attn_prof.json"""
    import json

    import musegine_ext as me

    ops = me.ops
    res = {}
    try:
        peaks = json.load(open(BENCH_COLD_OUT))['peaks']
    except (OSError, ValueError, KeyError):
        peaks = {'e4m3': 507, 'bf16': 254}
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    buf = torch.zeros(3, 8, dtype=torch.int64, device=dev)
    with torch.no_grad():
        # decode attn r6: the persistent decode kernel's phases (2 CTAs = 8 warps per SM over the whole launch)
        # (r12b: + the engine's pool, 13 layers layer-major, the one prod decodes from)
        # (r14: each point with the r6 body (b2 0) and the decode attn r14 one (b2 1); their phase names differ)
        for B, ctx, gl, b2 in [(B, c, g, b) for B, c, g in ((1, 131072, 1), (1, (1 << 20) - 64, 1), (4, (1 << 20) - 64, 1),
                                                            (1, 131072, 13), (1, (1 << 20) - 64, 13), (4, 524288, 13))
                               for b in (0, 1)]:  # (B = 4 x 512k = the 2M pool)
            name = f'decode_{ctx // 1024}k_B{B}' + ('_lm13' if gl > 1 else '') + ('_r14' if b2 else '_r6')
            L = Layer(dev, ops, B, True, ctx, gl=gl, lm=gl > 1)
            with env(**dict(R3, MG_ATTN_COOP=4, MG_ATTN_PROF=1, MG_ATTN_COOP3_R14=b2)):  # (R3 holds MG_ATTN_COOP)
                L.attention()
                torch.cuda.synchronize()
                ops.attn_prof(buf, True)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                L.attention()
                b.record()
                torch.cuda.synchronize()
                us = a.elapsed_time(b) * 1e3
                ops.attn_prof(buf, True)
            v = buf[2].tolist()
            nsub, tot = max(v[7], 1), sum(v[:7])
            ghz = tot / (8 * nsm * us * 1e-6) / 1e9  # (upper bound on occupancy: a lower estimate of the clock)
            gb = B * ctx * NKV * 144 / 1e9
            ph = {(PROF_NAMES_R14 if b2 else PROF_NAMES[2])[i]: dict(cycles_per_subchunk=round(v[i] / nsub),
                                                                    share=round(v[i] / max(tot, 1), 3))
                  for i in range(7)}
            res[name] = dict(us=round(us, 1), tbs=round(gb / (us * 1e-6) / 1e3, 3), est_clock_ghz=round(ghz, 3),
                             subchunks=v[7], cycles_per_subchunk=round(tot / nsub), phases=ph,
                             note='per warp, summed over the 4 warps of a CTA; 2 CTAs share an SM')
            print(f"  {name}: {us:.0f} us ({gb / (us * 1e-6) / 1e3:.2f} TB/s of K / V), {tot / nsub:.0f} cycles / warp / "
                  f"sub-chunk", flush=True)
            for k, d in ph.items():
                print(f"    {k:28s} {d['cycles_per_subchunk']:7d} cycles  {100 * d['share']:5.1f}%", flush=True)
            del L
            torch.cuda.empty_cache()
        for row, name, x in (() if decode_only else ((0, 'pp128k', 3), (0, 'pp128k_x9', 9), (0, 'pp128k_x11', 11), (0, 'pp128k_x7', 7),
                             (0, 'pp128k_x10', 10), (0, 'pp128k_x12', 12), (0, 'pp128k_x13', 13), (0, 'pp128k_x8', 8),
                             (0, 'pp128k_x14', 14), (0, 'pp128k_x15', 15), (0, 'pp128k_x16', 16),
                             (1, 'slide32k', 3))):
            with env(**R3, MG_ATTN_FP8=1, MG_ATTN_FP8X=x, MG_ATTN_PROF=1, MG_KV8_MB=128):  # (one key piece)
                fn, keep = _ncu_fn(dev, name.split('_')[0])
                fn()
                torch.cuda.synchronize()
                ops.attn_prof(buf, True)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                fn()
                b.record()
                torch.cuda.synchronize()
                us = a.elapsed_time(b) * 1e3
                ops.attn_prof(buf, True)
            v = buf[row].tolist()
            nsub = max(v[7], 1)  # sub-chunks summed over warps
            tot = sum(v[:7])
            # clock: every SM runs 8 warps for the whole launch, so the warp-cycle sum ~ 8 x nsm x clock x time
            ghz = tot / (8 * nsm * us * 1e-6) / 1e9
            kind, flop = ('e4m3', 64 * 8192) if row == 0 else ('bf16', 128 * 4096)
            if x in (7, 8, 10, 12, 14, 15, 16):  # (their 32 QK^T MMAs run at twice the fp32-accumulate pipe rate)
                flop = 48 * 8192
            elif x == 13:  # (cold prefill r9: all 64 at twice the rate)
                flop = 32 * 8192
            mma = flop / (peaks[kind] * 1e12 / (nsm * 4 * ghz * 1e9)) if ghz > 0 else 0  # per warp at peak
            ph = {PROF_NAMES[row][i]: dict(cycles_per_subchunk=round(v[i] / nsub), share=round(v[i] / max(tot, 1), 3))
                  for i in range(7) if PROF_NAMES[row][i] != '-'}
            res[name] = dict(us=round(us, 1), est_clock_ghz=round(ghz, 3), subchunks=v[7],
                             cycles_per_subchunk=round(tot / nsub),
                             mma_only_cycles_per_subchunk_per_warp_at_peak=round(mma), phases=ph,
                             note='per warp; 2 warps share a sub-partition, so 2 x the MMA-only figure is the '
                                  'sub-partition tensor time a sub-chunk needs')
            print(f"  {name}: {us:.0f} us, ~{ghz:.2f} GHz, {tot / nsub:.0f} cycles / warp / sub-chunk "
                  f"(MMA-only at peak {mma:.0f}, x2 warps per sub-partition)", flush=True)
            for k, d in ph.items():
                print(f"    {k:28s} {d['cycles_per_subchunk']:7d} cycles  {100 * d['share']:5.1f}%", flush=True)
            del keep
            torch.cuda.empty_cache()
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=1)
    print(f'-> {os.path.relpath(out_path, ROOT)}')
    return 0


BENCH_GEMM_OUT = os.path.join(ROOT, 'data', 'gpu_bench_gemm.json')
# prefill perf configs: old = the row-major grid (before prefill perf), new = the default, occ2 = + two CTAs per SM
GEMM_CFGS = (('old', dict(MG_GEMM_RASTER=0, MG_GEMM_OCC2=0, MG_GEMM_V2=0)),
             ('new', dict(MG_GEMM_RASTER=1, MG_GEMM_OCC2=0, MG_GEMM_V2=0)),
             ('occ2', dict(MG_GEMM_RASTER=1, MG_GEMM_OCC2=3, MG_GEMM_V2=0)),
             # prefill perf r2: w4a4_prefill2, 4 / 6 stages (W4A4 only, like occ2)
             ('v2', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=1)), ('v2s6', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=2)),
             # prefill perf r3: two k-steps per stage x 2 stages, mbarrier pipeline 4 / 5 stages (all == v2)
             ('v2k2', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=3)), ('v2mb4', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=4)),
             ('v2mb5', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=5)),
             # prefill perf r4: v2mb5 + hoisted-alpha epilogue, persistent v2p 5 / 6 stages (all == v2mb5)
             ('v2mb5h', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=6)), ('v2p5', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=7)),
             ('v2p6', dict(MG_GEMM_RASTER=1, MG_GEMM_V2=8)))
GEMM_CFGS = tuple((n, dict(kv, **V2_ALL_T) if kv.get('MG_GEMM_V2') else kv) for n, kv in GEMM_CFGS)
A4_ONLY = ('occ2', 'v2', 'v2s6', 'v2k2', 'v2mb4', 'v2mb5', 'v2mb5h', 'v2p5', 'v2p6')
V2_SWEEP_T = (64, 128, 256, 512, 1024, 2040)  # prefill perf r3: occ2 vs v2 by rows -> MG_GEMM_V2_FROM_GU / _DOWN
V2_OF = {'occ2': 0, 'v2': 1, 'v2s6': 2, 'v2k2': 3, 'v2mb4': 4, 'v2mb5': 5, 'v2mb5h': 6, 'v2p5': 7, 'v2p6': 8}
R4_CFGS = ('v2mb5h', 'v2p5', 'v2p6')  # prefill perf r4
R4_EQ_T = (512, 1337)  # prefill perf r4: r4 forms == v2mb5 on the real gu / down shapes at these rows too


def bench_gemm(dev, out_path=BENCH_GEMM_OUT, T=2040):
    """--bench-gemm: the four prefill GEMMs of one layer at a 2,040-row chunk (the engine's MG_CHUNK), L2 flushed
    before each call: old vs new vs occ2 us and TFLOPS, plus every config == old bit for bit. -> data/gpu_bench_gemm.json"""
    import json

    import musegine_ext as me

    ops, bn = me.ops, Bench(dev)
    H, F, NQ = 6656, 19968, NH * HD
    rows, checks = [], []
    torch.manual_seed(0)
    with torch.no_grad():
        for name, N, K, a4, epi in (('gu', 2 * F, H, True, me.EPI_SWIGLU), ('down', H, F, True, me.EPI_PLAIN),
                                    ('qkvg', (2 * NH + 2 * NKV) * HD, H, False, me.EPI_PLAIN),
                                    ('o', H, NQ, False, me.EPI_PLAIN)):
            pc, ps = _rand_w(dev, N, K, a4, epi == me.EPI_SWIGLU, ops=ops)
            if a4:
                A = torch.randint(0, 256, (T, K // 2), dtype=U8, device=dev)
                AS = torch.randint(0x30, 0x40, (T, K // 16), dtype=U8, device=dev)
                GS = torch.ones(T, device=dev)
                if epi == me.EPI_SWIGLU:
                    out, amax = torch.empty(T, N // 2, dtype=BF, device=dev), torch.empty(T, N // 256, device=dev)
                else:
                    out, amax = torch.empty(T, N, device=dev), None
                fn = lambda: ops.gemm_w4a4(pc, ps, A, AS, GS, 0.01, epi, out, amax, me.GEMM_PREFILL)  # noqa: E731
            else:
                X = torch.randn(T, K, device=dev).to(BF)
                out, amax = torch.empty(T, N, device=dev), None
                fn = lambda: ops.gemm_w4a16(pc, ps, X, 0.01, 0.0, me.EPI_PLAIN, None, out, me.GEMM_PREFILL)  # noqa: E731
            tf = 2.0 * N * K * T / 1e12
            r, want = dict(name=f'{name} {N}x{K} T={T}', tflop=round(tf, 4)), None
            for cfg, kv in GEMM_CFGS:
                if cfg in A4_ONLY and not a4:
                    continue
                with env(**kv):
                    us = bn.us(fn, True, reps=10)
                    out.zero_()
                    fn()
                    got = (out.clone(), None if amax is None else amax.clone())
                r[cfg + '_us'], r[cfg + '_tflops'] = round(us, 1), round(tf / (us * 1e-6))
                if want is None:
                    want = got
                else:
                    checks.append(exact(f'{name}: {cfg} == old', got[0], want[0]))
                    if amax is not None:
                        checks.append(exact(f'{name}: {cfg} == old (amax)', got[1], want[1]))
            r['x_new'] = round(r['old_us'] / r['new_us'], 3)
            if 'occ2_us' in r:
                r['x_occ2'] = round(r['old_us'] / r['occ2_us'], 3)
            for c in ('v2', 'v2s6'):  # prefill perf r2: speedup over occ2 (today's default)
                if c + '_us' in r:
                    r['x_' + c + '_vs_occ2'] = round(r['occ2_us'] / r[c + '_us'], 3)
            for c in ('v2k2', 'v2mb4', 'v2mb5'):  # prefill perf r3: speedup over v2 (r2's default)
                if c + '_us' in r:
                    r['x_' + c + '_vs_v2'] = round(r['v2_us'] / r[c + '_us'], 3)
            for c in R4_CFGS:  # prefill perf r4: speedup over v2mb5 (r3's default)
                if c + '_us' in r:
                    r['x_' + c + '_vs_v2mb5'] = round(r['v2mb5_us'] / r[c + '_us'], 3)
            if not a4:  # prefill perf r3: MG_PROJ_FP8 (act_quant8 + gemm_w4a16_x8; new numerics, not compared)
                x8, g8 = torch.empty(T, K, dtype=U8, device=dev), torch.empty(T, device=dev)
                fq = lambda: ops.act_quant8(X, x8, g8)  # noqa: E731
                f8 = lambda: ops.gemm_w4a16_x8(pc, ps, x8, g8, 0.01, 3, out)  # noqa: E731
                fq()
                r['x8_quant_us'], r['x8_gemm_us'] = round(bn.us(fq, True, reps=10), 1), round(bn.us(f8, True, reps=10), 1)
                r['x8_us'] = round(r['x8_quant_us'] + r['x8_gemm_us'], 1)
                r['x8_tflops'] = round(tf / (r['x8_gemm_us'] * 1e-6))
                r['x_x8'] = round(r['new_us'] / r['x8_us'], 3)
                del x8, g8
            rows.append(r)
            print('  ' + '  '.join(f'{k} {v}' for k, v in r.items()), flush=True)
            del pc, ps, out
            torch.cuda.empty_cache()
    best = {r['name'].split()[0]: ('occ2' if r.get('occ2_us', 1e30) < r['new_us'] * 0.98 else 'new') for r in rows[:2]}
    occ = (1 if best['gu'] == 'occ2' else 0) | (2 if best['down'] == 'occ2' else 0)
    print(f'  layer GEMMs old {sum(r["old_us"] for r in rows):.0f} us, new {sum(r["new_us"] for r in rows):.0f} us; '
          f'suggested MG_GEMM_OCC2={occ} (occ2 only where >= 2% faster)', flush=True)
    # prefill perf r4: the r4 forms == v2mb5 at 512 and ragged rows on the real shapes (2,040 is checked above)
    with torch.no_grad():
        for name, N, K, epi in (('gu', 2 * F, H, me.EPI_SWIGLU), ('down', H, F, me.EPI_PLAIN)):
            pc, ps = _rand_w(dev, N, K, True, epi == me.EPI_SWIGLU, ops=ops)
            for t in R4_EQ_T:
                A = torch.randint(0, 256, (t, K // 2), dtype=U8, device=dev)
                AS = torch.randint(0x30, 0x40, (t, K // 16), dtype=U8, device=dev)
                GS = torch.rand(t, device=dev) + 0.5  # (per-row alphas: the hoisted epilogue's input)
                outs = {}
                for cfg in ('v2mb5',) + R4_CFGS:
                    out = torch.zeros(t, N // 2, dtype=BF, device=dev) if epi == me.EPI_SWIGLU else torch.zeros(t, N, device=dev)
                    amax = torch.zeros(t, N // 256, device=dev) if epi == me.EPI_SWIGLU else None
                    with env(**dict(GEMM_CFGS)[cfg]):
                        ops.gemm_w4a4(pc, ps, A, AS, GS, 0.01, epi, out, amax, me.GEMM_PREFILL)
                    outs[cfg] = (out, amax)
                for cfg in R4_CFGS:
                    checks.append(exact(f'{name} T={t}: {cfg} == v2mb5', outs[cfg][0], outs['v2mb5'][0]))
                    if epi == me.EPI_SWIGLU:
                        checks.append(exact(f'{name} T={t}: {cfg} == v2mb5 (amax)', outs[cfg][1], outs['v2mb5'][1]))
                del outs
            del pc, ps
            torch.cuda.empty_cache()
    for r in rows[2:]:
        print(f'  {r["name"].split()[0]}: W4A16 {r["new_us"]} us, MG_PROJ_FP8 {r["x8_us"]} us (quant '
              f'{r["x8_quant_us"]} + gemm {r["x8_gemm_us"]} = {r["x8_tflops"]} TF): x{r["x_x8"]}', flush=True)
    # prefill perf r3: the fastest gu + down config among v1-occ2 and every v2 form (a config that failed its
    # bit check is never suggested)
    bad_cfg = {lab.split(': ')[1].split(' ==')[0] for lab, ok, _ in checks if not ok}
    v2best = min((c for c in V2_OF if c not in bad_cfg), key=lambda c: sum(r[c + '_us'] for r in rows[:2]))
    v2 = V2_OF[v2best]
    print('  prefill perf r3: gu+down ' + ', '.join(f'{c} {sum(r[c + "_us"] for r in rows[:2]):.0f} us' for c in V2_OF)
          + f'; suggested MG_GEMM_V2={v2}', flush=True)
    for r in rows[:2]:  # prefill perf r4: achieved TFLOPS of the r4 forms next to v2mb5
        print(f'  prefill perf r4: {r["name"]}: ' + ', '.join(f'{c} {r[c + "_us"]} us = {r[c + "_tflops"]} TF'
                                                              for c in ('v2mb5',) + R4_CFGS), flush=True)
    # prefill perf r3: v1 + OCC2 vs the suggested v2 form by rows (decode buckets <= 256 rows, mixed 512, chunks 2040)
    sweep, v2_from, kv2 = [], {}, dict(GEMM_CFGS)[[c for c, n in V2_OF.items() if n == max(v2, 1)][0]]
    with torch.no_grad():
        for name, N, K, epi in (('gu', 2 * F, H, me.EPI_SWIGLU), ('down', H, F, me.EPI_PLAIN)):
            pc, ps = _rand_w(dev, N, K, True, epi == me.EPI_SWIGLU, ops=ops)
            for t in V2_SWEEP_T:
                A = torch.randint(0, 256, (t, K // 2), dtype=U8, device=dev)
                AS = torch.randint(0x30, 0x40, (t, K // 16), dtype=U8, device=dev)
                GS = torch.ones(t, device=dev)
                out = torch.empty(t, N // 2, dtype=BF, device=dev) if epi == me.EPI_SWIGLU else torch.empty(t, N, device=dev)
                amax = torch.empty(t, N // 256, device=dev) if epi == me.EPI_SWIGLU else None
                fn = lambda: ops.gemm_w4a4(pc, ps, A, AS, GS, 0.01, epi, out, amax, me.GEMM_PREFILL)  # noqa: E731
                r, got = dict(name=name, T=t), {}
                for cfg, kv in (('occ2', dict(GEMM_CFGS)['occ2']), ('v2', kv2)):
                    with env(**kv):
                        r[cfg + '_us'] = round(bn.us(fn, True, reps=10), 1)
                        out.zero_()
                        fn()
                        got[cfg] = out.clone()
                checks.append(exact(f'{name} T={t}: v2 == occ2', got['v2'], got['occ2']))
                sweep.append(r)
                print(f'  {name} T={t}: occ2 {r["occ2_us"]} us, v2 (MG_GEMM_V2={max(v2, 1)}) {r["v2_us"]} us', flush=True)
            rs = [r for r in sweep if r['name'] == name]
            v2_from[name] = next((r['T'] for i, r in enumerate(rs) if all(q['v2_us'] < q['occ2_us'] for q in rs[i:])),
                                 1 << 30)
            del pc, ps
            torch.cuda.empty_cache()
    print(f'  suggested MG_GEMM_V2_FROM_GU={v2_from["gu"]} MG_GEMM_V2_FROM_DOWN={v2_from["down"]} (v2 faster at every '
          f'swept T from there)', flush=True)
    for c in checks:
        print(f'  [{"PASS" if c[1] else "FAIL"}] {c[0]}: {c[2]}', flush=True)
    with open(out_path, 'w') as f:
        json.dump(dict(rows=rows, suggested_occ2=occ, suggested_v2=v2, v2_sweep=sweep,
                       suggested_v2_from_gu=v2_from['gu'], suggested_v2_from_down=v2_from['down'],
                       checks=[dict(label=a, ok=b, detail=c) for a, b, c in checks]), f, indent=1)
    bad = sum(not ok for _, ok, _ in checks)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED"} -> {os.path.relpath(out_path, ROOT)}')
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--small', action='store_true')
    ap.add_argument('--sanitize', action='store_true')
    ap.add_argument('-k', nargs='*')
    ap.add_argument('--only', help='exact case names, comma-separated (re-run failed cases)')
    ap.add_argument('--dump', metavar='DIR', help='save inputs / kernel / kref tensors of failing checks (<= 50 MB)')
    ap.add_argument('--bench', action='store_true', help='perf round 1: old vs new variants -> data/gpu_bench.json')
    ap.add_argument('--bench-fp8', action='store_true', help='fp8 prefill attention vs bf16 -> data/gpu_bench_fp8.json')
    ap.add_argument('--bench-cold', action='store_true',
                    help='MMA peaks + fp8 prefill attention v1 vs v2 -> data/gpu_bench_cold.json')
    ap.add_argument('--ncu-target', choices=NCU_TARGETS, help='run one profiler target twice (window_ncu.sh)')
    ap.add_argument('--attn-prof', action='store_true',
                    help='clock()-instrumented attention kernels, per-phase cycles -> data/gpu_attn_prof.json')
    ap.add_argument('--bench-gemm', action='store_true', help='prefill GEMMs old vs new -> data/gpu_bench_gemm.json')
    ap.add_argument('--bench-decode5', action='store_true',
                    help='decode r5: r4 defaults vs glue fusion per edge / layer / switch -> data/gpu_bench_decode5.json')
    ap.add_argument('--attn-prof-decode', action='store_true',
                    help='decode attn r6: only the coop3 decode kernel phases of --attn-prof')
    ap.add_argument('--bench-dattn', action='store_true',
                    help='decode attn r6: global decode attention old vs coop3 at 128k-1M x B 1/2/4 -> data/gpu_bench_dattn.json')
    ap.add_argument('--bench-sparse', action='store_true',
                    help='sparse global attention: dense vs sparse attention per layer at 128k / 512k / 1M -> '
                         'data/gpu_bench_sparse.json')
    ap.add_argument('--bench-ksplit', action='store_true',
                    help='r12: fp8 prefill attention, key split vs unsplit, rows x context -> data/gpu_bench_ksplit.json')
    ap.add_argument('--bench-drafter', action='store_true',
                    help='drafter r2: round GEMM configs per matrix -> data/drafter_variants.json, fused pieces old vs '
                         'new -> data/gpu_bench_drafter.json')
    ap.add_argument('--bench-decode6', action='store_true',
                    help='decode r6: GEMM TB/s, edit cost, cross-kernel L2 prefetch configs -> data/gpu_bench_decode6.json')
    ap.add_argument('--bench-skinny', action='store_true',
                    help='spec r8: decode GEMMs at 1-64 rows, old vs skinny -> data/gpu_bench_skinny.json')
    ap.add_argument('--bench-decode', action='store_true',
                    help='decode r4: round 3 vs r4 decode GEMMs / edges / layers -> data/gpu_bench_decode.json')
    args = ap.parse_args()
    cases = selected(args)
    if args.list and args.bench:
        print('bench: ~110 timings (round 1, round 1 vs 2, round 3: coop / coop2 sweep -> data/attn_variants.json, '
              'prefill 2,040 vs 2,048 rows, PDL early / deep vs round 3) + 9 bit checks, ~6 min on the GPU (~3 GB)')
        return 0
    if args.list:
        for c in cases:
            print(
                ('small  ' if c.small else 'full   ')
                + c.name
                + ('  [ref cached]' if os.path.exists(ref_path(c)) else '')
            )
        print(f'{len(cases)} cases')
        return 0
    if args.prepare:
        for c in cases:
            t0 = time.time()
            get_ref(c, c.make())
            print(f'ref {c.name}: {time.time() - t0:.1f} s')
        return 0
    import musegine_ext as me

    if not me.available():
        print(f'SKIP: no GPU or extension not loadable ({me.load_error()})')
        return 0
    if args.bench:
        return bench(torch.device('cuda'))
    if args.bench_fp8:
        return bench_fp8(torch.device('cuda'))
    if args.bench_cold:
        return bench_cold(torch.device('cuda'))
    if args.bench_gemm:
        return bench_gemm(torch.device('cuda'))
    if args.bench_decode:
        return bench_decode(torch.device('cuda'))
    if args.bench_drafter:
        return bench_drafter(torch.device('cuda'))
    if args.bench_decode5:
        return bench_decode5(torch.device('cuda'))
    if args.bench_decode6:
        return bench_decode6(torch.device('cuda'))
    if args.bench_skinny:
        return bench_skinny(torch.device('cuda'))
    if args.bench_dattn:
        return bench_dattn(torch.device('cuda'))
    if args.bench_ksplit:
        return bench_ksplit(torch.device('cuda'))
    if args.bench_sparse:
        return bench_sparse(torch.device('cuda'))
    if args.ncu_target:
        return ncu_target(torch.device('cuda'), args.ncu_target)
    if args.attn_prof or args.attn_prof_decode:
        return attn_prof(torch.device('cuda'), decode_only=args.attn_prof_decode)
    if args.sanitize:
        cs = sanitizer()
        if cs is None:
            print('SKIP sanitizer: compute-sanitizer not found')
            return 0
        bad = 0
        for tool in ('memcheck', 'racecheck'):
            cmd = [cs, '--tool', tool, '--error-exitcode', '9', sys.executable, os.path.abspath(__file__), '--small']
            print('$', ' '.join(cmd))
            bad |= subprocess.run(cmd).returncode
        return 1 if bad else 0
    bad = run_cases(cases, torch.device('cuda'), args.dump)
    print(f'{"ALL PASS" if not bad else f"{bad} FAILED CHECKS"}')
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------------- pytest
def _available():
    try:
        import musegine_ext as me

        return me.available()
    except Exception:
        return False


try:
    import pytest

    @pytest.mark.skipif(not _available(), reason='needs a GPU and the built extension (window A)')
    @pytest.mark.parametrize('c', CASES, ids=[c.name for c in CASES])
    def test_kernel_case(c):
        inputs = c.make()
        res = c.gpu(inputs, get_ref(c, inputs), torch.device('cuda'), __import__('musegine_ext').ops)
        bad = [x for x in res if not x[1]]
        assert not bad, bad
except ImportError:
    pass


if __name__ == '__main__':
    sys.exit(main())
