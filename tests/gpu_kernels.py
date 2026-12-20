"""Window A kernel matrix (ARCHITECTURE §10.4): every CUDA kernel x compiled variant x edge shape against tests/kref.py,
bit-exact where the contract says so, plus the row-invariance properties (batched == alone, verify row == single
row, decode == prefill, chunked == whole), a CUDA-graph + PDL capture check, and compute-sanitizer on small shapes.

    python tests/gpu_kernels.py --list                 # CPU: enumerate cases (no CUDA context)
    python tests/gpu_kernels.py --prepare              # CPU, before the window: cache the kref outputs
    python tests/gpu_kernels.py [--small] [-k substr]  # GPU: run (references from the cache, else computed)
    python tests/gpu_kernels.py --sanitize             # GPU: --small under compute-sanitizer memcheck + racecheck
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
def exact(label, got, want):
    got, want = got.cpu(), want.cpu()
    if got.dtype != want.dtype:
        want = want.to(got.dtype) if got.dtype in (U8, torch.int32, torch.int64) else want
    gv = got.view(U8) if got.element_size() == 1 and got.dtype != U8 else got
    wv = want.view(U8) if want.element_size() == 1 and want.dtype != U8 else want
    if gv.shape != wv.shape:
        return (label, False, f'shape {tuple(gv.shape)} vs {tuple(wv.shape)}')
    if gv.is_floating_point():
        same = (gv == wv) | (torch.isnan(gv) & torch.isnan(wv))
        same &= torch.signbit(gv) == torch.signbit(wv)
    else:
        same = gv == wv
    n = int((~same).sum())
    return (label, n == 0, f'{n} of {same.numel()} differ' if n else 'bit-exact')


def close(label, got, want, rel=2.0**-8, floor=2.0**-12):
    """Within bf16-output error: |got - want| <= rel |want| + floor * max |want| (per last-dim row)."""
    got, want = got.cpu().float(), want.cpu().float()
    if got.shape != want.shape:
        return (label, False, f'shape {tuple(got.shape)} vs {tuple(want.shape)}')
    fin = torch.isfinite(want)
    if not torch.equal(torch.isfinite(got), fin) or not torch.equal(got[~fin], want[~fin]):
        return (label, False, 'non-finite mismatch')
    w = want.where(fin, 0.0)
    g = got.where(fin, 0.0)
    rowmax = w.abs().amax(-1, keepdim=True) if w.dim() else w.abs()
    err = (g - w).abs()
    tol = rel * w.abs() + floor * rowmax + 1e-30
    bad = err > tol
    worst = float((err / tol).max()) if err.numel() else 0.0
    return (label, not bool(bad.any()), f'worst {worst:.3g} of tol, max abs err {float(err.max()):.3g}')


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


# ======================================================================================================= #1 / #6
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
                else:
                    out = torch.empty(T, N, device=dev)
                    ops.gemm_w4a4(pc, ps, A[:T], AS[:T], GS[:T], i['ws2'], me.EPI_PLAIN, out, None, var)
                    res.append(close(f'{tag} vs kref', out, r['out'][:T]))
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
                ('prefill', me.GEMM_PREFILL),
            ]
        )
        alone = {}
        for T in ts:
            for vname, var in variants:
                if vname.startswith('decode') and T > 64:
                    continue
                out = torch.empty(T, N, device=dev)
                ops.gemm_w4a16(pc, ps, X[:T], c, 20.0, code, bias, out, var)
                tag = f'T={T} {vname}'
                res.append(close(f'{tag} vs kref', out, r['out'][:T]))
                if T == 1:
                    alone[vname] = out[:1].clone()
                elif vname in alone:
                    res.append(exact(f'{tag} row 0 == alone', out[:1], alone[vname]))
                if vname == 'prefill' and 'decode' in alone:
                    res.append(exact(f'{tag} prefill row 0 == decode alone', out[:1], alone['decode']))
        return res

    return make, ref, gpu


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

        def run(cta_rows, decode, rows_sel=None):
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
                kw = dict(part_o=part_o, part_ml=part_ml, row_cta=dev_t(row_cta, dev))
            else:
                kw = dict(part_o=None, part_ml=None, row_cta=None)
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
                P['k'],
                P['ks'],
                P['v'],
                P['vs'],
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
        return res

    return make, ref, gpu


def kref_group(pos):
    return pos // (kref.SPLIT * 32)


@case('attn global decode, short contexts + ragged batch', small=True)
def _c16():
    return _attn_global_case('g-short', [(0, 1), (255, 3), (511, 16)], 16, small=True)


@case('attn global decode, split / page / group boundaries')
def _c17():
    return _attn_global_case('g-bound', [(16383, 1), (16384, 2), (40000, 16), (8191, 4)], 17)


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

        def run(cta_rows, decode):
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            if decode:
                J = 6
                kw = dict(part_o=torch.empty(T, NH, J, HD, device=dev), part_ml=torch.empty(T, NH, J, 2, device=dev))
                row_cta = torch.zeros(T, dtype=torch.int32)
                for ci, c in enumerate(cta_rows):
                    row_cta[c[0] : c[1]] = ci
                kw['row_cta'] = dev_t(row_cta, dev)
            else:
                kw = dict(part_o=None, part_ml=None, row_cta=None)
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
            )
            return out

        seq_ctas = [[starts[j], starts[j + 1], starts[j], starts[j + 1]] for j in range(len(i))]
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

        def run(c0, c1):  # chunk rows [c0, c1) as one prefill step
            T = c1 - c0
            out = torch.zeros(T, NH * HD, dtype=BF, device=dev)
            cta = torch.tensor([[t, min(t + 4, T), 0, T] for t in range(0, T, 4)], dtype=torch.int32)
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
            )
            return out

        whole = run(0, n)
        chunked = torch.cat([run(0, 333), run(333, 512), run(512, 1100), run(1100, n)])
        return [
            close('prefill vs kref', whole, r['out'].view(n, -1), rel=2.0**-6, floor=2.0**-9),
            exact('chunked == whole', chunked, whole),
        ]

    return make, ref, gpu


@case('attn ViT bidirectional (window + full sets)', small=True)
def _c21():
    def make():
        g = gen(21)
        n = 1500
        return dict(
            q=torch.randn(n, 16, 96, generator=g).to(BF),
            k=torch.randn(n, 16, 96, generator=g).to(BF),
            v=torch.randn(n, 16, 96, generator=g).to(BF),
            sets=[torch.randperm(n, generator=g)[:700], torch.arange(700, 1500), torch.arange(0, 3)],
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
        )
        sel = torch.cat(i['sets']).unique()
        return [
            close('ViT attention vs kref', out.cpu().view(-1, 16, 96)[sel], r['out'][sel], rel=2.0**-6, floor=2.0**-9)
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


def get_ref(c, inputs, compute_ok=True):
    p = ref_path(c)
    if os.path.exists(p):
        return torch.load(p)
    if not compute_ok:
        return None
    r = c.ref(inputs)
    os.makedirs(REF_DIR, exist_ok=True)
    torch.save(r, p)
    return r


def selected(args):
    cs = [c for c in CASES if (not args.small or c.small) and (not args.k or any(k in c.name for k in args.k))]
    return cs


def run_cases(cases, dev):
    import musegine_ext as me

    ops = me.ops
    total_bad = 0
    for c in cases:
        t0 = time.time()
        inputs = c.make()
        r = get_ref(c, inputs)
        try:
            res = c.gpu(inputs, r, dev, ops)
            torch.cuda.synchronize()
        except Exception as e:  # a launch / shape error fails the case, the matrix continues
            res = [('exception', False, f'{type(e).__name__}: {e}')]
        bad = [x for x in res if not x[1]]
        total_bad += len(bad)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--small', action='store_true')
    ap.add_argument('--sanitize', action='store_true')
    ap.add_argument('-k', nargs='*')
    args = ap.parse_args()
    cases = selected(args)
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
    bad = run_cases(cases, torch.device('cuda'))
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
