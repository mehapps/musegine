"""scale4 window (ARCHITECTURE §7 "scale4", MG_SCALE4=1): compact NVFP4 block scales in the decode GEMMs.

  check     the real sidecar (scale4.py) on the device: scale4_check counts 0 for every decode matrix of the model
            (52 layers x q|k|v|gate / o_proj / gate|up / down + lm_head), and a corrupted record is caught
  matrix    MG_SCALE4=1 == 0 bit for bit: real matrices of layers 0 / 25 / 51 + lm_head and two adversarial ones (most
            records overflow / every scale on a window edge), T = 1..64 x the gemm_variants.json configs + the plain
            decode / PF-4 / 2- and 4-warp / skinny-forced / MG_SKINNY=0 variants, + xpf links (MG_XPF=2)
  bench     each decode GEMM alone (L2 cold), old vs scale4, us and TB/s at T = 1 / 4 / 16 / 32 / 64; the projected step
            saving (52 layers + lm_head) -> data/gpu_bench_scale4.json

    python tests/gpu_scale4.py [-k check matrix bench]
Without a GPU / the extension it prints SKIP and exits 0. Not part of the CPU suite."""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scale4  # noqa: E402
from tests import kref  # noqa: E402
from tests.gpu_kernels import Bench, env  # noqa: E402

MODEL = os.environ.get('MG_MODEL', os.path.expanduser('~/llm/models/Muse-Glimmer-1.5-30B-NVFP4'))
OUT = os.path.join(ROOT, 'data', 'gpu_bench_scale4.json')
U8, BF = torch.uint8, torch.bfloat16
TS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 32, 33, 48, 63, 64)


def kind_of(key):
    return scale4.kind_of(key)


class Mat:
    """One decode matrix on the device: repacked codes / scales, its sidecar records, linked."""

    def __init__(self, ops, me, dev, key, codes, S, a4, swiglu, ws2, rec=None, base=None):
        N, K = S.shape[0], S.shape[1] * 16
        self.key, self.kind, self.a4, self.N, self.K, self.ws2 = key, kind_of(key), a4, N, K, ws2
        self.epi = me.EPI_SWIGLU if self.kind == 'gu' else me.EPI_SOFTCAP if self.kind == 'lm_head' else me.EPI_PLAIN
        cd, sd = codes.to(dev), torch.from_numpy(np.ascontiguousarray(S)).to(dev)
        self.pw, self.ps = torch.empty_like(cd), torch.empty_like(sd)
        mp, half = (me.ROWS_SWIGLU, N // 2) if swiglu else (me.ROWS_PLAIN, 0)
        ops.repack(cd, self.pw, me.REPACK_W4A4 if a4 else me.REPACK_W4A16, K, mp, half)
        ops.repack(sd, self.ps, me.REPACK_W4A4_SCALES if a4 else me.REPACK_W4A16_SCALES, K, mp, half)
        torch.cuda.synchronize()
        if rec is None:
            rec, base, _ = scale4.encode(S, a4, swiglu)
        self.rec, self.base = torch.from_numpy(rec).to(dev), torch.from_numpy(base).to(dev)
        self.bad = torch.zeros(1, dtype=torch.int32, device=dev)
        ops.scale4_check(self.rec, self.base, self.ps, int(a4), K, self.bad)
        torch.cuda.synchronize()
        self.nbad = int(self.bad.item())
        if self.nbad == 0:
            ops.scale4_link(self.pw, self.ps, self.rec, self.base, int(a4), K)
        nib = np.concatenate([rec.reshape(-1, 36)[:, :32] & 15, rec.reshape(-1, 36)[:, :32] >> 4], -1)
        self.over = float(((nib == 15).sum(-1) > kref.S4_ESC).mean())
        self.bytes_old = N * K // 2 + N * K // 16
        self.bytes_new = N * K // 2 + rec.size + base.size + int(self.over * rec.size / 36) * 64


def real_mats(ops, me, dev, layers, sc):
    import model
    w = model.Weights(MODEL)
    for key, names, a4, sw in scale4.matrices(52):
        if key != 'lm_head' and not any(f'.layers.{i}.' in key for i in layers):
            continue
        codes = torch.cat([w.get(n + '.weight') for n in names])
        S = np.concatenate([w.get(n + '.weight_scale').view(U8).numpy() for n in names])
        rec, base = sc.get(key)
        ws2 = 0.01 if key == 'lm_head' else 0.004
        yield Mat(ops, me, dev, key, codes, S, a4, sw, ws2, rec, base)


def synth_mats(ops, me, dev):
    """Adversarial scales: 'wide' (uniform 40..126: most records overflow), 'edge' (every scale on b-1 / b / b+14 /
    b+15 of its row's window)."""
    g = np.random.default_rng(3)
    out = []
    for kind, (N, K, a4, sw, key) in [(k, s) for k in ('wide', 'edge') for s in (
            (1024, 2048, True, True, 'synth.mlp.gate_proj+up'), (512, 4096, True, False, 'synth.mlp.down_proj'),
            (512, 2048, False, False, 'synth.self_attn.o_proj'))]:
        if kind == 'wide':
            S = g.integers(40, 127, (N, K // 16))
        else:
            S = g.integers(60, 100, (N, 1)) + g.choice([-1, 0, 14, 15], (N, K // 16))
        codes = torch.from_numpy(g.integers(0, 256, (N, K // 2)).astype(np.uint8))
        out.append(Mat(ops, me, dev, f'{key} {kind}', codes, S.astype(np.uint8), a4, sw, 0.004))
    return out


class Bufs:
    """Random activations per (K, T) (allocated before any graph capture) and output space."""

    def __init__(self, dev, Nmax, Tmax=64):
        self.dev, self.Tmax, self.act = dev, Tmax, {}
        self.gs = torch.full((Tmax,), 0.5, device=dev)
        self.out = torch.empty(Tmax * Nmax, device=dev)
        self.amax = torch.empty(Tmax * Nmax // 256 + 1, device=dev)

    def get(self, K, T):
        if (K, T) not in self.act:
            g = torch.Generator(device='cpu').manual_seed(K)
            a = torch.randint(0, 256, (self.Tmax, K // 2), generator=g, dtype=U8)
            as_ = torch.randint(0x10, 0x40, (self.Tmax, K // 16), generator=g, dtype=U8)
            x = torch.randn(self.Tmax, K, generator=g).to(BF)
            self.act[K, T] = tuple(t[:T].contiguous().to(self.dev) for t in (a, as_, x))
        return self.act[K, T]


def gemm(ops, m, b, T, variant):
    K, N = m.K, m.N
    a, as_, x = b.get(K, T)
    if m.a4:
        if m.epi == 1:
            out = b.out[:T * N // 4].view(BF).view(T, N // 2)
            amax = b.amax[:T * N // 256].view(T, N // 256)
        else:
            out, amax = b.out[:T * N].view(T, N), None
        ops.gemm_w4a4(m.pw, m.ps, a, as_, b.gs[:T], m.ws2, m.epi, out, amax, variant)
        return (out, amax)
    out = b.out[:T * N].view(T, N)
    ops.gemm_w4a16(m.pw, m.ps, x, m.ws2, 20.0 if m.epi == 2 else 0.0, m.epi, None, out, variant)
    return (out,)


def variants_for(m, me):
    vt = {}
    try:
        with open(os.path.join(ROOT, 'data', 'gemm_variants.json')) as f:
            vt = json.load(f).get('variants', {})
    except (OSError, ValueError):
        pass
    vs = {me.GEMM_DECODE, me.GEMM_DECODE | 64, me.GEMM_DECODE | 16, me.GEMM_DECODE | 32, me.GEMM_DECODE | 16 | 64,
          me.GEMM_SKINNY}
    vs |= {int(v) for k, v in vt.items() if k.split(':')[0] == m.kind}
    return sorted(vs)


def step_check(ctx):
    ops, me, dev = ctx['ops'], ctx['me'], ctx['dev']
    import model
    w = model.Weights(MODEL)
    sc = ctx['sc']
    n, bad, t0 = 0, [], time.time()
    for key, names, a4, sw in scale4.matrices(52):  # every matrix, one at a time (scales only: the check reads ws)
        S = np.concatenate([w.get(nm + '.weight_scale').view(U8).numpy() for nm in names])
        N, K = S.shape[0], S.shape[1] * 16
        sd = torch.from_numpy(S).to(dev)
        ps = torch.empty_like(sd)
        mp, half = (me.ROWS_SWIGLU, N // 2) if sw else (me.ROWS_PLAIN, 0)
        ops.repack(sd, ps, me.REPACK_W4A4_SCALES if a4 else me.REPACK_W4A16_SCALES, K, mp, half)
        rec, base = (torch.from_numpy(x).to(dev) for x in sc.get(key))
        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        ops.scale4_check(rec, base, ps, int(a4), K, cnt)
        if int(cnt.item()):
            bad.append((key, int(cnt.item())))
        if key == 'lm_head':  # a wrong base must be caught
            base[0] ^= 1
            cnt.zero_()
            ops.scale4_check(rec, base, ps, int(a4), K, cnt)
            if int(cnt.item()) == 0:
                bad.append(('lm_head corrupted record not caught', 0))
        n += 1
    return not bad, dict(matrices=n, bad=bad, seconds=round(time.time() - t0, 1))


def step_matrix(ctx):
    ops, me, dev = ctx['ops'], ctx['me'], ctx['dev']
    mats = list(real_mats(ops, me, dev, (0, 25, 51), ctx['sc'])) + synth_mats(ops, me, dev)
    b = Bufs(dev, 202048)
    fails, n = [], 0
    for m in mats:
        if m.nbad:
            fails.append(f'{m.key}: scale4_check {m.nbad}')
            continue
        for v in variants_for(m, me):
            for T in TS:
                for extra in ([{}] + ([dict(MG_SKINNY=0)] if T > 16 else [])):
                    with env(MG_SCALE4=0, **extra):
                        want = [t.clone() if t is not None else None for t in gemm(ops, m, b, T, v)]
                    with env(MG_SCALE4=1, **extra):
                        got = gemm(ops, m, b, T, v)
                    torch.cuda.synchronize()
                    n += 1
                    if not all(g is None or torch.equal(g, w_) for g, w_ in zip(got, want)):
                        fails.append(f'{m.key} T={T} v={v} {extra}')
        # the scale4 kernel really ran: with every base off by one the outputs change (restored after)
        m.base.add_(1)
        for T in (1, 16, 32):
            with env(MG_SCALE4=0):
                want = [t.clone() if t is not None else None for t in gemm(ops, m, b, T, me.GEMM_DECODE)]
            with env(MG_SCALE4=1):
                got = gemm(ops, m, b, T, me.GEMM_DECODE)
            torch.cuda.synchronize()
            if m.over < 0.99 and torch.equal(got[0], want[0]):
                fails.append(f'{m.key} T={T}: MG_SCALE4=1 did not take the scale4 kernel')
        m.base.sub_(1)
        print(f'  {m.key[:70]:70s} overflow {m.over:.4f}: {"ok" if not fails else len(fails)}', flush=True)
    # xpf links (hints): gate|up -> down tail link, down -> next q|k|v|gate, MG_XPF=2, both compact
    by = {m.kind: m for m in mats if m.key.startswith('model.language_model.layers.0.')}
    if {'gu', 'down', 'qkvg'} <= set(by):
        ops.xpf_link(by['gu'].pw, by['down'].pw, by['down'].ps, by['down'].K, 1, 8, 1, 0)
        ops.xpf_link(by['down'].pw, by['qkvg'].pw, by['qkvg'].ps, by['qkvg'].K, 0, 32, 1, 0)
        for m in (by['gu'], by['down']):
            for T in (1, 16, 32):
                with env(MG_SCALE4=0, MG_XPF=0):
                    want = [t.clone() if t is not None else None for t in gemm(ops, m, b, T, me.GEMM_DECODE)]
                with env(MG_SCALE4=1, MG_XPF=2):
                    got = gemm(ops, m, b, T, me.GEMM_DECODE)
                torch.cuda.synchronize()
                n += 1
                if not all(g is None or torch.equal(g, w_) for g, w_ in zip(got, want)):
                    fails.append(f'xpf {m.key} T={T}')
        ops.xpf_clear()
    ctx['mats'] = [m for m in mats if not m.key.startswith('synth')]
    return not fails, dict(cases=n, fails=fails[:50], overflow={m.key[-40:]: round(m.over, 4) for m in mats})


def step_bench(ctx):
    ops, me, dev = ctx['ops'], ctx['me'], ctx['dev']
    mats = ctx.get('mats') or list(real_mats(ops, me, dev, (25,), ctx['sc']))
    b = Bufs(dev, 202048)
    bn, rows, proj = Bench(dev), [], {}
    seen = set()
    for m in mats:
        if m.kind in seen:
            continue
        seen.add(m.kind)
        var = {}
        try:
            with open(os.path.join(ROOT, 'data', 'gemm_variants.json')) as f:
                var = json.load(f).get('variants', {})
        except (OSError, ValueError):
            pass
        for T in (1, 4, 16, 32, 64):
            nt = 8 if T <= 8 else 16 if T <= 16 else 32 if T <= 32 else 64
            v = int(var.get(f'{m.kind}:{nt}', me.GEMM_DECODE))
            r = dict(kind=m.kind, T=T, variant=v)
            for nm, s4 in (('old', 0), ('scale4', 1)):
                with env(MG_SCALE4=s4):
                    r[nm] = round(bn.us(lambda: gemm(ops, m, b, T, v), True), 2)
            r['tbs_old'] = round(m.bytes_old / r['old'] / 1e6, 3)
            r['tbs_scale4_eff'] = round(m.bytes_old / r['scale4'] / 1e6, 3)
            r['bytes_saving'] = round(1 - m.bytes_new / m.bytes_old, 4)
            r['time_saving'] = round(1 - r['scale4'] / r['old'], 4)
            rows.append(r)
            print(f'  {m.kind:8s} T={T:2d} v={v:3d}: old {r["old"]:8.2f} us -> scale4 {r["scale4"]:8.2f} us '
                  f'({100 * r["time_saving"]:+.1f}%, bytes {100 * r["bytes_saving"]:.1f}%)', flush=True)
            if T in (1, 16):
                proj.setdefault(T, 0.0)
                proj[T] += (r['old'] - r['scale4']) * (1 if m.kind == 'lm_head' else 52)
    for T, us in proj.items():
        print(f'  projected decode step saving at T={T}: {us / 1e3:.3f} ms (52 layers + lm_head, GEMMs alone)')
    with open(OUT, 'w') as f:
        json.dump(dict(rows=rows, projected_step_saving_ms={str(k): round(v / 1e3, 3) for k, v in proj.items()}), f,
                  indent=1)
    return True, dict(rows=len(rows), projected_ms={k: round(v / 1e3, 3) for k, v in proj.items()})


STEPS = [('check', step_check), ('matrix', step_matrix), ('bench', step_bench)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-k', nargs='*')
    a = ap.parse_args()
    try:
        import musegine_ext as me
        if me.load_error() is not None or not torch.cuda.is_available():
            raise RuntimeError(me.load_error() or 'no GPU')
    except Exception as e:  # noqa: BLE001
        print(f'SKIP: {e}')
        return 0
    path = scale4.default_path(MODEL)
    if not os.path.exists(path):
        print(f'FAIL: no sidecar at {path} (run scale4.py {MODEL})')
        return 1
    ctx = dict(ops=me.ops, me=me, dev=torch.device('cuda'), sc=scale4.Sidecar(path))
    res, ok_all = {}, True
    for name, fn in STEPS:
        if a.k and name not in a.k:
            continue
        t0 = time.time()
        try:
            with torch.no_grad():
                ok, r = fn(ctx)
        except Exception:  # noqa: BLE001
            ok, r = False, dict(error=traceback.format_exc()[-3000:])
        r['seconds'] = round(time.time() - t0, 1)
        res[name] = dict(ok=ok, **r)
        ok_all &= ok
        print(f'[{"PASS" if ok else "FAIL"}] {name}: {json.dumps(r)[:1500]}', flush=True)
    with open(os.path.join(ROOT, 'data', 'window_scale4.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('ALL PASS' if ok_all else 'FAILED')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
