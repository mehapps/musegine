"""scale4 (ARCHITECTURE §7 "scale4"): the offline converter and reader of the compact NVFP4 block-scale sidecar.

The decode GEMMs read each weight's e4m3 block scales (1/9 of a step's bytes). scale4 stores them as one 4-bit
nibble per scale relative to a per-row base, plus up to 4 escaped bytes per (16-row tile, 64-k step) record: 36 B
where the repacked scales take 64 B. The format and its decode are tests/kref.py scale4_*; the kernels
(csrc/scale4.cuh) rebuild the exact e4m3 bytes, so every GEMM output bit is unchanged. The checkpoint is never
modified: the sidecar is one safetensors-format file (default <model_dir>/scale4.bin, MG_SCALE4_PATH overrides; not
named *.safetensors, which checkpoint.headers and kvpool.weights_id would pick up), two tensors per decode matrix: '<key>.rec' (u8 [N / 16 * K / 64 * 36], index.h tile order) and '<key>.base' (u8 [N],
physical rows). model.Cuda links them when MG_SCALE4=1, after the GPU checks every record against the repacked scales.

    CUDA_VISIBLE_DEVICES= nice -n 19 .venv/bin/python scale4.py MODEL_DIR [--out PATH] [--report data/scale4.json]

Streams one matrix's scales at a time (scales only, never the codes): peak RSS ~1 GB (lm_head)."""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from tests import kref  # noqa: E402

LM = 'model.language_model.'
FORMAT = 'scale4-v1'


def matrices(layers):
    """[(key, names, a4, swiglu)]: model.Cuda._load's decode matrices (key = '+'.join(names))."""
    out = []
    for i in range(layers):
        p = f'{LM}layers.{i}.'
        qkvg = [p + 'self_attn.' + n for n in ('q_proj', 'k_proj', 'v_proj', 'gate_proj')]
        for names, a4, sw in ((qkvg, False, False),
                              ([p + 'self_attn.o_proj'], False, False),
                              ([p + 'mlp.gate_proj', p + 'mlp.up_proj'], True, True),
                              ([p + 'mlp.down_proj'], True, False)):
            out.append(('+'.join(names), names, a4, sw))
    out.append(('lm_head', ['lm_head'], False, False))
    return out


def physical(S, swiglu):
    """Logical scales u8 [N, K / 16] (rows concatenated) -> u8 [N / 16, K / 64, 16, 4] in physical (repacked) row
    order: index.h logical_row (identity, or the gate|up interleave)."""
    N = S.shape[0]
    if swiglu:
        pr = np.arange(N)
        nb, p = pr // 16, pr % 16
        S = S[np.where(p < 8, 8 * nb + p, N // 2 + 8 * nb + p - 8)]
    return S.reshape(N // 16, 16, -1, 4).transpose(0, 2, 1, 3)


def encode(S, a4, swiglu):
    """-> rec u8 [N / 16 * K / 64 * 36], base u8 [N], stats."""
    P = physical(S, swiglu)
    base = kref.scale4_base(P)
    rec = kref.scale4_encode(P, base, a4)
    b = base.astype(np.int64).reshape(P.shape[0], 1, 16, 1)
    d = P.astype(np.int64) - b
    esc = ((d < 0) | (d > 14)).sum((2, 3))
    n_full = S.size
    st = dict(N=int(S.shape[0]), K=int(S.shape[1] * 16), a4=bool(a4), full=n_full, compact=int(rec.size + base.size),
              esc_rate=round(float(esc.sum() / n_full), 5), overflow=round(float((esc > kref.S4_ESC).mean()), 5))
    # bytes a decode step reads: records + bases + the full 64 B of every overflow record (upper bound)
    st['read'] = int(st['compact'] + int((esc > kref.S4_ESC).sum()) * 64)
    st['saved'] = n_full - st['read']
    return rec.reshape(-1), base, st


def convert(model_dir, out, report=None, layers=None):
    import torch

    import model
    d = model.Dims.from_dir(model_dir)
    w = model.Weights(model_dir)
    mats = matrices(d.layers if layers is None else layers)
    shapes = {}
    for key, names, a4, sw in mats:
        sh = [w.loc[n + '.weight_scale'][2]['shape'] for n in names]
        N, KB = sum(s[0] for s in sh), sh[0][1]
        assert all(s[1] == KB for s in sh) and N % 16 == 0 and (KB * 16) % 256 == 0, key
        shapes[key] = (N, KB * 16)
    # header first (sizes are known from the shapes), then each matrix's tensors in order
    hdr, off = {'__metadata__': {'format': FORMAT, 'esc': str(kref.S4_ESC), 'rec': str(kref.S4_REC)}}, 0
    for key, *_ in mats:
        N, K = shapes[key]
        for nm, n in (('rec', N // 16 * (K // 64) * kref.S4_REC), ('base', N)):
            hdr[f'{key}.{nm}'] = dict(dtype='U8', shape=[n], data_offsets=[off, off + n])
            off += n
    hb = json.dumps(hdr).encode()
    hb += b' ' * (-len(hb) % 8)
    tmp = out + '.tmp'
    stats, t0 = {}, time.time()
    with open(tmp, 'wb') as f:
        f.write(struct.pack('<Q', len(hb)) + hb)
        for key, names, a4, sw in mats:
            S = np.concatenate([w.get(n + '.weight_scale').view(torch.uint8).numpy() for n in names])
            rec, base, st = encode(S, a4, sw)
            assert rec.size == hdr[key + '.rec']['shape'][0]
            f.write(rec.tobytes())
            f.write(base.tobytes())
            stats[key] = st
            print(f'{key[:60]:60s} N {st["N"]:6d} K {st["K"]:5d} esc {st["esc_rate"]:.4f} over {st["overflow"]:.4f} '
                  f'saved {st["saved"] / 1e6:7.2f} MB of {st["full"] / 1e6:7.2f} ({time.time() - t0:.0f} s)',
                  flush=True)
    os.replace(tmp, out)
    summ = summarize(stats)
    print(json.dumps(summ, indent=1))
    if report:
        with open(report, 'w') as f:
            json.dump(dict(summary=summ, matrices=stats), f, indent=1)
    return stats


def kind_of(key):
    return 'lm_head' if key == 'lm_head' else ('qkvg' if 'q_proj' in key else 'o' if 'o_proj' in key else
                                              'gu' if 'gate_proj+' in key else 'down')


def summarize(stats):
    out = {}
    for key, st in stats.items():
        k = out.setdefault(kind_of(key), dict(full=0, read=0, saved=0, codes=0))
        for f in ('full', 'read', 'saved'):
            k[f] += st[f]
        k['codes'] += st['N'] * st['K'] // 2
    tot = dict(full=0, read=0, saved=0, codes=0)
    for k in out.values():
        for f in tot:
            tot[f] += k[f]
        k['scale_saving'] = round(k['saved'] / k['full'], 4)
        k['step_saving'] = round(k['saved'] / (k['full'] + k['codes']), 4)
    tot['scale_saving'] = round(tot['saved'] / tot['full'], 4)
    tot['step_saving'] = round(tot['saved'] / (tot['full'] + tot['codes']), 4)
    out['total'] = tot
    return out


class Sidecar:
    """Reader: get(key) -> (rec, base) u8 numpy, or None when the file lacks the matrix."""

    def __init__(self, path):
        with open(path, 'rb') as f:
            (n,) = struct.unpack('<Q', f.read(8))
            self.hdr = json.loads(f.read(n))
        meta = self.hdr.pop('__metadata__', {})
        if meta.get('format') != FORMAT or int(meta.get('rec', 0)) != kref.S4_REC:
            raise ValueError(f'{path}: not a {FORMAT} sidecar ({meta})')
        self.path, self.base = path, 8 + n

    def _get(self, name):
        a, b = self.hdr[name]['data_offsets']
        return np.fromfile(self.path, dtype=np.uint8, count=b - a, offset=self.base + a)

    def get(self, key):
        if key + '.rec' not in self.hdr:
            return None
        return self._get(key + '.rec'), self._get(key + '.base')


def default_path(model_dir):
    return os.environ.get('MG_SCALE4_PATH') or os.path.join(model_dir, 'scale4.bin')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--out')
    ap.add_argument('--report')
    ap.add_argument('--layers', type=int, help='first n layers only (+ lm_head): a quick look')
    a = ap.parse_args()
    convert(a.model_dir, a.out or default_path(a.model_dir), a.report, a.layers)


if __name__ == '__main__':
    main()
