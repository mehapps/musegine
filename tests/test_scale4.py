"""scale4 (ARCHITECTURE §7 "scale4", MG_SCALE4): the compact block-scale format (tests/kref.py scale4_*), the
converter (scale4.py), the decode kernels' lane algorithm (csrc/scale4.cuh s4_word, emulated bit for bit here), and
the model wiring through the emulated ops (tests/kemu_scale4.py). The GPU side (every decode / skinny GEMM == the old
kernel bit for bit, scale4_check on the real sidecar) is tests/gpu_scale4.py."""
import os
import re

import numpy as np
import pytest

import scale4
from tests import kemu, kref, tiny

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scales(rng, N, K, kind):
    """Scale bytes [N, K / 16] shaped like the checkpoint's (a ~15-wide body per row plus tails), or adversarial."""
    if kind == 'real':
        mid = rng.integers(95, 115, (N, 1))
        s = mid + np.round(rng.normal(0, 3.5, (N, K // 16)))
        tail = rng.random((N, K // 16)) < 0.01
        s = np.where(tail, rng.integers(62, 127, (N, K // 16)), s)
    elif kind == 'wide':  # most records overflow
        s = rng.integers(40, 127, (N, K // 16))
    else:  # 'edge': every scale on a window edge or one past it
        b = rng.integers(60, 100, (N, 1))
        s = b + rng.choice([-1, 0, 14, 15], (N, K // 16))
    return np.clip(s, 1, 126).astype(np.uint8)


@pytest.mark.parametrize('a4', [True, False])
@pytest.mark.parametrize('kind', ['real', 'wide', 'edge'])
def test_roundtrip(a4, kind):
    rng = np.random.default_rng(1 + a4 + 7 * len(kind))
    N, K = 96, 1024
    S = _scales(rng, N, K, kind)
    P = scale4.physical(S, False)
    base = kref.scale4_base(P)
    rec = kref.scale4_encode(P, base, a4)
    assert np.array_equal(kref.scale4_decode(rec, base, P, a4), P)
    # only overflow records read the full scales: with them zeroed, every other record still decodes exactly
    nib = np.concatenate([rec[..., :32] & 15, rec[..., :32] >> 4], -1)
    over = (nib == 15).sum(-1) > kref.S4_ESC
    D = kref.scale4_decode(rec, base, np.zeros_like(P), a4)
    assert np.array_equal(D[~over], P[~over]) and not D[over].any()
    if kind == 'real':
        assert over.mean() < 0.15
    if kind == 'wide':
        assert over.mean() > 0.5


@pytest.mark.parametrize('a4,swiglu', [(True, False), (True, True), (False, False)])
def test_tiles_match_repack(a4, swiglu):
    """scale4.physical (converter, logical scales) == kref.scale4_tiles (the repacked bytes the kernels read), through
    csrc/index.h's repack (kemu.repack_np)."""
    rng = np.random.default_rng(5)
    N, K = 64, 1024
    S = rng.integers(0, 256, (N, K // 16)).astype(np.uint8)
    ws = kemu.repack_np(S, 1 if a4 else 3, K, int(swiglu), N // 2 if swiglu else 0)
    assert np.array_equal(kref.scale4_tiles(ws, N, K, a4), scale4.physical(S, swiglu))


# ------------------------------------------------------------------ csrc/scale4.cuh s4_word, lane by lane
def _byte_perm(a, b, s):
    v = (b << 32) | a
    return sum(((v >> (8 * ((s >> (4 * k)) & 7))) & 255) << (8 * k) for k in range(4))


def _popc(x):
    return bin(x).count('1')


def _sfa_row(L):
    return (L >> 2) + 8 * (L & 1)


def _device_words(rec, base_t, full_words, a4):
    """One record (u8 [36]) through s4_word as every lane of the warp runs it -> 32 scale words. base_t: the tile's
    16 base bytes; full_words: the lane words of the full scales (overflow)."""
    ONES = 0x01010101 if a4 else 0x0101
    NJ = 4 if a4 else 2
    esc = int.from_bytes(bytes(rec[32:36]), 'little')
    v, e, s = [], [], []
    for L in range(32):
        if a4:
            r = _sfa_row(L)
            x = int(rec[2 * r]) | (int(rec[2 * r + 1]) << 8)
            vv = _byte_perm(x, x >> 4, 0x5140) & 0x0F0F0F0F
            bw = int(base_t[r]) * 0x01010101
        else:
            x = int(rec[L])
            vv = (x & 0xF) | ((x & 0xF0) << 4)
            bw = int(base_t[L >> 2]) | (int(base_t[(L >> 2) + 8]) << 8)
        v.append(vv)
        e.append(((vv + ONES) >> 4) & ONES)
        s.append((vv + bw) & 0xFFFFFFFF)
    if not any(e):
        return s
    own = 0x33333333 if a4 else 0xFFFFFFFF
    ms = [sum(((e[L] >> (8 * j)) & 1) << L for L in range(32)) for j in range(NJ)]  # __ballot_sync
    tot = sum(_popc(m & own) for m in ms)
    out = []
    for L in range(32):
        if tot > kref.S4_ESC:
            out.append(full_words[L])
            continue
        before = own & ((1 << ((L & ~2) if a4 else L)) - 1)
        r = sum(_popc(m & before) for m in ms)
        w = s[L]
        for j in range(NJ):
            if (e[L] >> (8 * j)) & 1:
                w = (w & ~(0xFF << (8 * j))) | (((esc >> (8 * r)) & 0xFF) << (8 * j))
                r += 1
        out.append(w)
    return out


def _lane_words(D, a4):
    if a4:
        return [int.from_bytes(bytes(D[_sfa_row(L)]), 'little') for L in range(32)]
    return [int(D[L >> 2, L & 3]) | (int(D[(L >> 2) + 8, L & 3]) << 8) for L in range(32)]


@pytest.mark.parametrize('a4', [True, False])
def test_device_lane_algorithm(a4):
    """s4_word's spread / carry-free add / ballot ranks / overflow fallback == kref.scale4_decode, every lane, over
    records with 0..all escapes."""
    rng = np.random.default_rng(11 + a4)
    N, K = 32, 2048
    for kind in ('real', 'edge', 'wide'):
        S = _scales(rng, N, K, kind)
        P = scale4.physical(S, False)
        base = kref.scale4_base(P)
        rec = kref.scale4_encode(P, base, a4)
        for nb in range(P.shape[0]):
            for ks in range(P.shape[1]):
                want = _lane_words(P[nb, ks], a4)
                got = _device_words(rec[nb, ks], base[16 * nb:16 * nb + 16], want, a4)
                assert got == want, (kind, nb, ks)


# ---------------------------------------------------------------------------------------------- converter + wiring
def test_matrices_match_model_load():
    """scale4.matrices covers model.Cuda._load's decode matrices under the keys model.Cuda._scale4 looks up."""
    src = open(os.path.join(ROOT, 'model.py')).read()
    assert "self._scale4(names, pw, ps, a4, K)" in src and "'+'.join(names)" in src
    keys = [k for k, *_ in scale4.matrices(2)]
    assert len(keys) == 9 and keys[-1] == 'lm_head'
    assert keys[2] == 'model.language_model.layers.0.mlp.gate_proj+model.language_model.layers.0.mlp.up_proj'


def test_hooks_in_dispatch():
    """Every decode / skinny launch of gemm_w4a4 / gemm_w4a16 asks scale4 first (csrc/ops_gemm.cu)."""
    src = open(os.path.join(ROOT, 'csrc', 'ops_gemm.cu')).read()
    assert len(re.findall(r'scale4_w4a4\(p, int\(epi\), warps, s?pf, (true|false)\)\) return;', src)) == 2
    assert src.count('scale4_w4a16(p, int(epi), warps, pf, ') == 2


@pytest.mark.skipif(not os.path.isdir(tiny.REAL), reason='checkpoint (tokenizer/config) not downloaded')
def test_emu_links_and_rejects_stale(tmp_path, monkeypatch):
    """Tiny model: the converter's sidecar links every decode matrix (the emulated scale4_check finds every record
    exact); a sidecar with one wrong base byte leaves that matrix unlinked; MG_SCALE4=0 links nothing."""
    import model
    d, edit = tiny.make(str(tmp_path / 't'))
    st = scale4.convert(d, str(tmp_path / 's4.safetensors'))
    assert len(st) == 52 * 4 + 1 and all(v['saved'] > 0 for v in st.values())
    monkeypatch.setenv('MG_SCALE4_PATH', str(tmp_path / 's4.safetensors'))
    monkeypatch.setenv('MG_SCALE4', '1')
    m = model.Model(d, device='emu')
    cu = m.cuda
    assert cu.s4_bad == [] and len(cu.s4_keep) == 52 * 4 + 1 and len(cu.ops.s4_links) == 52 * 4 + 1
    assert cu.ops.calls.get('scale4_check') == 52 * 4 + 1
    # stale: flip one row's base of layer 3's down_proj
    sc = scale4.Sidecar(str(tmp_path / 's4.safetensors'))
    key = 'model.language_model.layers.3.mlp.down_proj'
    a, _ = sc.hdr[key + '.base']['data_offsets']
    with open(sc.path, 'r+b') as f:
        f.seek(sc.base + a)
        b = f.read(1)
        f.seek(sc.base + a)
        f.write(bytes([b[0] ^ 1]))
    m2 = model.Model(d, device='emu')
    assert m2.cuda.s4_bad == [key] and len(m2.cuda.ops.s4_links) == 52 * 4
    monkeypatch.setenv('MG_SCALE4', '0')
    m3 = model.Model(d, device='emu')
    assert not hasattr(m3.cuda, 's4') and m3.cuda.ops.calls.get('scale4_check') is None


def test_sidecar_rejects_other_format(tmp_path):
    p = tmp_path / 'x.safetensors'
    import json
    import struct
    h = json.dumps({'__metadata__': {'format': 'other'}}).encode()
    p.write_bytes(struct.pack('<Q', len(h)) + h)
    with pytest.raises(ValueError):
        scale4.Sidecar(str(p))
