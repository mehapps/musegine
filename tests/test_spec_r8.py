"""spec r8, CPU: the skinny-M GEMMs' data movement (csrc/skinny.cuh) and the 64-row tree pieces, without a GPU.
- w4a4_skinny: the activation stage every thread fills (cp.async 16 B pieces) and the b0 / b1 / sb words every lane
  reads from it equal the words w4a4_decode loads from global memory for the same (token, k-step), every read byte was
  written for that stage, and the reads are bank-conflict-free (so the MMA operands, hence the bits, are decode's).
- w4a16_skinny: the G token groups of a row block cover every token once, each lane's x rows are decode's.
Run with CUDA_VISIBLE_DEVICES= (nothing here opens a CUDA context)."""

import math

import numpy as np
import pytest

KC = 8                       # csrc/skinny.cuh SK_KC
CS, SS = 32 * KC + 16, 4 * (KC + 4)


def _fill(act, asc, T, K, NT, c, nthreads):
    """skinny.cuh fill(c, buf): -> smem bytes of one stage and the written mask."""
    TP = 8 * NT
    buf = np.zeros(TP * (CS + SS), np.uint8)
    wr = np.zeros_like(buf, bool)
    NC, NS = TP * 2 * KC, TP * (KC // 4)
    for tid in range(nthreads):
        for i in range(tid, NC + NS, nthreads):
            if i < NC:
                n, u = i // (2 * KC), i % (2 * KC)
                row = min(n, T - 1)
                src = act[row, c * KC * 32 + 16 * u:c * KC * 32 + 16 * u + 16]
                dst = n * CS + 16 * u
            else:
                k = i - NC
                n, u = k // (KC // 4), k % (KC // 4)
                row = min(n, T - 1)
                src = asc[row, c * KC * 4 + 16 * u:c * KC * 4 + 16 * u + 16]
                dst = TP * CS + n * SS + 16 * u
            assert dst % 16 == 0 and len(src) == 16
            assert not wr[dst:dst + 16].any(), 'two pieces on one smem chunk'
            buf[dst:dst + 16], wr[dst:dst + 16] = src, True
    return buf, wr


def _word(b, o):
    return int.from_bytes(bytes(b[o:o + 4]), 'little')


@pytest.mark.parametrize('NT,T,K,warps', [(4, 17, 1024, 2), (4, 32, 1024, 4), (8, 33, 1024, 16), (8, 64, 6656, 16),
                                          (8, 47, 1536, 2)])
def test_w4a4_skinny_stage_reads_equal_decode_loads(NT, T, K, warps):
    rng = np.random.default_rng(NT * 1000 + T)
    act = rng.integers(0, 256, (T, K // 2), dtype=np.uint8)    # codes [T, K / 2]
    asc = rng.integers(0, 256, (T, K // 16), dtype=np.uint8)   # scales [T, K / 16]
    KS = K // 64
    assert KS % KC == 0 and K % 256 == 0
    flat_a, flat_s = act.reshape(-1), asc.reshape(-1)
    TP = 8 * NT
    for c in range(KS // KC):
        buf, wr = _fill(act, asc, T, K, NT, c, warps * 32)
        for q8 in range(KC):
            s = c * KC + q8
            for j in range(NT):
                banks = {'b0': [], 'b1': [], 'sb': []}
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    row = min(8 * j + g, T - 1)   # w4a4_decode: aoff[j] = min(8 j + g, T - 1) * K / 16
                    aoff = row * (K // 16)
                    want = (_word(flat_a, aoff * 8 + 4 * t + s * 32), _word(flat_a, aoff * 8 + 4 * t + s * 32 + 16),
                            _word(flat_s, aoff + s * 4))
                    br = (8 * j + g) * CS + q8 * 32 + 4 * t
                    so = TP * CS + (8 * j + g) * SS + 4 * q8
                    got = (_word(buf, br), _word(buf, br + 16), _word(buf, so))
                    assert got == want, (c, q8, j, lane)
                    for o in (br, br + 16, so):
                        assert wr[o:o + 4].all()
                    banks['b0'].append((br // 4) % 32)
                    banks['b1'].append(((br + 16) // 4) % 32)
                    banks['sb'].append((so // 4, (so // 4) % 32))
                assert len(set(banks['b0'])) == 32 and len(set(banks['b1'])) == 32, 'b0 / b1 reads conflict-free'
                words = {}
                for w, b in banks['sb']:   # (lanes of a group read the same word: a broadcast)
                    words.setdefault(b, set()).add(w)
                assert all(len(v) == 1 for v in words.values()), 'sb reads conflict-free'


def test_w4a4_skinny_smem_fits():
    for NT in (4, 8):
        sm = 2 * 8 * NT * (CS + SS)
        assert sm <= 48 * 1024 and 2 * (sm + 1024) <= 102400, sm  # no opt-in; two CTAs per SM


def _sk_groups(tiles, nt, sms=170):
    """csrc/ops_gemm.cu sk_groups (no MG_SKINNY_G)."""
    best, bc = 1, 1e30
    G = 1
    while G <= nt:
        ng, u = nt // G, math.ceil(tiles * G / (4.0 * sms))
        c = u * max(104.0 * ng, 200.0 + 6.0 * ng) if u >= 2 else 344.0 + 104.0 * ng
        if c < bc - 1e-9:
            bc, best = c, G
        G *= 2
    return best


@pytest.mark.parametrize('N', [8704, 6656, 202048, 128])
@pytest.mark.parametrize('T', [17, 24, 32, 33, 48, 63, 64])
def test_w4a16_skinny_groups_cover_tokens_once(N, T):
    nt = 1 if T <= 8 else 2 if T <= 16 else 4 if T <= 32 else 8
    for G0 in sorted({1, 2, 4, 8, _sk_groups(N // 16, nt)}):
        if G0 > nt:
            continue
        ng = nt // G0
        G = (T + 8 * ng - 1) // (8 * ng)
        assert 1 <= G <= G0
        seen = {}
        for grp in range(G):
            tok0 = grp * 8 * ng
            assert tok0 < T, 'no empty group'
            for j in range(ng):
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    xrow = min(tok0 + 8 * j + g, T - 1)
                    for e in range(2):
                        tok = tok0 + 8 * j + 2 * t + e   # epilogue's stored column
                        if tok < T:
                            seen[tok] = seen.get(tok, 0) + 1
                    if tok0 + 8 * j + g < T:
                        assert xrow == tok0 + 8 * j + g  # the lane's B column is its own token's x row
        assert seen == {k: 8 for k in range(T)}  # every token stored once per row (8 lanes g: rows g, g + 8 each)


def test_sk_groups_picks():
    # q|k|v|gate (544 tiles), o_proj (416), lm_head (12,628): the model's picks at 32 / 64 rows
    assert _sk_groups(544, 4) == 2 and _sk_groups(416, 4) == 2
    assert _sk_groups(544, 8) == 2 and _sk_groups(416, 8) == 4 and _sk_groups(12628, 8) == 1  # (lm_head: many warps per sub-partition already)
