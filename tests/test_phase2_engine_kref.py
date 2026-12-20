"""Phase 2, CPU: the kernel references (tests/kref.py) against ref.py's fp32 math and against their own contracts:
quantizers bit-exact vs ref, the fused edit vs the unfused projection (§10 level 3d), attention vs fp32 and its split
invariance, row-count independence of the torch GEMM, the sampler's noise and processing, KV page layout, ViT
pieces."""
import torch
import torch.nn.functional as F

import kvpool
import media
import ref
from tests import kref

torch.manual_seed(0)


def test_nvfp4_quant_matches_ref():
    x = torch.randn(7, 96) * torch.logspace(-3, 2, 7)[:, None]
    x[0, :16] = 0
    x[1, 3] = -1e-9
    for gs in (torch.tensor(1.0), kref.act_scale(x.abs().amax(-1))):
        c, s = kref.nvfp4_quant(x, gs)
        g = gs[:, None] if gs.dim() else gs
        assert torch.equal(kref.nvfp4_dequant(c, s) / g, ref.nvfp4_fake(x, gs))


def test_e2m1_codes_rounding_and_sign():
    q = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.1, -0.75, 0.0, -0.0])
    assert kref.e2m1_codes(q).tolist() == [0, 2, 2, 4, 4, 6, 6, 7, 8, 10, 0, 8]
    assert torch.equal(kref.E2M1[kref.e2m1_codes(q).long()].abs(), ref.e2m1_round(q).abs())
    c = torch.randint(0, 16, (5, 32), dtype=torch.uint8)
    assert torch.equal(kref.unpack(kref.pack(c)), c)


def test_rowsum_order():
    x = torch.randn(3, 512) * 1e3
    p = torch.stack([x[:, j] + x[:, j + 256] for j in range(256)], -1)
    while p.shape[-1] > 1:
        p = p[:, :p.shape[-1] // 2] + p[:, p.shape[-1] // 2:]
    assert torch.equal(kref.rowsum(x), p[:, 0])
    y = torch.randn(2, 128)
    assert torch.allclose(kref.rowsum(y), y.sum(-1), atol=1e-4)


def test_mm_row_count_independent():
    a, b = torch.randn(70, 512).bfloat16().float(), torch.randn(512, 300)
    full = kref.mm(a, b)
    for M in (1, 2, 3, 4, 5, 9, 33, 64):
        assert torch.equal(kref.mm(a[3:3 + M], b), full[3:3 + M]), M


def test_fused_edit_equals_projection():
    H = 6656
    y = torch.randn(5, H) * 3
    v = torch.randn(H)
    v /= v.norm()
    gain = 1 + torch.randn(H) * 0.1
    x0 = torch.randn(5, H)
    x, z = kref.post_edit_residual(x0.clone(), y, kref.edit_partials(y, v), v, 1.0, gain, 1e-8)
    want = ref.rms(ref.apply_edit(y, 0, 'attn', ref.Opts(edit={(0, 'attn'): (v, 1.0)})), 1e-8) * gain
    assert ((z - want).norm() / want.norm()) < 1e-6
    assert torch.equal(x, x0 + z)
    assert (kref.edit_partials(y, v).sum(-1) - y @ v).abs().max() < 1e-3
    # the removed direction: v^T y' = 0 up to fp32 rounding (§3.4 invariant on the fused path)
    yp = z / gain
    assert ((yp @ v).abs() / yp.norm(dim=-1)).max() < 1e-6


def test_attention_vs_fp32_and_splits():
    T, W = 1300, 700
    q = torch.randn(T, 32, 128).bfloat16()
    k, v = torch.randn(T, 2, 128).bfloat16(), torch.randn(T, 2, 128).bfloat16()
    pos = torch.arange(T)
    for win in (None, W):
        got = kref.attention(q, pos, k, v, pos, window=win).float()
        want = ref.attention(q.float(), k.float(), v.float(), window=win)
        assert (got - want).norm() / want.norm() < 5e-3
        # chunked == whole: queries [600, 1300) alone, keys up to their own end
        part = kref.attention(q[600:], pos[600:], k, v, pos, window=win)
        assert torch.equal(part, got.bfloat16()[600:])
        one = kref.attention(q[999:1000], pos[999:1000], k[:1000], v[:1000], pos[:1000], window=win)
        assert torch.equal(one, got.bfloat16()[999:1000])
    g = torch.randn(T, 32 * 128).bfloat16()
    gated = kref.attention(q, pos, k, v, pos, gate=g).float().reshape(T, -1)
    want = ref.attention(q.float(), k.float(), v.float()).reshape(T, -1) * torch.sigmoid(g.float())
    assert (gated - want).norm() / want.norm() < 5e-3


def test_qkvg_epilogue_matches_ref():
    T, nh, nkv, hd = 9, 4, 2, 128
    acc = torch.randn(T, (2 * nh + 2 * nkv) * hd)
    pos = torch.arange(100, 100 + T)
    cos, sin = kref.rope_tables(pos, hd, 5e5)
    q, k, v, g = kref.qkvg_epilogue(acc, nh, nkv, hd, 3.87, 1e-5, cos, sin)
    rc, rs = ref.text_rope(200)
    qr = ref.rope(ref.rms(acc[:, :nh * hd].view(T, nh, hd), 1e-5) * 3.87, rc[pos], rs[pos])
    kr = ref.rope(ref.rms(acc[:, nh * hd:(nh + nkv) * hd].view(T, nkv, hd), 1e-5), rc[pos], rs[pos])
    assert (q.float() - qr).abs().max() < 0.02 * qr.abs().max() and (k - kr).abs().max() < 1e-5
    assert torch.equal(g, acc[:, -nh * hd:].bfloat16())


def test_w4a4_matches_ref_math():
    K, N = 256, 64
    w = torch.randn(N, K)
    ws2 = float(w.abs().amax()) / 2688
    wc, wsc = kref.nvfp4_quant(w, 1 / ws2)
    x = torch.randn(6, K)
    a, as_, gs = kref.prenorm_quant(x, torch.ones(K), 1e-5)
    got = kref.gemm_w4a4(a, as_, gs, wc, wsc, ws2)
    W = kref.nvfp4_dequant(wc, wsc) * ws2
    want = ref.act_quant(ref.rms(x, 1e-5), 'dynamic', None) @ W.T
    assert (got - want).norm() / want.norm() < 1e-5


def test_kv_page_layout():
    pool = kvpool.KVPool(1024, 'cpu', wid='t', cache_dir=None)
    tbl = pool.new_table()
    assert pool.reserve(tbl, 600)
    k, v = torch.randn(600, 2, 128), torch.randn(600, 2, 128)
    rows = kref.kv_page_write(k, v)
    full = {n: torch.zeros(600, kvpool.G, *x.shape[1:], dtype=x.dtype) for n, x in rows.items()}
    for n in full:
        full[n][:, 5] = rows[n]
        pool.put(tbl, n, 0, full[n])
    back = {n: pool.get(tbl, n, 0, 600)[:, 5] for n in rows}
    kk, vv = kref.kv_page_read(back)
    assert torch.equal(kk, ref.nvfp4_fake(k, 1.0)) and torch.equal(vv, ref.nvfp4_fake(v, 1.0))
    assert sum(x[0].numel() * x[0].element_size() for x in rows.values()) * kvpool.G == kvpool.KV_BYTES


def test_ring_and_snapshot():
    ring = torch.zeros(2112, 3, 2, 2, 128, dtype=torch.bfloat16)
    pos = torch.arange(3000)
    kv = torch.randn(3000, 2, 128)
    kref.kv_ring_write(ring, 1, pos, kv, -kv)
    win = kref.snapshot_copy(ring, 3000, 2048)
    assert torch.equal(win[:, 1, 0], kv[-2048:].bfloat16())
    ring2 = torch.zeros_like(ring)
    kref.snapshot_restore(ring2, win, 3000)
    assert torch.equal(kref.snapshot_copy(ring2, 3000, 2048), win)


def test_sampler():
    u = kref.gumbel_u(123, 5, 202048)
    assert u.max() < 1 and u.min() > 0 and torch.equal(u, kref.gumbel_u(123, 5, 202048))
    assert not torch.equal(u, kref.gumbel_u(123, 6, 202048))
    x = torch.randn(1000)
    assert kref.sample_pick(x, 0.0, None, 1, 0) == int(x.argmax())
    bits = torch.zeros(1000 // 32 + 1, dtype=torch.int32)
    bits[3] = 1 << 5  # only token 101
    xp = kref.process_logits(x, bits=bits)
    assert kref.sample_pick(xp, 1.0, kref.sample_threshold(xp, 1.0, 0.95, 64, 0.0), 9, 0) == 101
    xp = kref.process_logits(x, ban=(int(x.argmax()),))
    assert kref.sample_pick(xp, 0.0, None, 1, 0) != int(x.argmax())
    thr = kref.sample_threshold(x, 1.0, 1.0, 5, 0.0)
    picks = {kref.sample_pick(x, 1.0, thr, s, 0) for s in range(200)}
    assert picks <= set(x.topk(5).indices.tolist()) and len(picks) > 1
    c = torch.zeros(1000, dtype=torch.long)
    c[7] = 2
    y = kref.process_logits(x, counts=c, seen=torch.zeros(1000, dtype=torch.bool), freq=0.5, pres=1.0)
    assert torch.equal(y[7], x[7] - 2.0) and torch.equal(y[8], x[8])


def test_vit_pieces():
    x = torch.randn(2 * 8 * 6, 12)
    assert torch.allclose(kref.video_pool(x, 2, 8, 6), media.pool_video_features(x, (2, 8, 6)), atol=1e-6)
    y = torch.randn(8 * 6, 12)
    assert torch.equal(kref.pixel_shuffle(y, 8, 6), ref.pixel_shuffle(y, 8, 6))
    z = torch.randn(5, 1536) * 4 + 1
    w, b = torch.randn(1536), torch.randn(1536)
    assert torch.allclose(kref.layer_norm(z, w, b), F.layer_norm(z, (1536,), w, b, 1e-5), atol=1e-5)
    idx, wt = ref.pos_embed_taps(10, 14)
    table = torch.randn(1024, 16)
    px, pe = torch.randn(140, 1176), torch.randn(16, 1176)
    want = px @ pe.T + (table[idx] * wt[..., None]).sum(1)
    assert torch.allclose(kref.patch_embed(px, pe, table, idx, wt), want, atol=1e-4)


def test_drafter_pieces_match_dflash2():
    import dflash2
    y, coef, base = torch.randn(32, 64), torch.randn(32, 2, 4), torch.randn(2, 64)
    old = dflash2.NG, dflash2.H
    dflash2.NG, dflash2.H = 4, 64
    try:
        assert torch.equal(kref.drafter_conv(y, coef, base), dflash2.conv(y, coef, base))
    finally:
        dflash2.NG, dflash2.H = old
    for n in (40, 2100):  # context rows 0..n-1, anchor at p = n: (p + i) - t <= 2047 and the whole block
        q = torch.randn(16, 32, 128).bfloat16()
        kb, vb = torch.randn(16, 8, 128).bfloat16(), torch.randn(16, 8, 128).bfloat16()
        kc, vc = torch.randn(n, 8, 128).bfloat16(), torch.randn(n, 8, 128).bfloat16()
        qpos = n + torch.arange(16)
        got = kref.attention(q, qpos, torch.cat([kc, kb]), torch.cat([vc, vb]), torch.cat([torch.arange(n), qpos]),
                             window=2048, block=n).float()
        want = dflash2.Drafter._attend(q.float(), kb.float(), vb.float(), kc.float(), vc.float(), 0, torch.tensor([n]))
        assert (got - want).norm() / want.norm() < 5e-3, n
    x, w, pos = torch.randn(5, 8, 128), torch.randn(128), torch.arange(100, 105)
    want = dflash2.rope(dflash2.rms(x, w), pos)
    assert (kref.drafter_qk(x, w, pos) - want).abs().max() < 1e-4
    v, i = kref.selector_top(torch.randn(3, 1000))
    assert v.shape == (3, 16) and (v[:, :-1] >= v[:, 1:]).all()
