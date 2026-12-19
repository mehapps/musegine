"""CPU unit checks for ref.py's building blocks (no weights needed). Run: python tests/test_ref.py (or pytest)."""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ref  # noqa: E402

GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def test_e2m1_round_is_nearest_ties_even():
    x = torch.linspace(-8, 8, 64001)
    q = ref.e2m1_round(x)
    d = (x.abs()[:, None] - GRID).abs()
    best = d.min(1).values
    assert torch.all((q.abs()[:, None] == GRID).any(1))
    assert torch.all(((q.abs() - x.abs()).abs() <= best + 1e-6) | (x.abs() > 6))
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.75])
    assert ref.e2m1_round(ties).tolist() == [0, 1, 1, 2, 2, 4, 4, 6, -1]


def test_nvfp4_fake_grid():
    torch.manual_seed(0)
    x = torch.randn(4, 64) * 3
    y = ref.nvfp4_fake(x, 2688.0 / x.abs().amax(-1))
    assert (y - x).norm() / x.norm() < 0.15
    s = (x.view(4, 4, 16).abs().amax(-1, keepdim=True) / 6 * (2688.0 / x.abs().amax(-1)).view(4, 1, 1))
    s = s.to(torch.float8_e4m3fn).float() / (2688.0 / x.abs().amax(-1)).view(4, 1, 1)
    codes = y.view(4, 4, 16) / s
    assert torch.all((codes.abs().unsqueeze(-1) - GRID).abs().min(-1).values < 1e-5)


def test_mxfp8_fake():
    torch.manual_seed(0)
    x = torch.randn(3, 64)
    y = ref.mxfp8_fake(x)
    assert (y - x).norm() / x.norm() < 0.05


def test_attention_window_matches_loop():
    torch.manual_seed(0)
    T, W = 37, 5
    q, k, v = torch.randn(T, 4, 8), torch.randn(T, 2, 8), torch.randn(T, 2, 8)
    out = ref.attention(q, k, v, window=W, chunk=7)
    for p in range(T):
        for h in range(4):
            ts = [t for t in range(T) if t <= p and p - t < W]
            w = (q[p, h] @ k[ts, h // 2].T / 8**0.5).softmax(-1)
            assert torch.allclose(out[p, h], w @ v[ts, h // 2], atol=1e-5)


def test_pos_embed_taps_match_grid_sample():
    torch.manual_seed(0)
    table = torch.randn(ref.POS_SIDE * ref.POS_SIDE, 8)
    for h, w in [(32, 48), (16, 20), (7, 45)]:
        idx, wt = ref.pos_embed_taps(h, w)
        mine = (table[idx] * wt[..., None]).sum(1)
        gy = ((torch.arange(h) + 0.5) / h) * 2 - 1
        gx = ((torch.arange(w) + 0.5) / w) * 2 - 1
        grid = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1)[None]  # [1, h, w, (x, y)]
        img = table.T.reshape(1, 8, ref.POS_SIDE, ref.POS_SIDE)
        gs = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        assert torch.allclose(mine, gs[0].reshape(8, -1).T, atol=1e-5), (h, w)


def test_edit_removes_direction_after_postnorm():
    torch.manual_seed(0)
    r = torch.nn.functional.normalize(torch.randn(64), dim=0)
    gain = 1 + 0.1 * torch.randn(64)
    v = gain * r / (gain * r).norm()
    y = torch.randn(10, 64)
    opts = ref.Opts(edit={(0, "attn"): (v, 1.0)})
    z = ref.rms(ref.apply_edit(y, 0, "attn", opts), ref.POST_EPS) * gain
    assert ((z @ r).abs() / z.norm(dim=-1)).max() < 1e-6


def test_pixel_shuffle_layout():
    h, w, d = 4, 6, 3
    x = torch.arange(h * w * d, dtype=torch.float32).view(h * w, d)
    y = ref.pixel_shuffle(x, h, w)
    # row 0 = block (0,0) = patches 0, 1, w, w+1; feature c of sub-patch j sits at 4c + j
    for c in range(d):
        assert y[0, 4 * c : 4 * c + 4].tolist() == [x[0, c], x[1, c], x[w, c], x[w + 1, c]]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
