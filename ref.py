"""Reference fp32 forward of Muse Glimmer 1.5 30B (text, image, video): the oracle for every musegine kernel.

Plain torch, no speed tricks beyond chunking to bound memory. The math restates transformers' `muse_glimmer`
modeling code (Apache-2.0, Copyright the HuggingFace Team) at 35e0f8a, plus the two Glimmer 1.5 deltas from the
vLLM / SGLang reference PRs: `ij` position-embedding sampling in the ViT and the 2x2 average pool of video features
before the pixel shuffle. `oracle/level1.py` checks it layer by layer against transformers' own modules.

Weights are read through mmap from the safetensors files and dequantized exactly to fp32 one layer at a time:
NVFP4 (e2m1 codes x e4m3 per-16 scale x fp32 tensor scale), MXFP8 (e4m3 x e8m0 per-32 scale) or plain BF16, so the
same code runs Meta's NVFP4 package and its BF16 release.

Options (`Opts`) select how the NVFP4 package is executed:
- act:    MLP activation quantization (W4A4): "none", "dynamic" (trained: per-token global scale 2688 / row amax) or
          "static" (the package's calibrated `input_scale`).
- kv:     "bf16" or "nvfp4" (trained: the 13 global layers' K after qk-norm and V after v_proj, block 16 along
          head_dim, unit global scale).
- vit_act: "none" (MXFP8 weights only) or "mxfp8" (W8A8: inputs of the MXFP8 ViT linears quantized too).
- edit:   OpenUncensored's rank-1 edit, applied to the raw o_proj / down_proj output before the post-norm:
          y' = y - s v (v^T y). Loaded with `load_edit`; the file's bare `layers.N.B` vectors are never used.
"""

import json
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

# model constants (checked against config.json by Checkpoint.from_dir)
HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN = 6656, 52, 32, 2, 128, 19968
VOCAB, WINDOW, ROPE_THETA, QK_SCALE = 202048, 2048, 500000.0, 3.87
EPS, POST_EPS, OUT_MULT, SOFTCAP = 1e-5, 1e-8, 0.19611613513818404, 20.0
V_HIDDEN, V_LAYERS, V_HEADS, V_FFN, PATCH, MERGE, POS_SIDE, V_ROPE_THETA = 1536, 50, 16, 8960, 14, 2, 32, 10000.0
V_FULL = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49}
VIDEO_POOL = 2  # video_compression_ratio 4 = 2x2 average pool
IMAGE_PAD, VIDEO_PAD = 200092, 200091  # <|patch|>, <|video|>
LM, VT = "model.language_model.", "model.vision_tower."


def is_global(layer):
    return layer % 4 == 3  # full attention, NoPE


@dataclass
class Opts:
    act: str = "none"
    kv: str = "bf16"
    vit_act: str = "none"
    edit: dict = field(default_factory=dict)


TRAINED = dict(act="dynamic", kv="nvfp4")  # the QAT recipe "NVFP4w / NVFP4-MLP-a / NVFP4-unit-global-KV"

# ---------------------------------------------------------------------------------------------------------------------
# checkpoint access

_DTYPES = {
    "BF16": (np.uint16, torch.bfloat16),
    "F32": (np.float32, torch.float32),
    "F8_E4M3": (np.uint8, torch.float8_e4m3fn),
    "U8": (np.uint8, torch.uint8),
}
# e2m1 code -> value; bit 3 is the sign
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def read_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


class Checkpoint:
    """Tensors by name from a set of safetensors files, as zero-copy mmap views, plus exact fp32 dequantization."""

    def __init__(self, files):
        self.loc = {}
        for path in files:
            header, base = read_header(path)
            for name, meta in header.items():
                self.loc[name] = (path, base, meta)
        self._maps = {}

    @classmethod
    def from_dir(cls, path):
        with open(os.path.join(path, "config.json")) as f:
            check_config(json.load(f))
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            files = set(json.load(f)["weight_map"].values())
        return cls(sorted(os.path.join(path, f) for f in files))

    def __contains__(self, name):
        return name in self.loc

    def raw(self, name):
        path, base, meta = self.loc[name]
        np_dtype, dtype = _DTYPES[meta["dtype"]]
        if path not in self._maps:
            self._maps[path] = np.memmap(path, np.uint8, "r")
        start, end = meta["data_offsets"]
        array = self._maps[path][base + start : base + end].view(np_dtype).reshape(meta["shape"])
        with warnings.catch_warnings():  # read-only mmap; we never write through these views
            warnings.simplefilter("ignore")
            return torch.from_numpy(array).view(dtype)

    def f32(self, name):
        return self.raw(name).float()

    def opt(self, name):
        return self.f32(name) if name in self else None

    def linear(self, prefix, rows=None):
        """fp32 weight [out, in] of a linear layer (optionally only `rows`), dequantized from whatever format is stored."""
        w = self.raw(prefix + ".weight")
        if rows is not None:
            w = w[rows]
        if prefix + ".weight_scale_2" in self:  # NVFP4: two codes per byte, low nibble first
            scale = self.raw(prefix + ".weight_scale")
            scale = (scale if rows is None else scale[rows]).float()
            codes = torch.stack([w & 15, w >> 4], -1).flatten(-2).long()
            return E2M1[codes] * scale.repeat_interleave(16, -1) * self.f32(prefix + ".weight_scale_2")
        if prefix + ".weight_scale_inv" in self:  # MXFP8: e8m0 exponent per 32 inputs
            e = self.raw(prefix + ".weight_scale_inv")
            e = (e if rows is None else e[rows]).float()
            return w.float() * torch.exp2(e - 127).repeat_interleave(32, -1)
        return w.float()

    def nvfp4_scaled_bf16(self, prefix):
        """(W16, s): bf16 W16 with fp32 W = W16 * s exactly. An e2m1 code x e4m3 scale has <= 6 significant bits, so an
        NVFP4 matrix (lm_head) fits in bf16 without rounding; this halves its host memory vs fp32."""
        if prefix + ".weight_scale_2" not in self:
            return self.raw(prefix + ".weight"), 1.0
        out = torch.empty(self.loc[prefix + ".weight"][2]["shape"][0], HIDDEN, dtype=torch.bfloat16)
        w, sc = self.raw(prefix + ".weight"), self.raw(prefix + ".weight_scale")
        for i in range(0, len(out), 8192):
            codes = torch.stack([w[i : i + 8192] & 15, w[i : i + 8192] >> 4], -1).flatten(-2).long()
            out[i : i + 8192] = (E2M1[codes] * sc[i : i + 8192].float().repeat_interleave(16, -1)).bfloat16()
        return out, self.f32(prefix + ".weight_scale_2").item()


def check_config(c):
    t, v = c["text_config"], c["vision_config"]
    got = (t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"], t["num_key_value_heads"],
           t["head_dim"], t["intermediate_size"], t["vocab_size"], t["sliding_window"], t["qk_scale_factor"],
           t["rms_norm_eps"], t["post_norm_eps"], t["output_multiplier"], t["final_logit_softcapping"],
           v["hidden_size"], v["num_hidden_layers"], v["num_attention_heads"], v["intermediate_size"],
           v["patch_size"], v["merge_size"], v["pos_emb_height"], v["video_compression_ratio"], v["use_ij_pos_encoding"],
           c["image_token_id"], c["video_token_id"])
    want = (HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN, VOCAB, WINDOW, QK_SCALE, EPS, POST_EPS, OUT_MULT, SOFTCAP,
            V_HIDDEN, V_LAYERS, V_HEADS, V_FFN, PATCH, MERGE, POS_SIDE, VIDEO_POOL**2, True, IMAGE_PAD, VIDEO_PAD)
    assert got == want, (got, want)
    assert [i for i, x in enumerate(t["layer_types"]) if x == "full_attention"] == [i for i in range(LAYERS) if is_global(i)]
    assert all((th == 0) == is_global(i) for i, th in enumerate(t["layer_rope_theta"]))
    assert {i for i, x in enumerate(v["layer_types"]) if x == "full_attention"} == V_FULL


def load_edit(path=None):
    """{(layer, "attn"|"mlp"): (v [6656] fp32, s float)} from an abliteration_edit.safetensors file. Defaults to
    $MG_EDIT; unset means stock weights ({})."""
    path = path or os.environ.get("MG_EDIT")
    if not path:
        return {}
    from safetensors import safe_open

    out = {}
    with safe_open(path, "pt") as f:
        for name in f.keys():
            if name.startswith("V.layers.") and name.endswith(".V"):
                _, _, i, kind, _ = name.split(".")
                v = f.get_tensor(name).float().flatten().contiguous()  # stored [6656, 1]
                out[(int(i), kind)] = (v, float(f.get_tensor(name[:-1] + "s").float()))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# quantization emulation


def e2m1_round(x):
    """Round to the nearest e2m1 value (0, .5, 1, 1.5, 2, 3, 4, 6), ties to even mantissa, saturating at 6."""
    a = x.abs()
    # midpoints between neighbors; a tie goes to the neighbor with an even mantissa: .25->0, .75->1, 1.25->1,
    # 1.75->2, 2.5->2, 3.5->4, 5->4
    q = torch.zeros_like(a)
    q = torch.where(a > 0.25, 0.5, q)
    q = torch.where(a >= 0.75, 1.0, q)
    q = torch.where(a > 1.25, 1.5, q)
    q = torch.where(a >= 1.75, 2.0, q)
    q = torch.where(a > 2.5, 3.0, q)
    q = torch.where(a >= 3.5, 4.0, q)
    q = torch.where(a > 5.0, 6.0, q)
    return q * x.sign()


def nvfp4_fake(x, global_scale):
    """Quantize-dequantize x [..., n] to NVFP4: blocks of 16 along the last dim, e4m3 block scale
    rtne(amax / 6 * global_scale) (saturating at 448), e2m1 codes rtne(x * global_scale / scale)."""
    shape = x.shape
    xb = x.reshape(*shape[:-1], -1, 16)
    gs = torch.as_tensor(global_scale, dtype=torch.float32)
    if gs.dim():
        gs = gs.reshape(*shape[:-1], 1, 1)
    scale = (xb.abs().amax(-1, keepdim=True) / 6 * gs).clamp(max=448).to(torch.float8_e4m3fn).float()
    q = e2m1_round(torch.where(scale > 0, xb * gs / scale, 0.0))
    return (q * scale / gs).reshape(shape)


def act_quant(x, mode, input_scale):
    """MLP input activations (W4A4). dynamic: per-token global scale 2688 / row amax; static: 1 / input_scale."""
    if mode == "none":
        return x
    if mode == "dynamic":
        return nvfp4_fake(x, 2688.0 / x.abs().amax(-1).clamp(min=1e-12))
    assert mode == "static", mode
    return nvfp4_fake(x, 1.0 / input_scale)


def mxfp8_fake(x):
    """Quantize-dequantize x [..., n] to MXFP8 (OCP): blocks of 32, e8m0 scale 2^(floor(log2 amax) - 8), e4m3 rtne."""
    shape = x.shape
    xb = x.reshape(*shape[:-1], -1, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.floor(torch.log2(amax.clamp(min=2.0**-127))) - 8)
    q = (xb / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape)


# ---------------------------------------------------------------------------------------------------------------------
# small pieces


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rotate_half(x):
    x1, x2 = x.chunk(2, -1)
    return torch.cat([-x2, x1], -1)


def rope(x, cos, sin):
    """NEOX (rotate-half) RoPE over the whole last dim; x [T, heads, d], cos/sin [T, d]."""
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


def text_rope(T):
    inv = 1.0 / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    f = torch.arange(T, dtype=torch.float32)[:, None] * inv
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


def attention(q, k, v, window=None, chunk=512):
    """Causal GQA attention in fp32. q [T, 32, d], k/v [T, 2, d]. With `window`, key t is visible to query p iff
    0 <= p - t < window."""
    T, d = q.shape[0], q.shape[-1]
    group = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)
    scale = d**-0.5
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        k0 = 0 if window is None else max(0, s - window + 1)
        p = torch.arange(s, e)[:, None]
        t = torch.arange(k0, e)[None]
        mask = (t <= p) if window is None else (t <= p) & (p - t < window)
        for h in range(k.shape[1]):
            qh = q[s:e, h * group : (h + 1) * group].transpose(0, 1)  # [g, c, d]
            sc = (qh @ k[k0:e, h].T) * scale
            sc = sc.masked_fill(~mask, float("-inf")).softmax(-1)
            out[s:e, h * group : (h + 1) * group] = (sc @ v[k0:e, h]).transpose(0, 1)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# text model


def load_layer(ckpt, layer):
    """fp32 weights of one decoder layer, keyed by short names."""
    p = f"{LM}layers.{layer}."
    W = {n: ckpt.linear(p + "self_attn." + n) for n in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")}
    W.update({"mlp." + n: ckpt.linear(p + "mlp." + n) for n in ("gate_proj", "up_proj", "down_proj")})
    for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        W[n] = ckpt.f32(p + n + ".weight")
    for n in ("gate_proj", "up_proj", "down_proj"):
        W["in_scale." + n] = ckpt.opt(p + f"mlp.{n}.input_scale")
    return W


def apply_edit(y, layer, kind, opts):
    e = opts.edit.get((layer, kind))
    if e is None:
        return y
    v, s = e
    return y - s * (y @ v)[:, None] * v


def run_layer(W, layer, x, opts, rope_cs=None, probe=None, mlp_chunk=1024):
    """One decoder layer on one sequence's residual stream x [T, 6656] (updated in place and returned).
    `probe(layer, kind, z)` sees every post-norm output z (what the layer adds to the residual)."""
    T = x.shape[0]
    h = rms(x, EPS) * (1 + W["input_layernorm"])
    q = (h @ W["q_proj"].T).view(T, HEADS, HEAD_DIM)
    k = (h @ W["k_proj"].T).view(T, KV_HEADS, HEAD_DIM)
    v = (h @ W["v_proj"].T).view(T, KV_HEADS, HEAD_DIM)
    gate = h @ W["gate_proj"].T
    q = rms(q, EPS) * QK_SCALE
    k = rms(k, EPS)
    if is_global(layer):
        if opts.kv == "nvfp4":
            k, v = nvfp4_fake(k, 1.0), nvfp4_fake(v, 1.0)
        a = attention(q, k, v)
    else:
        cos, sin = rope_cs if rope_cs is not None else text_rope(T)
        a = attention(rope(q, cos[:T], sin[:T]), rope(k, cos[:T], sin[:T]), v, window=WINDOW)
    y = (a.reshape(T, -1) * torch.sigmoid(gate)) @ W["o_proj"].T
    del q, k, v, gate, a, h
    z = rms(apply_edit(y, layer, "attn", opts), POST_EPS) * (1 + W["post_attention_layernorm"])
    if probe:
        probe(layer, "attn", z)
    x += z
    for s in range(0, T, mlp_chunk):
        xs = x[s : s + mlp_chunk]
        h = rms(xs, EPS) * (1 + W["pre_feedforward_layernorm"])
        hg = act_quant(h, opts.act, W["in_scale.gate_proj"])
        hu = hg if opts.act != "static" else act_quant(h, opts.act, W["in_scale.up_proj"])
        m = F.silu(hg @ W["mlp.gate_proj"].T) * (hu @ W["mlp.up_proj"].T)
        y = act_quant(m, opts.act, W["in_scale.down_proj"]) @ W["mlp.down_proj"].T
        z = rms(apply_edit(y, layer, "mlp", opts), POST_EPS) * (1 + W["post_feedforward_layernorm"])
        if probe:
            probe(layer, "mlp", z)
        xs += z
    return x


def embed(ckpt, ids, feats=None):
    """Token embeddings (dequantized rows + weightless RMSNorm) with media features scattered over the pads."""
    mm = (ids == IMAGE_PAD) | (ids == VIDEO_PAD)
    x = rms(ckpt.linear(LM + "embed_tokens", rows=torch.where(mm, 0, ids)), EPS)
    if feats is not None:
        assert int(mm.sum()) == len(feats), (int(mm.sum()), len(feats))
        x[mm] = feats
    return x


def final_hidden(ckpt, x):
    return rms(x, EPS) * ckpt.f32(LM + "norm.weight")  # plain gain w, not 1 + w


class LMHead:
    """lm_head kept as exact bf16 x scalar; logits = 20 tanh(h W^T * mult / 20) in fp32."""

    def __init__(self, ckpt):
        self.w, self.s = ckpt.nvfp4_scaled_bf16("lm_head")

    def __call__(self, h, chunk=32768):
        out = torch.empty(len(h), VOCAB)
        for i in range(0, VOCAB, chunk):
            out[:, i : i + chunk] = h @ self.w[i : i + chunk].float().T
        return SOFTCAP * torch.tanh(out * (self.s * OUT_MULT / SOFTCAP))


def forward(ckpt, ids, feats=None, opts=None, probe=None, layers=LAYERS):
    """Whole text forward for one sequence (teacher-forced): logits [T, VOCAB]. Streams one layer at a time."""
    opts = opts or Opts()
    x = embed(ckpt, ids, feats)
    cs = text_rope(len(ids))
    for i in range(layers):
        run_layer(load_layer(ckpt, i), i, x, opts, cs, probe)
    return LMHead(ckpt)(final_hidden(ckpt, x))


# ---------------------------------------------------------------------------------------------------------------------
# vision


def pos_embed_taps(h, w):
    """Bilinear (align_corners=False, zero padding) resampling of the 32x32 learned table to an (h, w) patch grid,
    sampled row-major (`ij`, Glimmer 1.5). Returns (indices [h*w, 4], weights [h*w, 4])."""

    def axis(n):
        c = (torch.arange(n, dtype=torch.float32) + 0.5) * (POS_SIDE / n) - 0.5
        lo = torch.floor(c)
        frac = c - lo
        lo = lo.long()
        taps = torch.stack([lo, lo + 1], -1)
        wts = torch.stack([1 - frac, frac], -1) * ((taps >= 0) & (taps < POS_SIDE))
        return taps.clamp(0, POS_SIDE - 1), wts

    th, wh = axis(h)
    tw, ww = axis(w)
    idx = th[:, None, :, None] * POS_SIDE + tw[None, :, None, :]  # [h, w, 2, 2]
    wt = wh[:, None, :, None] * ww[None, :, None, :]
    return idx.reshape(h * w, 4), wt.reshape(h * w, 4)


def vision_rope(h, w):
    """Axial 2-D RoPE over head_dim 96: positions (row + 1, col + 1), frequencies [w-part, h-part] duplicated NEOX-style."""
    inv = 1.0 / V_ROPE_THETA ** (torch.arange(0, 48, 2, dtype=torch.float32) / 48)
    rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    f = torch.cat([(cols.flatten() + 1).float()[:, None] * inv, (rows.flatten() + 1).float()[:, None] * inv], -1)
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


def vision_windows(h, w):
    """Index sets of the 32x32-patch windows of an (h, w) grid (raster order inside each window)."""
    idx = torch.arange(h * w).view(h, w)
    return [idx[i : i + POS_SIDE, j : j + POS_SIDE].flatten() for i in range(0, h, POS_SIDE) for j in range(0, w, POS_SIDE)]


def vit_linear(x, ckpt, prefix, opts, W=None):
    w = W if W is not None else ckpt.linear(prefix)
    if opts.vit_act == "mxfp8" and prefix + ".weight_scale_inv" in ckpt:
        x = mxfp8_fake(x)
    y = x @ w.T
    b = ckpt.opt(prefix + ".bias")
    return y if b is None else y + b


def vision_layer(ckpt, i, xs, grids, opts):
    """One ViT block over a list of frame groups xs[j] [h*w, 1536] (each group attends only within itself)."""
    p = f"{VT}layers.{i}."
    W = {n: ckpt.linear(p + n) for n in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2")}
    ln = {n: (ckpt.f32(p + n + ".weight"), ckpt.f32(p + n + ".bias")) for n in ("norm1", "norm2")}
    out = []
    for x, (h, w) in zip(xs, grids):
        n = F.layer_norm(x, (V_HIDDEN,), *ln["norm1"], eps=1e-5)
        q, k, v = (vit_linear(n, ckpt, p + "attn." + m, opts, W["attn." + m]).view(-1, V_HEADS, 96)
                   for m in ("q_proj", "k_proj", "v_proj"))
        cos, sin = vision_rope(h, w)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = torch.empty_like(q)
        for sel in ([torch.arange(h * w)] if i in V_FULL else vision_windows(h, w)):
            sc = (q[sel].transpose(0, 1) @ k[sel].permute(1, 2, 0)) * 96**-0.5  # [heads, n, n]
            a[sel] = (sc.softmax(-1) @ v[sel].transpose(0, 1)).transpose(0, 1)
        x = x + vit_linear(a.reshape(-1, V_HIDDEN), ckpt, p + "attn.proj", opts, W["attn.proj"])
        n = F.layer_norm(x, (V_HIDDEN,), *ln["norm2"], eps=1e-5)
        m = F.gelu(vit_linear(n, ckpt, p + "mlp.fc1", opts, W["mlp.fc1"]))
        out.append(x + vit_linear(m, ckpt, p + "mlp.fc2", opts, W["mlp.fc2"]))
    return out


def pixel_shuffle(x, h, w):
    """[h*w, d] -> [(h/2)*(w/2), 4d]: each 2x2 block becomes one row, channel-major (feature c of sub-patch j at 4c+j)."""
    d = x.shape[-1]
    x = x.view(h // MERGE, MERGE, w // MERGE, MERGE, d).permute(0, 2, 1, 3, 4).reshape(-1, MERGE * MERGE, d)
    return x.transpose(1, 2).reshape(-1, d * MERGE * MERGE)


def vision(ckpt, pixels, grid_thw, video, opts=None, keep=None):
    """LM-ready features for one image or video: pixels [t*h*w, 1176] from the processor, grid_thw (t, h, w) in
    patches. Returns [tokens, 6656]. `keep` (a dict) receives the ViT output before pooling/shuffle, for checks."""
    opts = opts or Opts()
    t, h, w = grid_thw
    hw = h * w
    pe = ckpt.f32(VT + "patch_embedder.patch_embedding.weight")
    idx, wt = pos_embed_taps(h, w)
    pos = (ckpt.f32(VT + "patch_embedder.position_embedding_table.weight")[idx] * wt[..., None]).sum(1)
    ln_pre = (ckpt.f32(VT + "ln_pre.weight"), ckpt.f32(VT + "ln_pre.bias"))
    xs = [F.layer_norm(pixels[j * hw : (j + 1) * hw].float() @ pe.T + pos, (V_HIDDEN,), *ln_pre, eps=1e-5)
          for j in range(t)]
    grids = [(h, w)] * t
    for i in range(V_LAYERS):
        xs = vision_layer(ckpt, i, xs, grids, opts)
    ln_post = (ckpt.f32(VT + "ln_post.weight"), ckpt.f32(VT + "ln_post.bias"))
    xs = [F.layer_norm(x, (V_HIDDEN,), *ln_post, eps=1e-5) for x in xs]
    if keep is not None:
        keep["vit"] = torch.cat(xs)
    if video:  # Glimmer 1.5: contiguous 2x2 average pool of the raster grid, then shuffle the pooled grid
        f = VIDEO_POOL
        xs = [x.view(h // f, f, w // f, f, V_HIDDEN).mean((1, 3)).reshape(-1, V_HIDDEN) for x in xs]
        h, w = h // f, w // f
    x = torch.cat([pixel_shuffle(x, h, w) for x in xs])
    x = F.gelu(x @ ckpt.linear("model.vision_adapter.fc1").T)
    x = F.gelu(x @ ckpt.linear("model.vision_adapter.fc2").T)
    x = x @ ckpt.linear("model.vision_projection").T
    return rms(x, EPS)


def media_features(ckpt, prompt, opts=None):
    """Features for all media of a prompt dict (keys "media": [(pixels, grid_thw, is_video), ...]) in order."""
    media = prompt.get("media") or []
    if not media:
        return None
    return torch.cat([vision(ckpt, px, g, vid, opts) for px, g, vid in media])


def tokens_for(grid_thw, video):
    t, h, w = grid_thw
    f = MERGE * (VIDEO_POOL if video else 1)
    return t * (h // f) * (w // f)

