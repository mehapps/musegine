"""Torch references for musegine's CUDA kernels (ARCHITECTURE §6 #1-12): each function's docstring is the kernel's
contract (shapes, dtypes, layouts, rounding, reduction order); its body emulates that arithmetic in torch on the CPU.
model.py's torch path is built only from these functions, and window A checks every CUDA kernel against them (§10.4).

Conventions for every contract below
- fp32 = IEEE binary32, round-to-nearest-even (RTNE). bf16(x) = RTNE fp32 -> bf16. No `--use_fast_math`: where an
  operation order is given, the kernel uses `__fmul_rn` / `__fadd_rn` / `__fdiv_rn` / `__fsqrt_rn` so nvcc can't
  contract a multiply and an add into an FMA. "x / y" means IEEE division, never x * (1 / y).
- e4m3 = OCP float8 e4m3fn (max 448, no inf), converted RTNE with saturation (`cvt.rn.satfinite.e4m3x2.f32`).
  e2m1 = NVFP4 element: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, RTNE (ties to the even mantissa: .25->0, .75->1,
  1.25->1, 1.75->2, 2.5->2, 3.5->4, 5->4), saturating at 6; code = magnitude index | 8 if the sign bit of the value
  being rounded is set (so -0.1 -> code 8, "-0"), as `cvt.rn.satfinite.e2m1x2.f32` does. Packed two per byte, element
  2i in the low nibble.
- NVFP4 tensor [..., n]: codes u8 [..., n/2] + e4m3 scale per 16 consecutive elements [..., n/16] (+ an fp32 global).
  Weight value = e2m1(code) * e4m3(scale) * ws2 (ws2 = the checkpoint's `weight_scale_2`). e2m1 x e4m3 has <= 6
  significant bits, so it is exact in bf16; ws2 is applied in fp32 in the GEMM epilogue, never folded into the tile.
- R256 (canonical row reduction, bit-exact claims rely on it): a row of n fp32 values, lanes = 256 if n % 256 == 0
  else 32 (n % 32 == 0 required). Lane j sums elements j, j + lanes, j + 2 lanes, ... in that order (sequential fp32
  adds, starting from element j itself); then the lanes are halved: p[i] += p[i + lanes/2] for i < lanes/2, repeated
  down to p[0] += p[1] (= a warp xor-butterfly read at lane 0). `rowsum` below.
- GEMM accumulation is fp32 in any order (not bit-exact vs kref: judged within bf16-output error). A kernel's own
  result must not depend on the row count or on which rows share the launch (batched == alone, verify row == single
  row, chunked == whole): §6 kernel rules.
- Positions are absolute token positions (int64 on the host, int32 in kernels; < 2^24 so float(pos) is exact).

Model dimensions come from `Dims` in model.py (the real model: H 6656, 32 Q / 2 KV heads x 128, FFN 19968, 52 layers,
vocab 202048; vision width 1536, 16 heads x 96, FFN 8960). The functions are dimension-generic so the CPU tests can
run a tiny model with the same layout.

On the CPU, torch's fp32 matmul takes a different (GEMV) path below 5 rows and its result then differs in the last
bit, so `mm` pads the row count to a multiple of 8: every row's result is then independent of the row count, and the
torch path is itself batched == alone and chunked == whole, bit for bit (tests/test_phase2_engine.py)."""
import math
import os

import torch
import torch.nn.functional as F

F8 = torch.float8_e4m3fn
BF = torch.bfloat16
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
SPLIT = 512        # attention key split: keys are cut at absolute positions that are multiples of SPLIT
PART = 128         # edit / amax partial tile: output columns [128 j, 128 j + 128)
ACT_RANGE = 2688.0  # dynamic NVFP4 activation global scale = 2688 / row amax (= 448 * 6, the QAT recipe)
NCHUNK = 4096      # (torch only) weight rows dequantized at a time, bounds host memory


def f32(x):
    return torch.tensor(x, dtype=torch.float32)


def bf(x):
    """bf16(x) kept in fp32 storage (RTNE)."""
    return x.to(BF).float()


def mm(a, b):
    """fp32 a [M, K] @ b [K, N] with M padded to a multiple of 8 (see the module doc): row-count independent."""
    M = a.shape[0]
    pad = -M % 8 if M < 64 else 0
    if pad:
        a = torch.cat([a, a.new_zeros(pad, a.shape[1])])
    return (a @ b)[:M]


def rowsum(x):
    """R256 reduction of the last dim (module doc)."""
    n = x.shape[-1]
    lanes = 256 if n % 256 == 0 else 32
    assert n % lanes == 0, n
    p = x.reshape(*x.shape[:-1], n // lanes, lanes)
    acc = p[..., 0, :].clone()
    for i in range(1, n // lanes):
        acc = acc + p[..., i, :]
    while acc.shape[-1] > 1:
        h = acc.shape[-1] // 2
        acc = acc[..., :h] + acc[..., h:]
    return acc[..., 0]


def sqrt(z):
    """IEEE (correctly rounded) fp32 sqrt. torch's CPU fp32 sqrt is not (window A fix: 1 ulp off in ~19% of values on
    the dev box); a double sqrt rounded once to fp32 is."""
    return torch.sqrt(z.double()).float()


def rms_rsqrt(x, eps):
    """r = 1 / sqrt(R256(x * x) / n + eps), all fp32 (x * x rounded per element; IEEE sqrt and divisions)."""
    n = x.shape[-1]
    return 1.0 / sqrt(rowsum(x * x) / f32(n) + f32(eps))


# ------------------------------------------------------------------------------------------------ NVFP4 / MXFP8

def e2m1_codes(q):
    """fp32 q (already divided by its block scale) -> e2m1 codes u8 (module doc rounding and sign rule)."""
    a = q.abs()
    i = torch.zeros(q.shape, dtype=torch.uint8)
    for th, v, strict in ((0.25, 1, True), (0.75, 2, False), (1.25, 3, True), (1.75, 4, False), (2.5, 5, True),
                          (3.5, 6, False), (5.0, 7, True)):
        i = torch.where(a > th if strict else a >= th, torch.tensor(v, dtype=torch.uint8), i)
    return i | (torch.signbit(q).to(torch.uint8) << 3)


def e4m3(x):
    """fp32 x >= 0 -> e4m3 (RTNE, saturating at 448)."""
    return x.clamp(max=448.0).to(F8)


def pack(codes):
    c = codes.reshape(*codes.shape[:-1], -1, 2)
    return c[..., 0] | (c[..., 1] << 4)


def unpack(packed):
    return torch.stack([packed & 15, packed >> 4], -1).flatten(-2)


def nvfp4_quant(x, gs):
    """#5 / #12 NVFP4 quantization of x fp32 [..., n] (n % 16 == 0) with global scale gs (fp32 scalar or [...] per row).
    Block of 16: amax = max |x| (exact); scale = e4m3((amax / 6) * gs); q = (x * gs) / scale if scale > 0 else +0;
    code = e2m1(q). -> (codes packed u8 [..., n/2], scales e4m3 [..., n/16]). Bit-exact. (ref.nvfp4_fake returns
    nvfp4_dequant(...) / gs of this.)"""
    shape = x.shape
    xb = x.reshape(*shape[:-1], -1, 16)
    gs = torch.as_tensor(gs, dtype=torch.float32)
    g = gs.reshape(*gs.shape, 1, 1) if gs.dim() else gs
    sc = e4m3((xb.abs().amax(-1, keepdim=True) / f32(6.0)) * g)
    s = sc.float()
    q = torch.where(s > 0, (xb * g) / torch.where(s > 0, s, 1.0), 0.0)
    return pack(e2m1_codes(q).reshape(shape)), sc.reshape(*shape[:-1], -1)


def nvfp4_dequant(packed, scales):
    """codes [..., n/2] + e4m3 scales [..., n/16] -> fp32 e2m1(code) * scale (exact; times ws2 / 1 / gs is the
    consumer's)."""
    v = E2M1[unpack(packed).long()]
    return (v.reshape(*v.shape[:-1], -1, 16) * scales.float()[..., None]).reshape(v.shape)


def mxfp8_dequant(w, e8m0):
    """MXFP8 weight: e4m3 [N, K] x 2^(e - 127) per 32 inputs (e8m0 u8 [N, K/32]) -> fp32, exact (also exact in bf16)."""
    return (w.float().reshape(w.shape[0], -1, 32) * torch.exp2(e8m0.float() - 127)[..., None]).reshape(w.shape)


def act_scale(amax):
    """Dynamic per-token global scale: gs = 2688 / max(amax, 1e-12) (fp32, IEEE division)."""
    return f32(ACT_RANGE) / amax.clamp(min=1e-12)


# ------------------------------------------------------------------------------------------------ #5 glue

def embed_rows(packed, scales, ws2, eps):
    """#5 embedding gather + norm. packed/scales: the gathered embed_tokens rows (u8 [T, H/2], e4m3 [T, H/16]); ws2
    fp32. e = (e2m1 * scale) * ws2 (fp32, that order); x = e * rms_rsqrt(e, eps) (weightless RMSNorm, no gain).
    -> fp32 [T, H] (the residual stream). Bit-exact."""
    e = nvfp4_dequant(packed, scales) * f32(ws2)
    return e * rms_rsqrt(e, eps)[:, None]


def prenorm(x, gain, eps):
    """#5 pre-norm (prologue of #2): x fp32 [T, H] residual, gain fp32 [H] = fp32(1 + w) (computed once at load; final
    norm: w itself). h = (x * r) * gain with r = rms_rsqrt(x, eps); -> bf16(h) [T, H]. Bit-exact."""
    return ((x * rms_rsqrt(x, eps)[:, None]) * gain).to(BF)


def prenorm_quant(x, gain, eps):
    """#5 pre-FFN norm + NVFP4 act-quant (prologue of #1): h = (x * r) * gain in fp32 (as prenorm, not rounded to bf16),
    gs = act_scale(max |h| over the row), (codes, scales) = nvfp4_quant(h, gs). -> (codes u8 [T, H/2], scales e4m3
    [T, H/16], gs fp32 [T]). Bit-exact."""
    h = (x * rms_rsqrt(x, eps)[:, None]) * gain
    gs = act_scale(h.abs().amax(-1))
    return (*nvfp4_quant(h, gs), gs)


def post_edit_residual(x, y, cparts, v, s, gain, eps):
    """#5 post-norm + edit apply + residual (ARCHITECTURE §3.4; fused into the next GEMM's prologue at decode).
    x fp32 [T, H] residual (updated in place and returned), y fp32 [T, H] the writer's output (#1 down / #2 o_proj),
    cparts fp32 [T, H/128] its edit partials (or None: no edit), v fp32 [H] unit edit vector, s fp32, gain = fp32(1 + w)
    of the post-norm, eps 1e-8.
      c = cparts summed sequentially in tile order (((p0 + p1) + p2) + ...); t = s * c
      y' = y - t * v          (per element: __fsub_rn(y, __fmul_rn(t, v)))
      z  = (y' * rms_rsqrt(y', eps)) * gain
      x += z                  (fp32)
    Σy'² is reduced here from y' (R256), not from epilogue partials: the row is read anyway, and it avoids
    Σy² - c² cancellation (phase 2 change to §3.4). Bit-exact. Returns (x, z)."""
    if cparts is not None:
        c = cparts[:, 0].clone()
        for j in range(1, cparts.shape[1]):
            c = c + cparts[:, j]
        y = y - (f32(s) * c)[:, None] * v
    z = (y * rms_rsqrt(y, eps)[:, None]) * gain
    x += z
    return x, z


def edit_partials(y, v):
    """Edit partials of a writer epilogue (#1 down, #2 o_proj): y fp32 [T, H] (the stored output), v fp32 [H] ->
    fp32 [T, H/128]: tile j covers columns [128 j, 128 j + 128); lane l (32 lanes) owns columns 128 j + 4 l .. + 3 and
    sums ((v0 y0 + v1 y1) + v2 y2) + v3 y3 (separate __fmul_rn / __fadd_rn), then the 32 lanes are halved (R256's tree)
    to the tile's partial. Computed from the fp32 y the epilogue stores. Bit-exact."""
    T, H = y.shape
    p = (y * v).view(T, H // PART, 32, 4)
    acc = ((p[..., 0] + p[..., 1]) + p[..., 2]) + p[..., 3]
    while acc.shape[-1] > 1:
        h = acc.shape[-1] // 2
        acc = acc[..., :h] + acc[..., h:]
    return acc[..., 0]


def sigmoid(g):
    """1 / (1 + expf(-g)), fp32 (expf: CUDA's accurate expf, <= 1 ulp from torch.exp; not bit-exact)."""
    return 1.0 / (1.0 + torch.exp(-g))


def silu(g):
    """g / (1 + expf(-g)), fp32."""
    return g / (1.0 + torch.exp(-g))


# ------------------------------------------------------------------------------------------------ #2 / #7 W4A16

def gemm_w4a16(x, w, ws, ws2, rows=None):
    """#2 (decode, T <= 64, swap-AB) / #7 (prefill) / #11 (drafter, T = 16) W4A16 GEMM.
    x bf16 [T, K]; w NVFP4 codes u8 [N, K/2], ws e4m3 [N, K/16] (K % 16 == 0), ws2 fp32. -> fp32 [T, N]:
      out[t, n] = (Σ_k x[t, k] * W[n, k]) * ws2,   W = e2m1(code) * e4m3(scale), exact in bf16
    fp32 accumulation, any order; the ws2 multiply is the epilogue's single rounding. rows: only weight rows
    [a, b) (torch only). Shapes in use: q|k|v|gate 8704 x 6656 (one GEMM: the four share ws2), o_proj 6656 x 4096,
    lm_head 202048 x 6656 (+ #2c), ViT fc1 8960 x 1536 (bf16 in, + bias); drafter (T = 16): q 4096 x 6656, k|v
    1024 x 6656 each, o 6656 x 4096, gate|up 19968 x 6656 each, down 6656 x 19968 (W4A16 there), fc 6656 x 33280."""
    a, b = rows or (0, w.shape[0])
    xf = x.float()
    out = torch.empty(x.shape[0], b - a)
    for i in range(a, b, NCHUNK):
        j = min(b, i + NCHUNK)
        out[:, i - a:j - a] = mm(xf, nvfp4_dequant(w[i:j], ws[i:j]).T)
    return out * f32(ws2)


def act_quant8(x):
    """prefill perf r3 (MG_PROJ_FP8, default off): x bf16 [T, K] -> (x8 e4m3 [T, K], gs fp32 [T]) with
    gs = 448 / max(amax, 1e-12) per row (fp32 IEEE division), x8 = e4m3s(fp32(x) * gs). Bit-exact."""
    xf = x.float()
    gs = f32(448.0) / xf.abs().amax(-1).clamp(min=1e-12)
    return e4m3s(xf * gs[:, None]), gs


def w8_shift(ws):
    """The e4m3 range shift of an NVFP4 weight for gemm_w4a16_x8: the smallest wsh in 0..3 with 6 * max scale *
    2^-wsh <= 448 (any e4m3 scale <= 448: wsh 3 always fits)."""
    smax = float(ws.float().max())
    return next(w for w in range(4) if 6.0 * smax * 2.0 ** -w <= 448.0)


def gemm_w4a16_x8(x8, gs, w, ws, ws2, wsh, rows=None):
    """prefill perf r3 (MG_PROJ_FP8): #7 with e4m3 activations (act_quant8) and the weight rounded to e4m3:
      W8 = e4m3s(W * 2^-wsh), W = e2m1 * e4m3 scale (exact; the kernel forms it exactly in f16, then one RTNE cvt)
      out[t, n] = (Σ_k X8[t, k] W8[n, k]) * alpha[t],  alpha[t] = fp32(ws2 * 2^wsh) / gs[t]  (fp32 IEEE division)
    fp32 accumulation, any order (e4m3 products are exact in fp32). New numerics vs gemm_w4a16 (CPU, real weights:
    ~2.2-3.3% rel rms on q|k|v|gate), so decode (W4A16) != these prefill rows."""
    a, b = rows or (0, w.shape[0])
    xf = x8.float()
    out = torch.empty(x8.shape[0], b - a)
    for i in range(a, b, NCHUNK):
        j = min(b, i + NCHUNK)
        out[:, i - a:j - a] = mm(xf, e4m3s(nvfp4_dequant(w[i:j], ws[i:j]) * f32(2.0 ** -wsh)).float().T)
    return out * (f32(float(ws2) * 2.0 ** wsh) / gs)[:, None]


def qkvg_epilogue(acc, nh, nkv, hd, qk_scale, eps, cos=None, sin=None):
    """#2a q|k|v|gate epilogue. acc fp32 [T, (nh + 2 nkv) hd + nh hd] = the fused GEMM output (columns q | k | v | gate;
    an N-tile covers whole 128-wide heads). Per head (R256 over 128 = 32 lanes x 4):
      q = (q * rms_rsqrt(q, eps)) * qk_scale  (3.87 as fp32);  k = k * rms_rsqrt(k, eps)  (weightless qk-norm)
      sliding layers (cos/sin given): RoPE on q and k (rope below); global layers: none (NoPE)
    -> q bf16 [T, nh, hd]; k fp32 [T, nkv, hd]; v fp32 [T, nkv, hd]; gate bf16 [T, nh * hd] (pre-sigmoid).
    k / v go to the KV write: sliding -> bf16 ring (kv_ring_write), global -> NVFP4 pages (kv_page_write). Bit-exact
    given acc and cos / sin."""
    T = acc.shape[0]
    q, k, v, g = acc.split([nh * hd, nkv * hd, nkv * hd, nh * hd], -1)
    q, k, v = q.reshape(T, nh, hd), k.reshape(T, nkv, hd), v.reshape(T, nkv, hd).clone()
    q = (q * rms_rsqrt(q, eps)[..., None]) * f32(qk_scale)
    k = k * rms_rsqrt(k, eps)[..., None]
    if cos is not None:
        q, k = rope(q, cos, sin), rope(k, cos, sin)
    return q.to(BF), k, v, g.to(BF)


def rope_tables(pos, hd, theta):
    """cos / sin fp32 [T, hd] for positions pos (int64 [T]): inv = 1 / theta^(i / hd) for i = 0, 2, .., hd - 2 as torch
    computes it in fp32 (a table uploaded by the host, not recomputed on the device); angle = float(pos) * inv (fp32
    multiply); duplicated NEOX-style [a | a]; cos / sin: CUDA cosf / sinf (accurate; <= 1 ulp from torch, the only
    non-bit-exact step of the q|k epilogue)."""
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    a = pos.float()[:, None] * inv
    a = torch.cat([a, a], -1)
    return a.cos(), a.sin()


def rope(x, cos, sin):
    """NEOX rotate-half RoPE, fp32. x [T, heads, d], cos/sin [T, d]: for i < d/2 (x1 = x[i], x2 = x[i + d/2]):
    out[i] = x1 * c + (-(x2 * s)); out[i + d/2] = x2 * c + x1 * s (two products, then one add; bit-exact)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = cos[:, None], sin[:, None]
    return torch.cat([x1 * c[..., :h] + (-(x2 * s[..., :h])), x2 * c[..., h:] + x1 * s[..., h:]], -1)


def lm_head_softcap(h, w, ws, ws2, out_mult, softcap, rows=None):
    """#2c lm_head + output multiplier + softcap. h bf16 [T, H] (final norm output, prenorm with gain w);
    -> logits fp32 [T, V] = softcap * tanhf(acc * c), acc = Σ h W (fp32, any order), c = fp32(ws2 * out_mult / softcap)
    computed on the host in double then rounded once. tanhf: CUDA's accurate tanhf (not bit-exact)."""
    c = f32(float(ws2) * out_mult / softcap)
    a, b = rows or (0, w.shape[0])
    out = gemm_w4a16(h, w, ws, 1.0, (a, b))
    return f32(softcap) * torch.tanh(out * c)


# ------------------------------------------------------------------------------------------------ #1 / #6 W4A4

def gemm_w4a4(a, as_, gs, w, ws, ws2, rows=None):
    """#1 (decode, swap-AB, raw `mxf4nvf4` block-scaled MMA) / #6 (prefill, CUTLASS SM120 block-scaled) W4A4 GEMM.
    a: NVFP4 activations codes u8 [T, K/2], scales e4m3 [T, K/16], gs fp32 [T] (their global scale); w / ws / ws2 the
    NVFP4 weight. -> fp32 [T, N]: out[t, n] = (Σ_k A[t, k] W[n, k]) * alpha[t], A = e2m1 * e4m3 (exact), alpha[t] =
    ws2 / gs[t] (fp32 IEEE division, once per row). fp32 accumulation, any order."""
    r0, r1 = rows or (0, w.shape[0])
    A = nvfp4_dequant(a, as_)
    out = torch.empty(A.shape[0], r1 - r0)
    for i in range(r0, r1, NCHUNK):
        j = min(r1, i + NCHUNK)
        out[:, i - r0:j - r0] = mm(A, nvfp4_dequant(w[i:j], ws[i:j]).T)
    return out * (f32(ws2) / gs)[:, None]


def swiglu_epilogue(gu, ffn):
    """#1a / #6a gate|up epilogue: gu fp32 [T, 2 ffn] = the fused gate|up GEMM output (logically [gate | up]: the two
    weights share ws2; the kernel interleaves their rows at load so a tile holds both halves of each column).
      m = bf16(silu(gate) * up)          (silu: g / (1 + expf(-g)), then one fp32 multiply)
      amax partials: per row and 128-column tile of m, max |m| (exact)
    -> (m bf16 [T, ffn], amax fp32 [T, ffn / 128]). The down GEMM's prologue finishes the quant: down_act_quant.
    (Phase 2 change: the per-token global scale needs the whole row's amax, which no single gate|up tile has, so the
    epilogue stores bf16 m + partials instead of NVFP4 directly: 40 KB per row; 327 MB at an 8k-row prefill step.)"""
    g, u = gu[:, :ffn], gu[:, ffn:]
    m = (silu(g) * u).to(BF)
    return m, m.float().abs().reshape(len(m), -1, PART).amax(-1)


def down_act_quant(m, amax):
    """#1b prologue of the down GEMM: gs = act_scale(max over the partials), (codes, scales) = nvfp4_quant(fp32(m), gs).
    -> (codes u8 [T, ffn/2], scales e4m3 [T, ffn/16], gs fp32 [T]). Bit-exact."""
    gs = act_scale(amax.amax(-1))
    return (*nvfp4_quant(m.float(), gs), gs)


# ------------------------------------------------------------------------------------------------ #12 KV write, copies

def kv_page_write(k, v):
    """#12 global-layer KV write (epilogue of #2a): k (after qk-norm), v fp32 [T, nkv, hd] -> NVFP4 with global scale
    1.0: nvfp4_quant(x, 1.0) per 16 along head_dim. -> {'k': u8 [T, nkv, hd/2], 'ks': e4m3 [T, nkv, hd/16], 'v',
    'vs'}, the kvpool PAGE_LAYOUT rows of one layer. Token at position p goes to page slot tbl[p // 256] * 256 + p %
    256 (index math: kvpool.KVPool.put). Bit-exact."""
    k8, ks = nvfp4_quant(k, 1.0)
    v8, vs = nvfp4_quant(v, 1.0)
    return {'k': k8, 'ks': ks, 'v': v8, 'vs': vs}


def kv_page_read(rows):
    """Dequantize page rows {'k', 'ks', 'v', 'vs'} [n, nkv, ...] -> (k, v) fp32 [n, nkv, hd] (exact; bf16-exact)."""
    return nvfp4_dequant(rows['k'], rows['ks']), nvfp4_dequant(rows['v'], rows['vs'])


def ring_slot(pos, R):
    """Sliding ring slot of position pos: pos % R (R = 2112 = 2048 + 64 verify rows)."""
    return pos % R


def kv_ring_write(ring, layer, pos, k, v):
    """#12 sliding KV write: ring bf16 [R, n_sliding, 2, nkv, hd] (K post-RoPE, V); rows of positions pos (int64 [T])
    -> slots pos % R. k / v fp32 -> bf16. A prefill chunk writes only its last min(T, R) positions (its attention reads
    the chunk's own keys from scratch). Bit-exact."""
    R = ring.shape[0]
    keep = slice(max(0, len(pos) - R), None)
    s = ring_slot(pos[keep], R)
    ring[s, layer, 0] = k[keep].to(BF)
    ring[s, layer, 1] = v[keep].to(BF)


def snapshot_copy(ring, P, W):
    """#12 window snapshot: ring -> state 'win' bf16 [min(P, W), n_sliding, 2, nkv, hd], row i = position
    P - rows + i (slot (P - rows + i) % R). Restore is the inverse copy. Exact."""
    rows = min(P, W)
    return ring[ring_slot(torch.arange(P - rows, P), ring.shape[0])].clone()


def snapshot_restore(ring, win, P):
    ring[ring_slot(torch.arange(P - len(win), P), ring.shape[0])] = win


# ---------------------------------------------------------------------------------------------- #3 / #4 / #8 attention

def attention(q, qpos, k, v, kpos, window=None, causal=True, gate=None, scale=None, block=None):
    """#3 decode global (NVFP4 pages, split-K), #4 decode sliding (bf16 ring), #8 prefill (global causal / sliding
    window / bidirectional ViT). One query group of one sequence:
      q bf16 [Tq, nh, d] at positions qpos (int64 [Tq]); k / v [Tk, nkv, d] (bf16 values: ring rows, or NVFP4 page rows
      dequantized, exact in bf16) at positions kpos (int64 [Tk], ascending); GQA: q head h reads kv head h // (nh/nkv).
      Visible: kpos <= qpos (causal), and qpos - kpos < window (sliding); bidirectional (ViT): every key of the set.
      block = b (DFlash-2 drafter, #11): keys at kpos >= b (the 16-row block itself) are visible to every query
      regardless of position (is_causal false inside the block); context keys kpos < b follow the causal + window
      rule (window 2048: (p + i) - t <= 2047).
      Scores s = fp32(q . k) * fp32(d^-0.5).
      Keys are split at kpos multiples of SPLIT = 512 (ViT: index multiples of 512 within the attended set). Per split:
        m_s = max visible s (-inf if none); p = expf(s - m_s) (0 if not visible); l_s = R256 sum of p over the split's
        512 slots (masked slots hold 0); o_s = Σ bf16(p) * v (fp32 accumulation, any order).
      Combine in ascending split order (online softmax, fp32), from (m, l, o) = (-inf, 0, 0): mn = max(m, m_s);
        a = expf(m - mn), b = expf(m_s - mn) (0 for -inf); l = l a + l_s b; o = o a + o_s b; m = mn. out = o / l.
      Epilogue: gate bf16 [Tq, nh * d] given -> bf16(out * sigmoid(gate)) (text layers); else bf16(out).
    -> bf16 [Tq, nh, d]. The splits sit at absolute positions, so prefill chunked == whole and decode rows == prefill
    rows; verify rows sharing a launch don't change each other's result. Tolerance vs kref (expf, accumulation)."""
    Tq, nh, d = q.shape
    nkv = k.shape[1]
    g = nh // nkv
    scale = f32(d ** -0.5) if scale is None else f32(scale)
    qf = q.float()
    m = torch.full((Tq, nh), float('-inf'))
    l = torch.zeros(Tq, nh)  # noqa: E741
    o = torch.zeros(Tq, nh, d)
    if causal or window:
        lo, hi = int(kpos[0]) // SPLIT, int(kpos[-1]) // SPLIT
        base = [s * SPLIT for s in range(lo, hi + 1)]
        cut = torch.searchsorted(kpos, torch.tensor(base + [(hi + 1) * SPLIT])).tolist()
    else:
        base = None
        cut = list(range(0, len(kpos), SPLIT)) + [len(kpos)]
    for si in range(len(cut) - 1):
        idx = torch.arange(cut[si], cut[si + 1])
        if not len(idx):
            continue
        # fixed 512-slot block (keys at their offset inside the split): shapes don't depend on the query count
        slot = (kpos[idx] - base[si]) if base is not None else idx - si * SPLIT
        kb = torch.zeros(SPLIT, nkv, d)
        vb = torch.zeros(SPLIT, nkv, d)
        kb[slot], vb[slot] = k[idx].float(), v[idx].float()
        vis = torch.zeros(Tq, SPLIT, dtype=torch.bool)
        if base is not None:
            kp = torch.full((SPLIT,), -1 << 40, dtype=torch.long)
            kp[slot] = kpos[idx]
            ok = torch.zeros(SPLIT, dtype=torch.bool)
            ok[slot] = True
            vis = ok[None] & (kp[None] <= qpos[:, None])
            if window:
                vis &= qpos[:, None] - kp[None] < window
            if block is not None:
                vis |= ok[None] & (kp[None] >= block)
        else:
            vis[:, slot] = True
        for h in range(nkv):
            qh = qf[:, h * g:(h + 1) * g].reshape(-1, d)                       # [Tq g, d]
            s = mm(qh, kb[:, h].T).view(Tq, g, SPLIT) * scale
            s = s.masked_fill(~vis[:, None], float('-inf'))
            ms = s.amax(-1)
            p = torch.where(vis[:, None], torch.exp(s - torch.where(ms > float('-inf'), ms, 0.0)[..., None]), 0.0)
            ls = rowsum(p)
            os_ = mm(bf(p).reshape(-1, SPLIT), vb[:, h]).view(Tq, g, d)
            mo, lo_, oo = m[:, h * g:(h + 1) * g], l[:, h * g:(h + 1) * g], o[:, h * g:(h + 1) * g]
            mn = torch.maximum(mo, ms)
            safe = torch.where(mn > float('-inf'), mn, 0.0)
            wo = torch.where(mo > float('-inf'), torch.exp(mo - safe), 0.0)
            ws_ = torch.where(ms > float('-inf'), torch.exp(ms - safe), 0.0)
            # sequential combine == "rescale the running sum" with the same roundings as the all-at-once formula when
            # the running max doesn't move; the kernel uses the same running form (online softmax across splits)
            l[:, h * g:(h + 1) * g] = lo_ * wo + ls * ws_
            o[:, h * g:(h + 1) * g] = oo * wo[..., None] + os_ * ws_[..., None]
            m[:, h * g:(h + 1) * g] = mn
    out = o / l[..., None]
    if gate is not None:
        return (out.reshape(Tq, -1) * sigmoid(gate.float())).to(BF).view(Tq, nh, d)
    return out.to(BF)


# fp8 prefill attention (ARCHITECTURE §6 "fp8 prefill attention"): fixed power-of-two scales, so every scaling is exact
# and a row's result never depends on which rows or keys share its CTA (chunked == whole stays bit-exact).
Q8_SCALE = 8.0     # q = rms(q) * 3.87: |q| <= sqrt(128) * 3.87 = 43.8 -> <= 350
K8_SCALE = 32.0    # k = rms(k), weightless: NVFP4 dequant |k| <= 6 * e4m3(sqrt(128) / 6) = 12 -> <= 384
P8_SCALE = 256.0   # p in [0, 1] -> [0, 256]; normal (2^-6) down to p = 2^-14
K8F_SCALE = 4.0    # fast (MG_ATTN_FP8X=7): f16 QK^T accumulators, |raw| <= 8 x 4 x |q| |k| ~ 22k < 65,504
LOG2E = 1.4426950408889634
KI8_SCALE = 127.0 / 12.0  # i8 (MG_ATTN_FP8X=8): K -> round(k x fp32(127 / 12)) in s8 (|k| <= 12); Q per row 127 / amax
ATTN_SUB = 64      # keys per sub-chunk (attn.cuh ATT_KC)


def attn_fp8_mode():
    """MG_ATTN_FP8 as csrc/ops_attn.cu reads it at every launch: 0 off (default), 1 QK^T and P V in fp8, 2 P V only.
    Needs the 8-warp prefill kernel (MG_ATTN_PREFILL_V2 != 0); applies to eager global rows only (prefill chunks and
    decode groups without a buffer row), never to the decode block."""
    if os.environ.get('MG_ATTN_PREFILL_V2', '1') == '0':
        return 0
    return int(os.environ.get('MG_ATTN_FP8', '0') or 0)


def attn_fp8_fast():
    """MG_ATTN_FP8X 7 (cold prefill r7) and its exact twins 10 / 12 (r8) / 14 / 15 (r10) / 18 (r13), or 13 (r9, +
    fast_pv), with MG_ATTN_FP8=1: the GPU's eager global rows run attn_prefill_fp8 fast."""
    return attn_fp8_mode() == 1 and os.environ.get('MG_ATTN_FP8X', '3').strip() in ('7', '10', '12', '13', '14', '15',
                                                                                   '16', '17', '18')


def attn_fp8_poly():
    """MG_ATTN_FP8X 16 / 17 with MG_ATTN_FP8=1 (cold prefill r12): attn_prefill_fp8 fast + poly."""
    return attn_fp8_mode() == 1 and os.environ.get('MG_ATTN_FP8X', '3').strip() in ('16', '17')


def attn_fp8_cr():
    """MG_ATTN_FP8X=16 with MG_ATTN_FP8=1 (cold prefill r12): attn_prefill_fp8 fast + cr."""
    return attn_fp8_mode() == 1 and os.environ.get('MG_ATTN_FP8X', '3').strip() == '16'


def attn_fp8_fast_pv():
    """MG_ATTN_FP8X=13 with MG_ATTN_FP8=1 (cold prefill r9): attn_prefill_fp8 fast + fast_pv."""
    return attn_fp8_mode() == 1 and os.environ.get('MG_ATTN_FP8X', '3').strip() == '13'


def attn_slide8():
    """MG_ATTN_SLIDE8=1 (cold prefill r11, default off): the GPU's eager sliding rows (direct mode with a kvs table)
    run attn_prefill_fp8 fast with the window and G = 1 (attn_prefill8pp_kernel SL, ops_attn.cu run_slide8),
    whatever MG_ATTN_FP8 / MG_ATTN_FP8X say. Needs the 8-warp prefill kernel (MG_ATTN_PREFILL_V2 != 0)."""
    return os.environ.get('MG_ATTN_PREFILL_V2', '1') != '0' and os.environ.get('MG_ATTN_SLIDE8', '0').strip() == '1'


def attn_fp8_i8():
    """MG_ATTN_FP8X=8 with MG_ATTN_FP8=1 (cold prefill r7b): attn_prefill_fp8 i8."""
    return attn_fp8_mode() == 1 and os.environ.get('MG_ATTN_FP8X', '3').strip() == '8'


def s8(x):
    """fp32 -> s8 values (round half even, saturating; cvt.rni.sat.s8.f32), kept in fp32."""
    return torch.round(x).clamp(-128.0, 127.0)


def _fma32(a, b, c):
    """fp32 fma(a, b, c) (one rounding; the products here fit fp64 exactly)."""
    return (a.double() * b.double() + c.double()).float()


def _qk_f16(Q, K):
    """Q [R, 128] @ K [n, 128]^T with an f16 running sum rounded after each 32-wide k step (mma f16 accumulate)."""
    acc = torch.zeros(Q.shape[0], K.shape[0], dtype=torch.float16)
    for j in range(0, Q.shape[1], 32):
        acc = (acc.float() + mm(Q[:, j:j + 32], K[:, j:j + 32].T)).half()
    return acc.float()


PVH_LIM = 64.0  # fast_pv (MG_ATTN_FP8X=13): a sub-chunk's P sum (256 p units) per row is brought to <= 64 x 2^u


def _psum_tree(p):
    """sum over the 64 keys of a sub-chunk in softmax8f's order: lane t pairs (nt, e = 0 / 1) of keys 8 nt + 2 t + e,
    a tree over nt ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)), then lanes (t, t ^ 1), then (t, t ^ 2). [R, 64] -> [R]."""
    q = p.view(-1, 8, 4, 2)
    a = q[..., 0] + q[..., 1]                                   # [R, nt, t]
    s = ((a[:, 0] + a[:, 1]) + (a[:, 2] + a[:, 3])) + ((a[:, 4] + a[:, 5]) + (a[:, 6] + a[:, 7]))  # [R, t]
    s = s + s[:, [1, 0, 3, 2]]
    return (s + s[:, [2, 3, 0, 1]])[:, 0]  # (every lane holds the same sum)


def pvh_shift(psum):
    """fast_pv's per-row exponent u = max(0, ceil(log2(psum / 64))) (exact, from the fp32 bits as the kernel)."""
    m, e = torch.frexp(psum / PVH_LIM)
    return torch.where(psum > PVH_LIM, e - (m == 0.5).int(), torch.zeros_like(e))


def _pv_f16(P, V):
    """P [R, 64] @ V [64, d] with an f16 running sum from 0, rounded after each 32-key step (mma f16 accumulate)."""
    acc = torch.zeros(P.shape[0], V.shape[1], dtype=torch.float16)
    for j in range(0, P.shape[1], 32):
        acc = (acc.float() + mm(P[:, j:j + 32], V[j:j + 32])).half()
    return acc.float()


EX2P_C = (0.9999281167984009, 0.6932609677314758, 0.24261054396629333, 0.05517132207751274)  # common.cuh ex2p
CR_TAU = 0.75  # cr (attn.cuh CR_TAU): m moves only when the max grows by more than this (log2 units)


def ex2_poly(x):
    """common.cuh ex2p (cold prefill r12, poly): 2^x for finite fp32 x on the FMA pipe. x = max(x, -126); t = x +
    1.5 x 2^23 (fp32, RN: j = rint(x) in t's low bits); f = x - (t - 1.5 x 2^23) (exact); p = Horner fma of EX2P_C;
    bits(p) + (bits(t) << 23) (mod 2^32: the exponent + j)."""
    x = x.float().clamp_min(-126.0)
    M = torch.tensor(12582912.0)
    t = x + M
    f = x - (t - M)
    c0, c1, c2, c3 = (torch.tensor(c) for c in EX2P_C)
    p = _fma32(_fma32(_fma32(c3.expand_as(f), f, c2.expand_as(f)), f, c1.expand_as(f)), f, c0.expand_as(f))
    return (p.view(torch.int32) + (t.view(torch.int32) << 23)).view(torch.float32)


def e4m3s(x):
    """fp32 x (any sign) -> e4m3, RTNE, saturating at +-448 (cvt.rn.satfinite)."""
    return x.clamp(-448.0, 448.0).to(F8)


def _psum_kernel_order(p):
    """sum over the 64 keys of a sub-chunk in attn.cuh's order: lane t adds keys 8 nt + 2 t + e (nt outer, e inner)
    from 0, then lanes (t, t ^ 1), then (t, t ^ 2). p [R, 64] -> [R]."""
    q = p.view(-1, 8, 4, 2)
    acc = torch.zeros(q.shape[0], 4)
    for nt in range(8):
        for e in range(2):
            acc = acc + q[:, nt, :, e]
    return (acc[:, 0] + acc[:, 1]) + (acc[:, 2] + acc[:, 3])


def attn_prefill_fp8(q, qpos, k, v, kpos, gate=None, scale=None, G=8, qk8=True, fast=False, i8=False, fast_pv=False,
                     window=None, poly=False, cr=False):
    """#8 global prefill attention, fp8 variant (MG_ATTN_FP8=1: qk8; =2: P V only). Arguments as `attention` (causal,
    no window); k / v are the NVFP4 page values (exact in bf16), kpos contiguous ascending.
      Q8 = e4m3s(q * 8), K8 = e4m3s(k * 32) (qk8; else q, k as bf16), V8 = e4m3s(v) (exact for |v| <= 448 except the
      rounding of e2m1 x e4m3 to 4 significant bits). Scores s = fp32(Q8 . K8) * fp32(scale / 256) (qk8; else * scale).
      Keys stream in 64-key sub-chunks at absolute positions; per row, from (m, l, o) = (-inf, 0, 0) at each 512-key
      split: cmax = max visible s; mn = max(m, cmax); live = mn > -inf; alpha = expf(m - mn) (0 if m = -inf);
      p = expf(s - mn) (0 if not visible); psum = sum p in the kernel's lane order (_psum_kernel_order);
      if live: l = l alpha + psum, o = o alpha, m = mn; o += e4m3s(p * 256) . V8 (fp32, MMA order).
      Split states fold into a group state (G splits, absolute), groups into the row state, ascending, with
      `attention`'s combine; out = (o / l) / 256 (o carries the P scale), then the gate as `attention`.
    Exact up to the fp32 accumulation order of the two dot products (MMA) and expf vs torch.exp (<= 2 ulp, which can
    flip an e4m3 rounding of p): tolerance vs the kernel, far tighter than fp8 vs bf16. Row-count independent (mm).
    fast (MG_ATTN_FP8X=7, cold prefill r7; qk8 only): K8 = e4m3s(k * 4); raw = Q8 . K8 with an f16 running sum rounded
      after every 32-wide k step (_qk_f16); log2 units with c2 = fp32(scale) * fp32(log2 e) / 32: mn = max(m, max visible
      raw * c2); alpha = 2^(m - mn) (1 if m == mn); P = 2^fma(raw, c2, 8 - mn) (= 256 p; 0 if not visible / not live);
      l = fma(l, alpha, sum P) (any order), o = o alpha + e4m3s(P) . V8, m = mn; folds as above with 2^ instead of e^;
      out = o / l (l carries the 256). 2^ is MUFU ex2.approx in the kernel (~2 ulp; torch.exp2 here): tolerance.
    i8 (MG_ATTN_FP8X=8, cold prefill r7b): as fast, but per row (token, head) amax = max |q|, Qi = s8(q x fp32(127 /
      amax)), Ki = s8(k x fp32(127 / 12)), raw = Qi . Ki exact (s32), c2 = fp32(fp32(scale) x fp32(log2 e / KI8)) x
      fp32(amax / 127) per row (amax 0: Q scale 1, c2 = cb).
    fast_pv (MG_ATTN_FP8X=13, cold prefill r9; with fast): P V of each sub-chunk at the f16-accumulate rate. psum = sum
      P in softmax8f's tree order (_psum_tree, also l's), u = max(0, ceil(log2(psum / 64))) per row, P8 = e4m3s(P x
      2^-u), part = P8 . V8 with an f16 running sum from 0 rounded per 32 keys (_pv_f16), o = o alpha + part x 2^u.
      |part| <= 64 x 1.0625 x 448 = 30,464 < 65,504 for any V8 (the 1.0625: e4m3 rounding up), so no f16 overflow;
      2^-u only moves P's e4m3 subnormal edge up by u (the sub-chunk holds keys with p >= 2^(u - 3) of the max then).
    window (MG_ATTN_SLIDE8, cold prefill r11; sliding layers, G = 1, with fast): key t visible to row p iff 0 <= p - t
      < window as well; k / v are the bf16 ring / scratch rows (RoPE'd k), rounded to e4m3 as above. The kernel folds
      each split straight into the row state: the fold into a reset group state is the identity, so G = 1 here.
    poly (MG_ATTN_FP8X 16 / 17, cold prefill r12; with fast): on a sub-chunk all 64 of whose keys the row sees, the P
      of keys c + 8..15 of every 16 (the kernel's odd n-tiles) come from ex2_poly (FMA pipe) instead of 2^ (MUFU).
    cr (MG_ATTN_FP8X=16, cold prefill r12; with fast): conditional rescale, mn = max(m, max raw * c2) only if that is
      > m + CR_TAU, else mn = m (alpha 1); P, l, o stay relative to the kept m (exact up to the final o / l), P <=
      2^(8 + CR_TAU) < 448."""
    Tq, nh, d = q.shape
    nkv, g = k.shape[1], nh // k.shape[1]
    kp0, kp1 = int(kpos[0]), int(kpos[-1])
    assert kp1 - kp0 + 1 == len(kpos), 'attn_prefill_fp8: contiguous keys'
    sc = f32(d ** -0.5) if scale is None else f32(scale)
    assert not fast_pv or (fast and not i8), 'attn_prefill_fp8: fast_pv is a fast variant'
    assert not (poly or cr) or (fast and not i8 and not fast_pv and not window), 'attn_prefill_fp8: poly / cr = fp8x 10 +'
    fast = fast or i8
    ex = torch.exp2 if fast else torch.exp
    if i8:
        assert qk8, 'attn_prefill_fp8: i8 is a qk8 variant'
        qf = q.float()
        am = qf.abs().amax(-1, keepdim=True)
        f = torch.float32
        sq = torch.where(am > 0, torch.tensor(127.0, dtype=f) / am, torch.tensor(1.0, dtype=f))
        Q, K = s8(qf * sq), s8(k.float() * f32(KI8_SCALE))
        cb = sc * (f32(LOG2E) / f32(KI8_SCALE))
        c2r = cb * torch.where(am > 0, am / torch.tensor(127.0, dtype=f), torch.tensor(1.0, dtype=f))[..., 0]  # [Tq, nh]
    elif fast:
        assert qk8, 'attn_prefill_fp8: fast is the qk8 variant'
        Q, K = e4m3s(q.float() * Q8_SCALE).float(), e4m3s(k.float() * K8F_SCALE).float()
        c2 = sc * (f32(LOG2E) / (Q8_SCALE * K8F_SCALE))
    elif qk8:
        Q, K, sc = e4m3s(q.float() * Q8_SCALE).float(), e4m3s(k.float() * K8_SCALE).float(), sc * (2.0 ** -8)
    else:
        Q, K = q.float(), k.float()
    V = e4m3s(v.float()).float()
    qp = qpos.long()
    out = torch.empty(Tq, nh, d)
    ninf = float('-inf')
    for h in range(nkv):
        Qh = Q[:, h * g:(h + 1) * g].reshape(-1, d)   # rows (token, head): token-major
        if i8:
            c2h = c2r[:, h * g:(h + 1) * g].reshape(-1)
        rp = qp.repeat_interleave(g)
        R = len(Qh)
        st = {n: [torch.full((R,), ninf), torch.zeros(R), torch.zeros(R, d)] for n in ('row', 'grp', 'spl')}

        def fold(dst, src):
            (m, l, o), (ms, ls, os_) = st[dst], st[src]  # noqa: E741
            mn = torch.maximum(m, ms)
            a = torch.where(m == ninf, 0.0, ex(m - torch.where(mn == ninf, 0.0, mn)))
            b = torch.where(ms == ninf, 0.0, ex(ms - torch.where(mn == ninf, 0.0, mn)))
            st[dst] = [mn, l * a + ls * b, o * a[:, None] + os_ * b[:, None]]

        def reset(n):
            st[n] = [torch.full((R,), ninf), torch.zeros(R), torch.zeros(R, d)]

        c0 = kp0 - kp0 % ATTN_SUB
        for c in range(c0, kp1 + 1, ATTN_SUB):
            if c % (SPLIT * G) == 0 or c == c0:
                reset('grp')
            if c % SPLIT == 0 or c == c0:
                reset('spl')
            kc = torch.arange(c, c + ATTN_SUB)
            ok = (kc >= kp0) & (kc <= kp1)
            Kc, Vc = torch.zeros(ATTN_SUB, d), torch.zeros(ATTN_SUB, d)
            Kc[ok], Vc[ok] = K[kc[ok] - kp0, h], V[kc[ok] - kp0, h]
            sel = (rp >= c).nonzero()[:, 0]  # rows that see a key here (others: state unchanged bit for bit)
            if window:
                sel = sel[rp[sel] - (c + ATTN_SUB - 1) < window]
            if len(sel) and fast:
                vis = ok[None] & (kc[None] <= rp[sel, None])
                if window:
                    vis &= rp[sel, None] - kc[None] < window
                c2s = c2h[sel] if i8 else c2.expand(len(sel))
                raw = (Qh[sel].double() @ Kc.double().T).float() if i8 else _qk_f16(Qh[sel], Kc)
                s = torch.where(vis, raw, ninf)
                m, l, o = (x[sel] for x in st['spl'])  # noqa: E741
                mn = torch.maximum(m, s.amax(-1) * c2s)
                if cr:
                    mn = torch.where(mn > m + CR_TAU, mn, m)
                live = mn > ninf
                alpha = torch.where(m == mn, 1.0, torch.exp2(m - torch.where(live, mn, 0.0)))
                nb = torch.where(live, 8.0 - mn, ninf)
                x = _fma32(s, c2s[:, None].expand_as(s), nb[:, None].expand_as(s))
                p = torch.exp2(x)
                if poly:  # (fully visible sub-chunks: every x finite)
                    pm = vis.all(-1)[:, None] & ((torch.arange(ATTN_SUB) & 8) != 0)[None]
                    p = torch.where(pm, ex2_poly(torch.where(pm, x, 0.0)), p)
                if fast_pv:
                    ps = _psum_tree(p)
                    u = pvh_shift(ps)
                    l = _fma32(l, alpha, ps)  # noqa: E741
                    part = _pv_f16(e4m3s(p * torch.ldexp(torch.ones_like(ps), -u)[:, None]).float(), Vc)
                    o = o * alpha[:, None] + part * torch.ldexp(torch.ones_like(ps), u)[:, None]
                else:
                    l = _fma32(l, alpha, p.sum(-1))  # noqa: E741
                    o = o * alpha[:, None] + mm(e4m3s(p).float(), Vc)
                st['spl'][0][sel], st['spl'][1][sel], st['spl'][2][sel] = mn, l, o
            elif len(sel):
                vis = ok[None] & (kc[None] <= rp[sel, None])
                if window:
                    vis &= rp[sel, None] - kc[None] < window
                s = torch.where(vis, mm(Qh[sel], Kc.T) * sc, ninf)
                m, l, o = (x[sel] for x in st['spl'])  # noqa: E741
                mn = torch.maximum(m, s.amax(-1))
                live = mn > ninf
                safe = torch.where(live, mn, 0.0)
                alpha = torch.where(m == ninf, 0.0, torch.exp(m - safe))
                p = torch.where(vis & live[:, None], torch.exp(s - safe[:, None]), 0.0)
                psum = _psum_kernel_order(p)
                l = torch.where(live, l * alpha + psum, l)  # noqa: E741
                o = torch.where(live[:, None], o * alpha[:, None], o)
                o = o + mm(e4m3s(p * P8_SCALE).float(), Vc)
                st['spl'][0][sel], st['spl'][1][sel], st['spl'][2][sel] = torch.where(live, mn, m), l, o
            last = c + ATTN_SUB > kp1
            if (c + ATTN_SUB) % SPLIT == 0 or last:
                fold('grp', 'spl')
            if (c + ATTN_SUB) % (SPLIT * G) == 0 or last:
                fold('row', 'grp')
        m, l, o = st['row']  # noqa: E741
        out[:, h * g:(h + 1) * g] = ((o / l[:, None]) * (1.0 if fast else 1.0 / P8_SCALE)).view(Tq, g, d)
    if gate is not None:
        return (out.reshape(Tq, -1) * sigmoid(gate.float())).to(BF).view(Tq, nh, d)
    return out.to(BF)


# ------------------------------------------------------------------------------------------------ #10 ViT

def layer_norm(x, w, b, eps=1e-5):
    """ViT LayerNorm, fp32: mean = R256(x) / n; xc = x - mean; var = R256(xc * xc) / n;
    y = (xc * (1 / sqrt(var + eps))) * w + b (w, b fp32 from bf16). Bit-exact."""
    n = f32(x.shape[-1])
    xc = x - (rowsum(x) / n)[:, None]
    r = 1.0 / sqrt(rowsum(xc * xc) / n + f32(eps))
    return (xc * r[:, None]) * w + b


def gelu(x):
    """Exact (erf) GELU in fp32: 0.5 x (1 + erff(x / sqrt 2)) (CUDA erff; not bit-exact)."""
    return F.gelu(x)


def patch_embed(pixels, w, pos_table, idx, wt):
    """#10 patch embedding + position embedding. pixels fp32 [n, 1176] (processor output), w fp32 (from bf16)
    [width, 1176]: fp32 GEMM (CUDA cores or 3xTF32; the pixels are not bf16-exact, so no bf16 MMA here).
    Position rows: 4 bilinear taps of the 32 x 32 table, ((t0 w0 + t1 w1) + t2 w2) + t3 w3 in fp32 (idx / wt:
    ref.pos_embed_taps). -> fp32 [n, width]."""
    t = pos_table[idx]                                    # [n, 4, width]
    pos = ((t[:, 0] * wt[:, 0, None] + t[:, 1] * wt[:, 1, None]) + t[:, 2] * wt[:, 2, None]) + t[:, 3] * wt[:, 3, None]
    return mm(pixels.float(), w.T) + pos


def vit_linear(x, w, bias, ws2=None):
    """#10 ViT linear, weight-only (phase 0 choice: bf16 activations): x bf16 [n, K]; w = the exact dequantized weight
    (MXFP8 e4m3 x 2^e, or NVFP4 e2m1 x e4m3 for fc1 with ws2 in the epilogue, or BF16) as bf16 [N, K]; bias fp32.
    -> fp32 acc * ws2 (if NVFP4) + bias. fp32 accumulation, any order."""
    out = mm(x.float(), w.float().T)
    if ws2 is not None:
        out = out * f32(ws2)
    return out + bias


def video_pool(x, t, h, w):
    """#10 Glimmer 1.5 2x2 video pool before the shuffle: x fp32 [t h w, D] raster per frame pair -> [t (h/2)(w/2), D],
    ((x00 + x01) + x10) + x11 then * 0.25 (fp32; exact scaling)."""
    d = x.shape[-1]
    y = x.view(t, h // 2, 2, w // 2, 2, d)
    return ((((y[:, :, 0, :, 0] + y[:, :, 0, :, 1]) + y[:, :, 1, :, 0]) + y[:, :, 1, :, 1]) * 0.25).reshape(-1, d)


def pixel_shuffle(x, h, w):
    """#10 2x2 pixel shuffle (index permutation, exact): [h w, d] -> [(h/2)(w/2), 4 d], feature c of sub-patch j
    (raster in the 2x2 block) at 4 c + j."""
    d = x.shape[-1]
    x = x.view(h // 2, 2, w // 2, 2, d).permute(0, 2, 1, 3, 4).reshape(-1, 4, d)
    return x.transpose(1, 2).reshape(-1, 4 * d)


# ------------------------------------------------------------------------------------------------ #9 sampler

def _fmix(h):
    """murmur3 fmix32 on uint32 values held in int64."""
    M = 0xFFFFFFFF
    h = h & M
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M
    return h ^ (h >> 16)


def gumbel_u(seed, step, V):
    """#9 noise uniforms for one row: key = fmix(uint32(step) * 0x9E3779B1 + fmix(uint32(seed))) (uint32 wraparound),
    h = fmix(uint32(v) * 0x85EBCA77 + key) per token v, u = (float(h >> 9) + 0.5) * 2^-23 in (0, 1), never 1.0
    (lesson 8: 23 bits). Bit-exact (integer math + exact fp32 ops). -> fp32 [V]."""
    M = 0xFFFFFFFF
    key = _fmix((((step & M) * 0x9E3779B1) + int(_fmix(torch.tensor(seed & M)))) & M)
    h = _fmix((torch.arange(V, dtype=torch.int64) * 0x85EBCA77 + key) & M)
    return ((h >> 9).float() + 0.5) * f32(1.1920928955078125e-07)


def process_logits(x, bias=None, counts=None, seen=None, rep=1.0, freq=0.0, pres=0.0, ban=(), bits=None):
    """#9 logit processing, one row x fp32 [V] (a copy is returned), in this order (each fp32, bit-exact):
      x += bias (dense fp32 [V])
      repetition r != 1: for tokens seen in the prompt or generated: x / r if x > 0 else x * r
      x -= freq * count + pres * (count > 0)   (count int [V] = times generated so far)
      ban (min_tokens: EOS / EOT / stop ids) -> -inf;  grammar bitmask (int32 [ceil(V/32)], bit j of word w = token
      32 w + j allowed) -> -inf where 0."""
    x = x.clone()
    if bias is not None:
        x += bias
    if counts is not None and (rep != 1.0 or freq or pres):
        sn = seen | (counts > 0)
        if rep != 1.0:
            x = torch.where(sn, torch.where(x > 0, x / f32(rep), x * f32(rep)), x)
        x -= f32(freq) * counts.float() + f32(pres) * (counts > 0).float()
    if ban:
        x[list(ban)] = float('-inf')
    if bits is not None:
        V = x.shape[0]
        ok = (bits.long()[torch.arange(V) // 32] >> (torch.arange(V) % 32)) & 1
        x = torch.where(ok != 0, x, float('-inf'))
    return x


def sample_threshold(x, temp, top_p, top_k, min_p):
    """#9 kept-set threshold of one processed row (fp32): y = x / t (t = temp, or 1 when greedy); sorted descending;
    top-k (0 < k < V): thr_k = k-th largest y (ties kept); top-p < 1: p = softmax over the top-k prefix (others -inf),
    keep = #{i: (cumsum(p)_i - p_i) < top_p}, >= 1 (sequential fp32 cumsum in sorted order); thr = max(thr_k, y of the
    keep-th); min-p > 0: thr = max(thr, max y + logf(min_p)). -> fp32 thr (-inf: everything kept)."""
    V = x.shape[0]
    t = f32(temp if temp > 0 else 1.0)
    y = x / t
    thr = f32(float('-inf'))
    if (0 < top_k < V) or top_p < 1:
        ys = y.sort(descending=True).values
        k = top_k if 0 < top_k < V else V
        thr = ys[k - 1]
        if top_p < 1:
            yk = torch.where(torch.arange(V) < k, ys, float('-inf'))
            p = yk.softmax(-1)
            keep = max(1, int(((p.cumsum(-1) - p) < top_p).sum()))
            thr = torch.maximum(thr, ys[keep - 1])
    if min_p > 0:
        thr = torch.maximum(thr, y.amax() + math.log(min_p))
    return thr


def sample_pick(x, temp, thr, seed, step):
    """#9 pick: greedy (temp <= 0): the first index of max x. Else y = x / temp, s = y - logf(-logf(u)) (u: gumbel_u)
    over the kept set y >= thr (others -inf), token = first index of max s. The kernel reduces per 4096-token block
    (max, first index) then takes the block winner with the largest value, the first block on ties: same as a global
    first-argmax. Bit-exact given u (logf: CUDA's accurate logf; a near tie in s can flip on a 1-ulp difference)."""
    if temp <= 0:
        return int(x.argmax())
    y = x / f32(temp)
    s = y - torch.log(-torch.log(gumbel_u(seed, step, x.shape[0])))
    s = torch.where(y >= thr, s, float('-inf'))
    return int(s.argmax())


def logprobs(x, tok, k):
    """Logprob of tok and the top k (id, logprob) of the processed row x (before temperature / top-k / top-p):
    log_softmax = (x - max) - logf(Σ expf(x - max)); ties by lowest id."""
    lp = x.log_softmax(-1)
    i = top_ids(x, k)
    v = lp[i]
    return float(lp[tok]), list(zip(i.tolist(), v.tolist()))


# ------------------------------------------------------------------------------------------------ #11 drafter pieces
# Contracts follow dflash2.py (the DFlash-2 reference; its module doc is the spec). The drafter's linears are #2 /
# #7 W4A16 at T = 16 rows per anchor (shapes in gemm_w4a16), its attention is `attention(..., window=2048,
# block=p)` with 32 q / 8 kv heads, its norms are RMSNorm with gain w (not 1 + w), eps 1e-5.

def drafter_conv(y, delta, base, group=16, rows=16):
    """#11 DFlash-2 two-tap grouped conv (dflash2.conv) along each block of 16 rows: y fp32 [n, H] (whole blocks),
    delta fp32 [n, 2 taps, H / group] (one side of `normed input @ kernel_projection^T`, viewed [n, side, tap, group]),
    base fp32 [2 taps, H] (one side of base_kernel): c_ij[ch] = base[j, ch] + delta[i, j, ch // group];
    out_i = c_i0 * y_i + c_i1 * y_(i-1), y_(i-1) = 0 for the first row of each block (two products, one add, fp32).
    Side 0 convolves a sublayer's input, side 1 its output."""
    n, H = y.shape
    c = base.view(1, 2, H // group, group) + delta[..., None]           # [n, tap, groups, 16]
    yg = y.view(n, H // group, group)
    prev = torch.cat([torch.zeros_like(yg[:1]), yg[:-1]]).view(-1, rows, H // group, group)
    prev[:, 0] = 0
    return (c[:, 0] * yg + c[:, 1] * prev.view_as(yg)).view(n, H)


def drafter_qk(x, w, pos, eps=1e-5, theta=500000.0):
    """#11 drafter q / k epilogue: x fp32 [T, heads, 128] -> (x * rms_rsqrt(x, eps)) * w (gain w = q_norm / k_norm,
    fp32 from bf16), then NEOX RoPE over all 128 dims at positions pos (rope_tables / rope). -> fp32 (bf16 for the
    attention kernel). Context keys use their own positions, block rows p .. p + 15."""
    x = (x * rms_rsqrt(x, eps)[..., None]) * w
    cos, sin = rope_tables(pos, x.shape[-1], theta)
    return rope(x, cos, sin)


def drafter_swiglu(gu, ffn):
    """#11 drafter MLP activation (CUDA op `swiglu_bf16`): gu fp32 [T, 2 ffn] = [gate | up] (two W4A16 GEMMs, or one
    fused) -> bf16(silu(gate) * up), the formula of swiglu_epilogue (silu: g / (1 + expf(-g)), then one fp32 multiply).
    bf16 because the W4A16 down GEMM takes bf16 input (dflash2.py keeps it fp32). Bit-exact given gu (expf aside)."""
    return (silu(gu[:, :ffn]) * gu[:, ffn:]).to(BF)


def drafter_residual_norm(x, res, w, eps=1e-5):
    """#11 drafter fused add + RMSNorm (SGLang's flow, dflash2.py): res' = x + res (fp32 add; res None: x itself), then
    the prenorm kernel with gain w (the drafter's norms use w, not 1 + w): h = bf16((res' * rms_rsqrt(res', eps)) * w).
    -> (res' fp32 [T, H], h bf16 [T, H]). Bit-exact."""
    r = x if res is None else x + res
    return r, prenorm(r, w, eps)


def drafter_embed(packed, scales, ws2):
    """#11 the target table lent to the drafter: embed_tokens rows as stored, e2m1 * scale * ws2 (fp32, that order),
    WITHOUT the target's weightless RMSNorm (dflash2.Drafter.embed). Bit-exact."""
    return nvfp4_dequant(packed, scales) * f32(ws2)


def drafter_head(h, w, ws, ws2, k=16):
    """#11 the target lm_head lent to the drafter: raw logits u = Σ bf16(h) W * ws2 (gemm_w4a16), no output multiplier
    and no softcap (the softcapped logits cost 20-50% acceptance), then the top 16 per row (selector_top).
    -> (u fp32 [B, 16], ids int64 [B, 16])."""
    return selector_top(gemm_w4a16(h.to(BF), w, ws, ws2), k)


def selector_top(logits, k=16):
    """#11 candidate selection: top-k (16) per row, descending; ties by lowest id. -> (values fp32 [B, k], ids int64
    [B, k]). Bit-exact given the logits."""
    i = top_ids(logits, k)
    return logits.gather(-1, i), i


def top_ids(x, k):
    """ids of the k largest of x (last dim), descending, ties by lowest id (window A fix: torch.topk's CPU tie order
    is arbitrary)."""
    return torch.sort(x, stable=True, descending=True).indices[..., :k]


def drafter_walk(S, cand, seed, step, t, jj, ids, conf, Z=None):
    """#11 draft selection for A requests (model.Cuda._walk_run; dflash2.RingDrafter._walk): S fp32 [A, 15, 16, 16],
    cand int64 [A, 15, 16], seed / step int64 [A], t fp32 [A] temperatures, jj = arange(15) -> ids int64 [A, 15] (row
    j = S[j, prev]; greedy argmax, or at T > 0 argmax(row / T - log(-log(u))) with the target sampler's uniforms of
    (seed, step + j) at the candidates, dflash2.coupled_u), conf fp32 [A, 15] = max softmax(row), Z (tree spec) = the
    walk's rows for every predecessor. Written in place. The CUDA op drafter_walk is these torch ops, bit for bit
    (torch's CUDA softmax / argmax reduction orders; csrc/drafter.cuh)."""
    M = 0xFFFFFFFF
    A = S.shape[0]
    key = _fmix((((step[:, None] + jj) & M) * 0x9E3779B1 + _fmix(seed)[:, None]) & M)
    hsh = _fmix((cand * 0x85EBCA77 + key[..., None]) & M)
    nz = torch.log(-torch.log(((hsh >> 9).float() + 0.5) * 1.1920928955078125e-07))
    hot, tt = (t > 0)[:, None], t[:, None]
    prev = torch.zeros(A, 1, 1, dtype=torch.long, device=S.device)
    if Z is not None:
        Z.copy_(torch.where(hot[:, :, None, None], S / tt[:, :, None, None] - nz[:, :, None, :], S))
    for j in range(15):
        row = S[:, j].gather(1, prev.expand(A, 1, 16))[:, 0]
        conf[:, j] = row.softmax(-1).amax(-1)
        p = torch.where(hot, row / tt - nz[:, j], row).argmax(-1)
        ids[:, j] = cand[:, j].gather(1, p[:, None])[:, 0]
        prev = p.view(A, 1, 1)


def codebook_scores(u, g, pred_rows, cand_rows):
    """#11 selector lattice (dflash2.Drafter.lattice): u fp32 [B, 16] raw candidate logits (drafter_head), g fp32
    [B, 256] = h hidden_projection^T, pred_rows / cand_rows: bf16 [B, 16, 256] rows of predecessor_codebook (the
    previous row's candidates; x0 for the first row) / successor_codebook (this row's candidates), gathered exactly.
    S [B, 16 pred, 16 cand] = u[:, None, :] + (pred * g) @ cand^T (fp32; the rank-256 dot in any order)."""
    A = pred_rows.float() * g[:, None]
    return u[:, None, :] + A @ cand_rows.float().transpose(1, 2)


# --------------------------------------------------------------------- scale4 (ARCHITECTURE §7 "scale4", MG_SCALE4)
S4_REC, S4_ESC = 36, 4  # bytes per (16-row tile, 64-k step) record; escape slots per record


def scale4_order(a4):
    """(tile row, block) of a record's 64 scales in escape order: A4 (W4A4 tile order) lanes L with L & 2 == 0
    ascending (row (L >> 2) + 8 (L & 1), the sfa_row of the lane), blocks 0..3 each; A16 (W4A16) lanes L = 4 g + t
    ascending, row g then row g + 8, block t. The order the decode kernels rank escapes in (csrc/scale4.cuh)."""
    import numpy as np
    if a4:
        ls = [L for L in range(32) if not L & 2]
        return (np.array([(L >> 2) + 8 * (L & 1) for L in ls for _ in range(4)]),
                np.array([j for _ in ls for j in range(4)]))
    return (np.array([(L >> 2) + 8 * h for L in range(32) for h in range(2)]),
            np.array([L & 3 for L in range(32) for _ in range(2)]))


def scale4_tiles(ws, N, K, a4):
    """Repacked e4m3 scale bytes (csrc/index.h W4A4 / W4A16 scale order, u8 numpy [N K / 16]) -> P u8 [N / 16, K / 64,
    16 tile rows, 4 blocks]: the 64 scales one decode k-step of a row tile reads."""
    import numpy as np
    w = np.asarray(ws, np.uint8).reshape(-1)
    NB, KS = N // 16, K // 64
    if a4:  # tile (nb, kb): 64 B, row m at 4 m + j
        return w.reshape(NB, KS, 16, 4)
    u = w.reshape(NB, KS // 4, 8, 4, 4, 2)  # unit (nb, kq): byte 8 L + 2 c + h, L = 4 g + t -> [nb, kq, g, t, c, h]
    return u.transpose(0, 1, 4, 5, 2, 3).reshape(NB, KS, 16, 4)  # [nb, 4 kq + c, g + 8 h, t]


def scale4_encode(P, base, a4):
    """P u8 [NB, KS, 16, 4] physical scales (scale4_tiles), base u8 [NB * 16] per physical row (base + 15 <= 255) ->
    records u8 [NB, KS, 36]. Scale v of row r is the nibble v - base[r] when 0 <= v - base[r] <= 14, else 15 (escape).
    Bytes 0..31: A4 byte 2 m + (j >> 1), nibble j & 1 = (row m, block j) (the lane's u16 at 2 sfa_row: nibble j =
    block j); A16 byte L = 4 g + t: low nibble (row g, block t), high (row g + 8, block t). Bytes 32..35: the record's
    escaped scales in scale4_order when there are at most 4, zero-padded; more than 4 = overflow, bytes 32..35 zero, and
    the kernel reads that record's scales from the full repacked array instead (still kept for prefill)."""
    import numpy as np
    NB, KS = P.shape[:2]
    b = np.asarray(base, np.int64).reshape(NB, 1, 16, 1)
    assert int(b.max()) + 15 <= 255
    d = P.astype(np.int64) - b
    win = (d >= 0) & (d <= 14)
    nib = np.where(win, d, 15).astype(np.uint8)
    rec = np.zeros((NB, KS, S4_REC), np.uint8)
    if a4:
        q = nib.reshape(NB, KS, 16, 2, 2)
        rec[..., :32] = (q[..., 0] | (q[..., 1] << 4)).reshape(NB, KS, 32)
    else:
        rec[..., :32] = (nib[:, :, :8, :] | (nib[:, :, 8:, :] << 4)).reshape(NB, KS, 32)
    rows, blk = scale4_order(a4)
    E, V = ~win[:, :, rows, blk], P[:, :, rows, blk]
    rank = np.cumsum(E, -1) - 1
    ok = E.sum(-1) <= S4_ESC
    for r in range(S4_ESC):
        rec[..., 32 + r] = np.where(ok, (V * (E & (rank == r))).sum(-1), 0).astype(np.uint8)
    return rec


def scale4_decode(rec, base, P_full, a4):
    """What the scale4 decode kernels feed the MMA for every record: u8 [NB, KS, 16, 4] (equal to P_full whenever rec
    / base came from scale4_encode(P_full)); nibble v < 15 -> base + v, escape -> the next escape byte in scale4_order,
    a record with > 4 escapes -> P_full (the full scales). rec u8 [NB, KS, 36], base u8 [NB * 16]."""
    import numpy as np
    rec = np.asarray(rec, np.uint8)
    NB, KS = rec.shape[:2]
    by = rec[..., :32]
    lo, hi = by & 15, by >> 4
    if a4:
        nib = np.stack([lo, hi], -1).reshape(NB, KS, 16, 4)
    else:
        nib = np.concatenate([lo.reshape(NB, KS, 8, 4), hi.reshape(NB, KS, 8, 4)], 2)
    out = (np.asarray(base, np.int64).reshape(NB, 1, 16, 1) + nib).astype(np.uint8)
    rows, blk = scale4_order(a4)
    E = nib[:, :, rows, blk] == 15
    rank = np.cumsum(E, -1) - 1
    over = E.sum(-1) > S4_ESC
    vals = np.take_along_axis(rec[..., 32:], np.clip(rank, 0, S4_ESC - 1), -1)
    o = out[:, :, rows, blk]
    o[E] = vals[E]
    out[:, :, rows, blk] = o
    out[over] = np.asarray(P_full, np.uint8)[over]
    return out


def scale4_base(P):
    """Converter choice (scale4.py): per physical row the base b maximizing the scales in [b, b + 14] (lowest b on a
    tie). P u8 [NB, KS, 16, 4] -> base u8 [NB * 16]."""
    import numpy as np
    NB = P.shape[0]
    s = P.transpose(0, 2, 1, 3).reshape(NB * 16, -1).astype(np.int64)
    R, W = s.shape[0], 256 + 15
    h = np.bincount((np.arange(R)[:, None] * W + s).ravel(), minlength=R * W).reshape(R, W)
    cs = np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(h, 1)], 1)
    return np.argmax(cs[:, 15:15 + 241] - cs[:, :241], 1).astype(np.uint8)


# ------------------------------------------------------------------------- sparse global attention (csrc/sparse.cuh)
# ARCHITECTURE §6 "sparse global attention"; the host plan (which pages are candidates, the virtual table and
# positions) is sparse.py. These are the kernels' arithmetic, bit-exact: the selection is discrete, so the kernel
# and the torch path must pick the same pages.
def sparse_summary(k):
    """kv_summary_kernel: per page of dequantized keys k fp32 [n, nkv, hd] (n a multiple of 256: whole pages) the
    elementwise min and max over its 256 slots -> fp32 [n / 256, nkv, 2, hd] (0 = min, 1 = max), + 0.0 (a -0 becomes
    +0). Stored as bf16: exact (e2m1 x e4m3 has <= 6 significant bits)."""
    p = k.reshape(-1, 256, *k.shape[1:])
    return torch.stack([p.amin(1), p.amax(1)], 2) + 0.0


def sparse_pool(q, sub=None):
    """sparse_pool_kernel: a unit's pooled queries, q bf16 [n, nh, hd] -> fp32 [ceil(n / sub), nh, hd] (sub: rows a
    pooled query, default n): per consecutive block of sub rows, the fp32 sum in row order (sequential, from 0), then /
    its row count (IEEE division)."""
    sub = sub or len(q)
    out = []
    for a in range(0, len(q), sub):
        acc = torch.zeros(q.shape[1:], dtype=torch.float32)
        for r in range(a, min(len(q), a + sub)):
            acc = acc + q[r].float()
        out.append(acc / float(min(len(q), a + sub) - a))
    return torch.stack(out)


def sparse_scores(qv, km, score=0):
    """sparse_score_kernel: a page score per pooled query and q head: qv fp32 [m, nh, hd], km [nc, nkv, 2, hd]
    (bf16-exact) -> fp32 [m, nh, nc] = sum over d in ascending order (sequential fp32 adds from 0) of score 0 (Quest's
    upper bound of q.k over the page) max(fp32(q_d * min_d), fp32(q_d * max_d)), or score 1 (the box centre)
    fp32(q_d * fp32((min_d + max_d) * 0.5)) (exact sum and halving), from the summary of the head's kv head. A 2-d qv
    [nh, hd] gives [nh, nc]."""
    if qv.dim() == 2:
        return sparse_scores(qv[None], km, score)[0]
    m, nh, hd = qv.shape
    nkv = km.shape[1]
    q = qv.view(m, nkv, nh // nkv, hd)
    lo, hi = km[:, :, 0].float().permute(1, 2, 0), km[:, :, 1].float().permute(1, 2, 0)  # [nkv, hd, nc]
    mid = (lo + hi) * 0.5
    acc = torch.zeros(m, nkv, nh // nkv, km.shape[0])
    for d in range(hd):
        qd = q[:, :, :, d, None]
        acc = acc + (torch.maximum(qd * lo[None, :, None, d], qd * hi[None, :, None, d]) if score == 0
                     else qd * mid[None, :, None, d])
    return acc.reshape(m, nh, -1)


def sparse_pick(ub, k, nkv=0):
    """sparse_pick_kernel: s = max over pooled queries and heads of (score - that (query, head)'s max over the
    candidates) (fp32; <= 0, exactly +0 at each one's best page); the k largest s, ties to the lower index -> int64
    candidate indices, ascending. ub [m, nh, nc] (or [nh, nc]). nkv > 0 (sparse r3, MG_SPARSE_HEADS): one pick per kv
    head over its nh / nkv q heads -> [nkv, k]."""
    d = ub - ub.amax(-1, keepdim=True)
    if nkv:
        d = d.reshape(-1, nkv, d.shape[-2] // nkv, d.shape[-1]).transpose(0, 1).reshape(nkv, -1, d.shape[-1])
        return torch.stack([torch.sort(-x.amax(0), stable=True).indices[:k].sort().values for x in d])
    s = d.reshape(-1, ub.shape[-1]).amax(0)
    return torch.sort(-s, stable=True).indices[:k].sort().values
