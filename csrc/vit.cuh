// #10 ViT: exact per-layer weight dequant to bf16 (MXFP8 / NVFP4), a bf16 tensor-core GEMM with the ViT epilogues,
// the fp32 patch-embedding GEMM (+ bilinear position taps), LayerNorm, the q|k|v RoPE step, video pool, pixel
// shuffle. kref: patch_embed, layer_norm, vit_linear, gelu, rope, video_pool, pixel_shuffle.
#pragma once
#include "common.cuh"

namespace mg {

// ------------------------------------------------------------------------------------------------ dequant
// MXFP8: w e4m3 [N, K] x 2^(e - 127) per 32 (e8m0 u8 [N, K/32]) -> bf16 (exact). 8 elements per thread.
__global__ void mxfp8_dequant_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ e8, int64_t n, int K,
                                     __nv_bfloat16* __restrict__ out) {
  pdl_wait();  // the per-layer weight buffer may still be read by the previous layer's GEMM
  for (int64_t i = (blockIdx.x * int64_t(blockDim.x) + threadIdx.x) * 8; i < n; i += int64_t(gridDim.x) * blockDim.x * 8) {
    int64_t row = i / K, k = i % K;
    float s = exp2f(float(int(e8[row * (K / 32) + k / 32]) - 127));
    uint2 v = *reinterpret_cast<const uint2*>(w + i);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = pack_bf16x2(__fmul_rn(e4m3_to_f32(b[2 * j]), s), __fmul_rn(e4m3_to_f32(b[2 * j + 1]), s));
    *reinterpret_cast<uint4*>(out + i) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// NVFP4 codes [N, K/2] + e4m3 [N, K/16] -> bf16 e2m1 x scale (exact; ws2 stays for the epilogue). 16 per thread.
__global__ void nvfp4_dequant_kernel(const uint8_t* __restrict__ c, const uint8_t* __restrict__ sc, int64_t n,
                                     __nv_bfloat16* __restrict__ out) {
  pdl_wait();
  for (int64_t i = (blockIdx.x * int64_t(blockDim.x) + threadIdx.x) * 16; i < n; i += int64_t(gridDim.x) * blockDim.x * 16) {
    uint2 v = *reinterpret_cast<const uint2*>(c + i / 2);
    uint32_t s2 = bf16x2_bcast(e4m3_to_f32(sc[i / 16]));
    uint32_t e[8];
    e2m1x8_to_bf16x8(v.x, e);
    e2m1x8_to_bf16x8(v.y, e + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) e[j] = bf16x2_mul(e[j], s2);
    *reinterpret_cast<uint4*>(out + i) = make_uint4(e[0], e[1], e[2], e[3]);
    *reinterpret_cast<uint4*>(out + i + 8) = make_uint4(e[4], e[5], e[6], e[7]);
  }
}

// ------------------------------------------------------------------------------------------- bf16 GEMM (ViT)
// C [M, N] = A [M, K] (bf16, row-major) . B [N, K]^T (bf16), fp32 accumulation; epilogue v = acc (* ws2) + bias,
// then: fp32 store | fp32 residual add (res += v) | bf16(gelu(v)). CTA 128 x 128, 8 warps (2 x 4), k-step 32,
// 3-stage cp.async, ldmatrix; rows padded to 80 B in smem. Requires K % 32 == 0, N % 128 == 0.
// VE_F32_DEC: VE_F32 through bf16_skinny_kernel below (any M; the drafter's small-M projections).
enum VEpi : int { VE_F32 = 0, VE_RESID = 1, VE_GELU_BF16 = 2, VE_F32_DEC = 3 };

struct VGemmArgs {
  const __nv_bfloat16* a;
  const __nv_bfloat16* b;
  const float* bias;  // [N] or null
  float ws2;          // 1 if none
  float* out;         // VE_F32 / VE_RESID: fp32 [M, N]
  __nv_bfloat16* out_bf;
  int M, N, K;
};

__device__ __forceinline__ float gelu_erf(float x) {
  return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, erff(__fmul_rn(x, 0.70710678118654752f))));
}

template <int EPI>
__global__ void __launch_bounds__(256) vit_gemm_kernel(VGemmArgs p) {
  constexpr int BM = 128, BN = 128, BK = 32, ST = 3, RB = 80;  // row bytes in smem (64 data + 16 pad)
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sa = smem;
  uint8_t* sb = smem + ST * BM * RB;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;  // warp tile 64 x 32
  const int64_t m0 = int64_t(blockIdx.y) * BM, n0 = int64_t(blockIdx.x) * BN;
  const int KS = p.K / BK;
  auto load = [&](int s, int st) {
    for (int i = threadIdx.x; i < BM * 4; i += 256) {
      int r = i / 4, c = i % 4;
      int64_t gm = min(m0 + r, int64_t(p.M) - 1);
      cp_async16(sa + (st * BM + r) * RB + c * 16, p.a + gm * p.K + s * BK + c * 8);
      cp_async16(sb + (st * BN + r) * RB + c * 16, p.b + (n0 + r) * p.K + s * BK + c * 8);
    }
  };
  pdl_wait();
#pragma unroll
  for (int st = 0; st < ST - 1; ++st) {
    if (st < KS) load(st, st);
    cp_async_commit();
  }
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const int mi = lane >> 3, mr = lane & 7;
  for (int s = 0; s < KS; ++s) {
    cp_async_wait<ST - 2>();
    __syncthreads();
    if (s + ST - 1 < KS) load(s + ST - 1, (s + ST - 1) % ST);
    cp_async_commit();
    const uint8_t* A = sa + (s % ST) * BM * RB;
    const uint8_t* B = sb + (s % ST) * BN * RB;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4][4], bfr[4][2];
#pragma unroll
      for (int i = 0; i < 4; ++i)  // A 16x16: matrices (rows 0-7, k 0-7), (rows 8-15, k 0-7), (0-7, 8-15), (8-15, 8-15)
        ldmatrix_x4(af[i], A + (wm * 64 + i * 16 + (mi & 1) * 8 + mr) * RB + (kk * 16 + (mi >> 1) * 8) * 2);
#pragma unroll
      for (int j = 0; j < 4; j += 2) {  // B: rows = n, two n-tiles x (k lo, k hi)
        uint32_t r[4];
        ldmatrix_x4(r, B + (wn * 32 + j * 8 + (mi >> 1) * 8 + mr) * RB + (kk * 16 + (mi & 1) * 8) * 2);
        bfr[j][0] = r[0]; bfr[j][1] = r[1]; bfr[j + 1][0] = r[2]; bfr[j + 1][1] = r[3];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bfr[j][0], bfr[j][1]);
    }
  }
  cp_async_wait<0>();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        int64_t m = m0 + wm * 64 + i * 16 + g + 8 * (e >> 1), n = n0 + wn * 32 + j * 8 + 2 * t + (e & 1);
        if (m >= p.M) continue;
        float v = acc[i][j][e];
        if (p.ws2 != 1.0f) v = __fmul_rn(v, p.ws2);
        if (p.bias) v = __fadd_rn(v, p.bias[n]);
        if constexpr (EPI == VE_F32) p.out[m * p.N + n] = v;
        else if constexpr (EPI == VE_RESID) p.out[m * p.N + n] = __fadd_rn(p.out[m * p.N + n], v);
        else p.out_bf[m * p.N + n] = __float2bfloat16_rn(gelu_erf(v));
      }
}

// ------------------------------------------------------------------- bf16 GEMM, few rows (spec perf, VE_F32_DEC)
// The drafter's conv kernel projections (N 1,664) and selector projection (N 256) over K 6,656 at M = 16 A rows: the
// 128 x 128 CTA above gets 13 (2) CTAs and runs at ~100 GB/s. Here: swap-AB like w4a16_decode (weight rows = MMA M,
// tokens = MMA N, the same per-lane k layout: lane t takes bytes [32 t, 32 t + 32) of each 64-k step of its row and of
// the activation row), one CTA per 16 weight rows, its SK warps each take a fixed K slice (bounds from K only), then
// the slices are summed in warp order through smem. An element's value depends only on its row, column and K, never
// on M or its neighbours (batched == alone). M <= 8 NT per launch (the host loops over 64-row chunks).
// Requires K % 64 == 0, N % 16 == 0.
template <int NT, int SK>
__global__ void __launch_bounds__(SK * 32) bf16_skinny_kernel(VGemmArgs p) {
  __shared__ float red[SK][16][8 * NT];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int64_t n0 = int64_t(blockIdx.x) * 16;
  const int KS = p.K / 64, s0 = warp * KS / SK, s1 = (warp + 1) * KS / SK;
  const uint8_t* wg = reinterpret_cast<const uint8_t*>(p.b + (n0 + g) * p.K) + 32 * t;
  const uint8_t* wh = wg + int64_t(8) * p.K * 2;
  const uint8_t* xb = reinterpret_cast<const uint8_t*>(p.a) + 32 * t;
  uint32_t xoff[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) xoff[j] = uint32_t(min(8 * j + g, p.M - 1)) * uint32_t(p.K) * 2u;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  uint4 nw[4];
  if (s0 < s1) {
    nw[0] = ldg_nc_v4(wg + s0 * 128); nw[1] = ldg_nc_v4(wg + s0 * 128 + 16);
    nw[2] = ldg_nc_v4(wh + s0 * 128); nw[3] = ldg_nc_v4(wh + s0 * 128 + 16);
  }
  pdl_wait();
  for (int s = s0; s < s1; ++s) {
    uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
    if (s + 1 < s1) {
      nw[0] = ldg_nc_v4(wg + (s + 1) * 128); nw[1] = ldg_nc_v4(wg + (s + 1) * 128 + 16);
      nw[2] = ldg_nc_v4(wh + (s + 1) * 128); nw[3] = ldg_nc_v4(wh + (s + 1) * 128 + 16);
    }
    const uint32_t* ag = reinterpret_cast<const uint32_t*>(&cw[0]);
    const uint32_t* ah = reinterpret_cast<const uint32_t*>(&cw[2]);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      uint4 x[2] = {ldg_v4(xb + xoff[j] + s * 128), ldg_v4(xb + xoff[j] + s * 128 + 16)};
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&x[0]);
#pragma unroll
      for (int m = 0; m < 4; ++m) mma_bf16(acc[j], ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1], xw[2 * m], xw[2 * m + 1]);
    }
  }
  pdl_launch();
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][g + 8 * (e >> 1)][8 * j + 2 * t + (e & 1)] = acc[j][e];
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * 8 * NT; i += SK * 32) {
    const int r = i / (8 * NT), m = i % (8 * NT);
    if (m >= p.M) continue;
    float v = red[0][r][m];
#pragma unroll
    for (int w = 1; w < SK; ++w) v = __fadd_rn(v, red[w][r][m]);
    if (p.ws2 != 1.0f) v = __fmul_rn(v, p.ws2);
    if (p.bias) v = __fadd_rn(v, p.bias[n0 + r]);
    p.out[int64_t(m) * p.N + n0 + r] = v;
  }
}

// ----------------------------------------------------------------------------- fp32 patch embedding + position
// out [n, W] = pixels [n, Kp] . w [W, Kp]^T (fp32 CUDA cores) + pos, pos = ((t0 w0 + t1 w1) + t2 w2) + t3 w3 of the
// 32 x 32 table rows idx [hw, 4] with weights wt [hw, 4] (row r uses r % hw). CTA 64 x 64, 256 threads (4 x 4 each).
__global__ void __launch_bounds__(256) patch_embed_kernel(const float* __restrict__ px, const float* __restrict__ w,
                                                          const float* __restrict__ table, const int32_t* __restrict__ idx,
                                                          const float* __restrict__ wt, int n, int Kp, int W, int hw,
                                                          float* __restrict__ out) {
  __shared__ float As[8][64 + 4], Bs[8][64 + 4];
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int64_t m0 = int64_t(blockIdx.y) * 64, n0 = int64_t(blockIdx.x) * 64;
  float acc[4][4] = {};
  pdl_wait();
  for (int k0 = 0; k0 < Kp; k0 += 8) {
    for (int i = threadIdx.x; i < 64 * 8; i += 256) {
      int r = i / 8, kk = i % 8, k = k0 + kk;
      int64_t gm = m0 + r, gn = n0 + r;
      As[kk][r] = (gm < n && k < Kp) ? px[gm * Kp + k] : 0.f;
      Bs[kk][r] = (gn < W && k < Kp) ? w[gn * Kp + k] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(As[kk][ty * 4 + i], Bs[kk][tx * 4 + j], acc[i][j]);
    __syncthreads();
  }
  pdl_launch();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int64_t m = m0 + ty * 4 + i;
    if (m >= n) continue;
    const int32_t* id = idx + (m % hw) * 4;
    const float* ww = wt + (m % hw) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int64_t c = n0 + tx * 4 + j;
      if (c >= W) continue;
      float pos = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(table[int64_t(id[0]) * W + c], ww[0]),
                                                 __fmul_rn(table[int64_t(id[1]) * W + c], ww[1])),
                                       __fmul_rn(table[int64_t(id[2]) * W + c], ww[2])),
                            __fmul_rn(table[int64_t(id[3]) * W + c], ww[3]));
      out[m * W + c] = __fadd_rn(acc[i][j], pos);
    }
  }
}

// ------------------------------------------------------------------------------------------------ LayerNorm
// kref.layer_norm: mean = R256(x) / n; xc = x - mean; r = 1 / sqrt(R256(xc xc) / n + eps); y = (xc r) w + b.
template <int EPT, bool BF16_OUT>
__global__ void __launch_bounds__(256) layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                         const float* __restrict__ b, float eps, float* __restrict__ out,
                                                         __nv_bfloat16* __restrict__ out_bf) {
  constexpr int H = 256 * EPT;
  __shared__ float sm[264];
  pdl_wait();
  const int64_t row = blockIdx.x;
  const int j = threadIdx.x;
  float v[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = x[row * H + j + 256 * i];
  float s = v[0];
#pragma unroll
  for (int i = 1; i < EPT; ++i) s = __fadd_rn(s, v[i]);
  const float mean = __fdiv_rn(tree256(s, sm), float(H));
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = __fsub_rn(v[i], mean);
  float q = __fmul_rn(v[0], v[0]);
#pragma unroll
  for (int i = 1; i < EPT; ++i) q = __fadd_rn(q, __fmul_rn(v[i], v[i]));
  const float r = rms_r(tree256(q, sm), float(H), eps);
  pdl_launch();
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    int c = j + 256 * i;
    float y = __fadd_rn(__fmul_rn(__fmul_rn(v[i], r), w[c]), b[c]);
    if constexpr (BF16_OUT) out_bf[row * H + c] = __float2bfloat16_rn(y);
    else out[row * H + c] = y;
  }
}

// ------------------------------------------------------------------------------------ ViT q|k|v post (RoPE)
// qkv fp32 [n, 3, nh, D] -> q, k (2-D RoPE with the host cos / sin tables [hw, D], row r uses r % hw) and v, bf16.
__global__ void vit_qkv_post_kernel(const float* __restrict__ qkv, const float* __restrict__ cos_t,
                                    const float* __restrict__ sin_t, int n, int nh, int D, int hw,
                                    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                    __nv_bfloat16* __restrict__ v) {
  pdl_wait();
  const int half = D / 2;
  const int64_t total = int64_t(n) * nh * half;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
    int64_t row = i / (nh * half);
    int hh = int((i / half) % nh), e = int(i % half);
    const float* c = cos_t + (row % hw) * D;
    const float* s = sin_t + (row % hw) * D;
#pragma unroll
    for (int part = 0; part < 3; ++part) {
      const float* src = qkv + ((row * 3 + part) * nh + hh) * D;
      float x1 = src[e], x2 = src[e + half];
      __nv_bfloat16* dst = (part == 0 ? q : part == 1 ? k : v) + (row * nh + hh) * D;
      if (part < 2) {
        dst[e] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c[e]), -__fmul_rn(x2, s[e])));
        dst[e + half] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c[e + half]), __fmul_rn(x1, s[e + half])));
      } else {
        dst[e] = __float2bfloat16_rn(x1);
        dst[e + half] = __float2bfloat16_rn(x2);
      }
    }
  }
  pdl_launch();
}

// --------------------------------------------------------------------------------------- pool / shuffle
// kref.video_pool: [t h w, D] -> [t (h/2)(w/2), D], (((x00 + x01) + x10) + x11) * 0.25
__global__ void video_pool_kernel(const float* __restrict__ x, int t, int h, int w, int D, float* __restrict__ out) {
  pdl_wait();
  const int64_t total = int64_t(t) * (h / 2) * (w / 2) * D;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
    int d = int(i % D);
    int64_t cell = i / D;
    int c = int(cell % (w / 2)), r = int((cell / (w / 2)) % (h / 2));
    int64_t f = cell / ((w / 2) * (h / 2));
    const float* b = x + ((f * h + 2 * r) * w + 2 * c) * D + d;
    float s = __fadd_rn(__fadd_rn(__fadd_rn(b[0], b[D]), b[int64_t(w) * D]), b[int64_t(w) * D + D]);
    out[i] = __fmul_rn(s, 0.25f);
  }
  pdl_launch();
}

// kref.pixel_shuffle per frame (t frames of h x w), output cast to bf16: out[cell, 4 c + j] = x[sub-patch j, c]
__global__ void pixel_shuffle_kernel(const float* __restrict__ x, int t, int h, int w, int D,
                                     __nv_bfloat16* __restrict__ out) {
  pdl_wait();
  const int64_t total = int64_t(t) * (h / 2) * (w / 2) * 4 * D;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
    int f4 = int(i % (4 * D));
    int64_t cell = i / (4 * D);
    int c = f4 / 4, j = f4 % 4;
    int cc = int(cell % (w / 2)), rr = int((cell / (w / 2)) % (h / 2));
    int64_t fr = cell / ((w / 2) * (h / 2));
    int64_t src = (fr * h + 2 * rr + (j >> 1)) * w + 2 * cc + (j & 1);
    out[i] = __float2bfloat16_rn(x[src * D + c]);
  }
  pdl_launch();
}

}  // namespace mg
