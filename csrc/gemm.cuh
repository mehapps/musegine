// #1 / #2 / #6 / #7 / #2c NVFP4 GEMMs, swap-AB: weight rows are the MMA M dimension, tokens the N dimension.
// Decode (T <= 64): one warp per RT 16-row tiles over the whole K, weights streamed straight into registers with a
// PF-deep prefetch, activations through L1. Prefill: the same per-element MMA sequence (every output element is one
// warp's ascending k-step chain), staged through shared memory with cp.async; so decode rows == prefill rows bit for
// bit, and no element depends on T or on its neighbours (kref module doc, §6 kernel rules).
#pragma once
#include "common.cuh"
#include "smem.h"

namespace mg {

enum Epi : int {
  EPI_PLAIN = 0,    // out fp32 [T, N] = acc * alpha      (W4A4: alpha[t] = ws2 / gs[t]; W4A16: alpha = ws2)
  EPI_SWIGLU = 1,   // W4A4 gate|up, rows interleaved: m bf16 [T, N/2] = bf16(silu(g) * u), amax fp32 [T, N/256]
  EPI_SOFTCAP = 2,  // W4A16 lm_head: out = softcap * tanhf(acc * c)   (c = ws2 * out_mult / softcap, host double)
  EPI_BIAS = 3,     // W4A16: out = acc * ws2 + bias[n]  (ViT fc1)
};

struct GemmArgs {
  const uint8_t* w;    // repacked codes (index.h tile order)
  const uint8_t* ws;   // repacked scales
  const void* a;       // W4A4: activation codes u8 [T, K/2]; W4A16: x bf16 [T, K]
  const uint8_t* as;   // W4A4: activation scales e4m3 [T, K/16]
  const float* gs;     // W4A4: activation global scale fp32 [T]
  const float* bias;   // EPI_BIAS
  void* out;           // fp32 [T, N] or bf16 m [T, N/2]
  float* amax;         // EPI_SWIGLU: [T, N/256]
  int T, N, K;
  float ws2;           // or c (EPI_SOFTCAP)
  float softcap;
  int pre;             // decode: k-steps past the register prefetch to pull into L2 before the PDL wait
  int tmaj;            // prefill: grid.x = token tiles, grid.y = row blocks (prefill perf; 0: the old order)
  float w8;            // w4a16_prefill8: 2^-wsh, the weight's e4m3 range shift (prefill perf r3)
  // decode r6 (MG_XPF): k-steps [0, xn) of every row tile of the NEXT GEMM's weights to pull into L2 (zero: none).
  // xtail 0: before this kernel's PDL wait (DRAM idles under the kernel before it); 1: after its mainloop.
  const uint8_t* xw;
  const uint8_t* xws;
  int xtiles, xks, xn, xa4, xtail, xhint;
};

// perf round 1: before its PDL wait a decode GEMM asks L2 for the next `pre` k-steps of each of its row tiles (one
// contiguous run per tile: codes 512 B, scales 64 B per step), so the DRAM idles of the latency-bound kernel before
// it (glue, attention) fill with this GEMM's weights. A prefetch has no architectural effect: same bits.
__device__ __forceinline__ void prefetch_l2(const void* a) { asm volatile("prefetch.global.L2 [%0];" ::"l"(a)); }
__device__ __forceinline__ void prefetch_l2_last(const void* a) {
  asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
}

// decode r6: the next GEMM's first p.xn k-steps of every row tile (index.h xpf_lines), row tiles dealt to warps
// wid, wid + nw, ...; consecutive lanes take consecutive lines. A prefetch has no architectural effect: same bits.
__device__ __forceinline__ void xpf_issue(const GemmArgs& p, int wid, int nw) {
  if (p.xn <= 0) return;
  const int lane = threadIdx.x & 31;
  for (int64_t rt = wid; rt < p.xtiles; rt += nw)
#pragma unroll 1
    for (int sc = 0; sc < 2; ++sc) {
      int64_t f, c;
      xpf_lines(rt, p.xks, 0, p.xn, p.xa4, sc, &f, &c);
      const uint8_t* b = (sc ? p.xws : p.xw) + f * 128;
      for (int64_t l = lane; l < c; l += 32) {
        if (p.xhint) prefetch_l2_last(b + l * 128);
        else prefetch_l2(b + l * 128);
      }
    }
}
// every warp of the grid (blockDim.x a multiple of 32)
__device__ __forceinline__ void xpf_grid(const GemmArgs& p, bool tail) {
  if (p.xn > 0 && (p.xtail != 0) == tail)
    xpf_issue(p, int(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)), int(gridDim.x * (blockDim.x >> 5)));
}

template <bool W4A4>
__device__ __forceinline__ void prefetch_tiles(const GemmArgs& p, int64_t rt, int s0, int lane) {
  const int KS = p.K / 64;
  const uint8_t* cw = p.w + (rt * KS + s0) * 512;
  for (int l = lane; l < p.pre * 4; l += 32) prefetch_l2(cw + l * 128);
  if constexpr (W4A4) {
    const uint8_t* cs = p.ws + (rt * KS + s0) * 64;
    for (int l = lane; l < (p.pre + 1) / 2; l += 32) prefetch_l2(cs + l * 128);
  } else {
    const uint8_t* cs = p.ws + (rt * (KS / 4) + s0 / 4) * 256;  // 256 B per 4 steps: units s0 / 4 .. last step / 4
    for (int l = lane; l < 2 * ((s0 + p.pre - 1) / 4 - s0 / 4 + 1); l += 32) prefetch_l2(cs + l * 128);
  }
}

__device__ __forceinline__ float silu_f(float g) { return __fdiv_rn(g, __fadd_rn(1.0f, expf(-g))); }

// --------------------------------------------------------------------------------------------- shared epilogue
// acc in the m16n8 C layout: [r][j][0..3] = (row 16 rt + g, token 8 j + 2 t), (.., + 1), (row + 8, ..), (row + 8, +1)
// prefill perf r4: HOIST (W4A4 only) computes the thread's 2 NT alphas once, up front, instead of per element: ncu of
// w4a4_prefill2mb (gu, 2,040 rows) put 19.5% of all warp samples in this epilogue, 64 gs loads + 128 IEEE divides a
// thread, each load re-issued after the previous element's store (may alias) and waited on (long scoreboard), so
// ~13 us a CTA of serial L2 latency with the tensor pipe idle. Same __fdiv_rn on the same gs[tok]: same bits.
template <int EPI, bool W4A4, int RT, int NT, bool HOIST = false>
__device__ __forceinline__ void epilogue(const GemmArgs& p, float (&acc)[RT][NT][4], int64_t rt0, int tok0,
                                         float* red_smem, int warp, int nwarps, int part, int red_tid = -1,
                                         int red_n = 0) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float al[HOIST ? NT : 1][2];
  if constexpr (HOIST && W4A4) {
    float gsv[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = tok0 + 8 * j + 2 * t + e;
        gsv[j][e] = tok < p.T ? __ldg(p.gs + tok) : 1.f;  // (all loads in flight at once)
      }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) al[j][e] = tok0 + 8 * j + 2 * t + e < p.T ? __fdiv_rn(p.ws2, gsv[j][e]) : 0.f;
  }
  auto alpha_of = [&](int tok) -> float {
    if constexpr (W4A4) return tok < p.T ? __fdiv_rn(p.ws2, p.gs[tok]) : 0.f;
    else return p.ws2;
  };
  // the element's alpha: (j, e) is its n-tile and token parity, tok = tok0 + 8 j + 2 t + e
  auto alpha_at = [&](int j, int e, int tok) -> float {
    if constexpr (HOIST && W4A4) return al[j][e];
    else return alpha_of(tok);
  };
  if constexpr (EPI == EPI_SWIGLU) {
    // tile rows 0..7 = gate of column 8 rt + g, rows 8..15 = up of the same column
    const int half = p.N / 2;
    __nv_bfloat16* m = reinterpret_cast<__nv_bfloat16*>(p.out);
    float mx[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) mx[j][0] = mx[j][1] = 0.f;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      int64_t col = (rt0 + r) * 8 + g;
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          int tok = tok0 + 8 * j + 2 * t + e;
          const float alv = alpha_at(j, e, tok);
          float gg = __fmul_rn(acc[r][j][e], alv), uu = __fmul_rn(acc[r][j][2 + e], alv);
          __nv_bfloat16 mv = __float2bfloat16_rn(__fmul_rn(silu_f(gg), uu));
          if (tok < p.T) {
            m[int64_t(tok) * half + col] = mv;
            mx[j][e] = fmaxf(mx[j][e], fabsf(__bfloat162float(mv)));
          }
        }
    }
    // max over the 8 columns of a lane group (exact, order-free), then over the CTA's warps: 128 columns per CTA
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) mx[j][e] = fmaxf(mx[j][e], __shfl_xor_sync(0xffffffffu, mx[j][e], o));
    if (g == 0)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) red_smem[warp * (NT * 8) + 8 * j + 2 * t + e] = mx[j][e];
    __syncthreads();
    // prefill perf r2: a CTA with several token-warp columns reduces each column's amax with that column's threads
    if (red_tid < 0) red_tid = threadIdx.x, red_n = blockDim.x;
    for (int i = red_tid; i < NT * 8; i += red_n) {
      float v = 0.f;
      for (int w = 0; w < nwarps; ++w) v = fmaxf(v, red_smem[w * (NT * 8) + i]);
      int tok = tok0 + i;
      if (tok < p.T) p.amax[int64_t(tok) * (half / PART) + part] = v;
    }
  } else {
    float* out = reinterpret_cast<float*>(p.out);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int64_t row = (rt0 + r) * 16 + g + 8 * h;
        float bias = 0.f;
        if constexpr (EPI == EPI_BIAS) bias = p.bias[row];
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            int tok = tok0 + 8 * j + 2 * t + e;
            float a = acc[r][j][2 * h + e], v;
            if constexpr (EPI == EPI_SOFTCAP) v = __fmul_rn(p.softcap, tanhf(__fmul_rn(a, p.ws2)));
            else if constexpr (EPI == EPI_BIAS) v = __fadd_rn(__fmul_rn(a, alpha_at(j, e, tok)), bias);
            else v = __fmul_rn(a, alpha_at(j, e, tok));
            if (tok < p.T) out[int64_t(tok) * p.N + row] = v;
          }
      }
  }
}

// --------------------------------------------------------------------------------- #1 decode W4A4, raw mxf4nvf4
// grid.x = N / (16 RT WARPS); EPI_SWIGLU needs 16 RT WARPS == 256 (one CTA = 128 m columns = one amax partial).
// Requires K % (64 PF) == 0.
template <int RT, int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a4_decode(GemmArgs p) {
  __shared__ float red[WARPS * NT * 8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const int64_t rt0 = (int64_t(blockIdx.x) * WARPS + warp) * RT;
  const uint4* wp = reinterpret_cast<const uint4*>(p.w) + lane;
  const uint32_t* sp = reinterpret_cast<const uint32_t*>(p.ws) + sfa_row(lane);
  uint4 a[PF][RT];
  uint32_t sa[PF][RT];
  // weights do not depend on the previous kernel: start streaming them before the dependency wait
#pragma unroll
  for (int q = 0; q < PF; ++q)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      int64_t tile = (rt0 + r) * KS + q;
      a[q][r] = ldg_nc_v4(wp + tile * 32);
      sa[q][r] = ldg_nc_u32(sp + tile * 16);
    }
  if (p.pre > 0)
#pragma unroll
    for (int r = 0; r < RT; ++r) prefetch_tiles<true>(p, rt0 + r, PF, lane);
  xpf_grid(p, false);
  pdl_wait();
  // 32-bit row offsets (T * K / 2 < 2^31) keep the per-n-tile state at one register each; padding columns read a
  // valid row and are never stored
  const uint8_t* abase = reinterpret_cast<const uint8_t*>(p.a) + 4 * t;
  uint32_t aoff[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) aoff[j] = uint32_t(min(8 * j + g, p.T - 1)) * uint32_t(p.K / 16);
  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  for (int s0 = 0; s0 < KS; s0 += PF) {
#pragma unroll
    for (int q = 0; q < PF; ++q) {
      const int s = s0 + q;
      uint32_t b0[NT], b1[NT], sb[NT];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        b0[j] = ldg_u32(abase + aoff[j] * 8 + s * 32);
        b1[j] = ldg_u32(abase + aoff[j] * 8 + s * 32 + 16);
        sb[j] = ldg_u32(p.as + aoff[j] + s * 4);
      }
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NT; ++j) mma_nvf4(acc[r][j], reinterpret_cast<const uint32_t*>(&a[q][r]), b0[j], b1[j],
                                              sa[q][r], sb[j]);
      const int sn = s + PF;
      if (sn < KS) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          int64_t tile = (rt0 + r) * KS + sn;
          a[q][r] = ldg_nc_v4(wp + tile * 32);
          sa[q][r] = ldg_nc_u32(sp + tile * 16);
        }
      }
    }
  }
  xpf_grid(p, true);
  pdl_launch();
  epilogue<EPI, true, RT, NT>(p, acc, rt0, 0, red, warp, WARPS, blockIdx.x);
}

// --------------------------------------------------------------- #1 decode W4A4, CUDA-core dequant (T <= 4)
// Same repacked weights; e2m1 -> f16 with the hardware cvt (common.cuh e2m1x8_to_f16x8), 8 products summed exactly
// in f16 (|sum| <= 288 in quarter units fits 11 bits), then one fp32 FMA per 8 products with the exact e4m3 x e4m3
// scale product.
__device__ __forceinline__ float dot8_f16(const uint32_t w[4], const uint32_t x[4]) {
  __half2 acc = __float2half2_rn(0.f);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w[i]), *reinterpret_cast<const __half2*>(&x[i]), acc);
  return __fadd_rn(__low2float(acc), __high2float(acc));
}

template <int WARPS, int EPI>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a4_decode_cc(GemmArgs p) {
  constexpr int RT = 1, NT = 1;
  __shared__ float red[WARPS * NT * 8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const int64_t rt0 = int64_t(blockIdx.x) * WARPS + warp;
  const uint4* wp = reinterpret_cast<const uint4*>(p.w) + lane;
  const uint8_t* sp = p.ws;
  pdl_wait();
  float sum[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};  // [row half][token]
  for (int s = 0; s < KS; ++s) {
    int64_t tile = rt0 * KS + s;
    uint4 wv = ldg_nc_v4(wp + tile * 32);
    uint32_t swg = ldg_u32(sp + tile * 64 + g * 4), swh = ldg_u32(sp + tile * 64 + (g + 8) * 4);
    uint32_t wf[4][4];
    e2m1x8_to_f16x8(wv.x, wf[0]);  // row g,     k 8t..
    e2m1x8_to_f16x8(wv.y, wf[1]);  // row g + 8, k 8t..
    e2m1x8_to_f16x8(wv.z, wf[2]);  // row g,     k 32 + 8t..
    e2m1x8_to_f16x8(wv.w, wf[3]);  // row g + 8, k 32 + 8t..
    const int blo = t >> 1, bhi = 2 + (t >> 1);
    float sw[2][2] = {{e4m3_to_f32((swg >> (8 * blo)) & 255), e4m3_to_f32((swg >> (8 * bhi)) & 255)},
                      {e4m3_to_f32((swh >> (8 * blo)) & 255), e4m3_to_f32((swh >> (8 * bhi)) & 255)}};
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      int tok = min(n, p.T - 1);
      const uint8_t* ar = reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * (p.K / 2);
      uint32_t x0 = ldg_u32(ar + s * 32 + 4 * t), x1 = ldg_u32(ar + s * 32 + 16 + 4 * t);
      uint32_t sa = ldg_u32(p.as + int64_t(tok) * (p.K / 16) + s * 4);
      float salo = e4m3_to_f32((sa >> (8 * blo)) & 255), sahi = e4m3_to_f32((sa >> (8 * bhi)) & 255);
      uint32_t xf0[4], xf1[4];
      e2m1x8_to_f16x8(x0, xf0);
      e2m1x8_to_f16x8(x1, xf1);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        sum[h][n] = __fmaf_rn(dot8_f16(wf[h], xf0), __fmul_rn(sw[h][0], salo), sum[h][n]);
        sum[h][n] = __fmaf_rn(dot8_f16(wf[2 + h], xf1), __fmul_rn(sw[h][1], sahi), sum[h][n]);
      }
    }
  }
  // the 4 lanes of a group cover the 64 k of each step: fixed xor order, identical on all 4 lanes
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      sum[h][n] = __fadd_rn(sum[h][n], __shfl_xor_sync(0xffffffffu, sum[h][n], 1));
      sum[h][n] = __fadd_rn(sum[h][n], __shfl_xor_sync(0xffffffffu, sum[h][n], 2));
    }
  float acc[RT][NT][4];
  // lane t takes tokens 2t, 2t + 1 (only t < 2 are real: T <= 4)
#pragma unroll
  for (int e = 0; e < 2; ++e)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = 0.f;
#pragma unroll
      for (int n = 0; n < 4; ++n) v = (2 * t + e == n) ? sum[h][n] : v;
      acc[0][0][2 * h + e] = v;
    }
  pdl_launch();
  epilogue<EPI, true, RT, NT>(p, acc, rt0, 0, red, warp, WARPS, blockIdx.x);
}

// ---------------------------------------------------------------------------- #2 decode W4A16, bf16 mma.sync
// K % (64 PF) == 0 and K % 256 == 0.
__device__ __forceinline__ void w4a16_dequant(const uint4& c, uint32_t sc2, uint32_t ag[8], uint32_t ah[8]) {
  // c.x / c.y: row g elements 0..7 / 8..15 of the lane's 16-k block; c.z / c.w: row g + 8. sc2: e4m3 scales (g, g+8)
  uint32_t sg = bf16x2_bcast(e4m3_to_f32(sc2 & 255)), sh = bf16x2_bcast(e4m3_to_f32((sc2 >> 8) & 255));
  e2m1x8_to_bf16x8(c.x, ag);
  e2m1x8_to_bf16x8(c.y, ag + 4);
  e2m1x8_to_bf16x8(c.z, ah);
  e2m1x8_to_bf16x8(c.w, ah + 4);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ag[i] = bf16x2_mul(ag[i], sg);  // exact: <= 6 significant bits, no subnormals (index.h / kref module doc)
    ah[i] = bf16x2_mul(ah[i], sh);
  }
}

// the decode loop (shared by w4a16_decode and decode r5's fused q|k|v|gate kernel, ops_gemm.cu): acc of row tiles
// rt0 .. rt0 + RT - 1, every element one ascending k-step chain
template <int RT, int NT, int PF>
__device__ __forceinline__ void w4a16_decode_main(const GemmArgs& p, int64_t rt0, float (&acc)[RT][NT][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const uint4* wp = reinterpret_cast<const uint4*>(p.w) + lane;
  const uint8_t* sp = p.ws + lane * 8;
  uint4 a[PF][RT];
  uint32_t sa[PF][RT];
#pragma unroll
  for (int q = 0; q < PF; ++q)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      a[q][r] = ldg_nc_v4(wp + ((rt0 + r) * KS + q) * 32);
      sa[q][r] = *reinterpret_cast<const uint16_t*>(sp + ((rt0 + r) * (KS / 4) + q / 4) * 256 + 2 * (q % 4));
    }
  if (p.pre > 0)
#pragma unroll
    for (int r = 0; r < RT; ++r) prefetch_tiles<false>(p, rt0 + r, PF, lane);
  xpf_grid(p, false);
  pdl_wait();
  const uint8_t* xbase = reinterpret_cast<const uint8_t*>(p.a) + 32 * t;
  uint32_t xoff[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) xoff[j] = uint32_t(min(8 * j + g, p.T - 1)) * uint32_t(p.K) * 2u;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  for (int s0 = 0; s0 < KS; s0 += PF) {
#pragma unroll
    for (int q = 0; q < PF; ++q) {
      const int s = s0 + q;
      uint4 x[NT][2];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        x[j][0] = ldg_v4(xbase + xoff[j] + s * 128);
        x[j][1] = ldg_v4(xbase + xoff[j] + s * 128 + 16);
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint32_t ag[8], ah[8];
        w4a16_dequant(a[q][r], sa[q][r], ag, ah);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint32_t* xw = reinterpret_cast<const uint32_t*>(&x[j][0]);
#pragma unroll
          for (int m = 0; m < 4; ++m)
            mma_bf16(acc[r][j], ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1], xw[2 * m], xw[2 * m + 1]);
        }
      }
      const int sn = s + PF;
      if (sn < KS) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          a[q][r] = ldg_nc_v4(wp + ((rt0 + r) * KS + sn) * 32);
          sa[q][r] = *reinterpret_cast<const uint16_t*>(sp + ((rt0 + r) * (KS / 4) + sn / 4) * 256 + 2 * (sn % 4));
        }
      }
    }
  }
}

template <int RT, int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a16_decode(GemmArgs p) {
  const int warp = threadIdx.x >> 5;
  const int64_t rt0 = (int64_t(blockIdx.x) * WARPS + warp) * RT;
  float acc[RT][NT][4];
  w4a16_decode_main<RT, NT, PF>(p, rt0, acc);
  xpf_grid(p, true);
  pdl_launch();
  epilogue<EPI, false, RT, NT>(p, acc, rt0, 0, nullptr, warp, WARPS, blockIdx.x);
}

// ------------------------------------------------------------ #2 decode W4A16, warp-specialized dequant (decode r4)
// w4a16_decode runs one warp per 16-row tile: q|k|v|gate is 544 warps and o_proj 416 on 170 SMs, about one warp per
// scheduler, and each k-step costs that warp ~170 instructions (SASS: e2m1 -> bf16 byte permutes, 16 HMUL2, scale
// conversion) plus a dependent x load and 4 chained HMMAs. Single-warp issue (~0.5 IPC) makes the chain ~9 us for
// o_proj and ~15 us for q|k|v|gate whatever the prefetch, so o_proj stayed ~9-11 us after attention even with all of
// its weights in L2 (perf round 2's deep prefetch: no gain). Here a CTA owns one row tile: WS_P producer warps
// dequantize k-steps s = WS_P u + w (warp w) with w4a16_dequant into shared memory in A-fragment order and stage the
// step's x words, and one consumer warp runs the MMA chain from shared memory, k-steps ascending, exactly
// w4a16_decode's mma_bf16 calls on the same register values: same bits (decode == prefill == batched == alone).
// Stages: WS_ST rings of WS_P steps, named barriers FULL(st) / EMPTY(st) (160 threads). Before the PDL wait the
// producers load their first WS_PP steps of codes, dequantize the first WS_ST stages and L2-prefetch p.pre steps
// (weights only); x is read only after the wait.
constexpr int WS_P = 4, WS_ST = 2, WS_PP = 4;
static_assert(WS_P == 4 && WS_ST <= WS_PP && WS_PP % 2 == 0, "scale unit = 4 k-steps; x double buffer");
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void prefetch_l1(const void* a) { asm volatile("prefetch.global.L1 [%0];" ::"l"(a)); }

template <int NT, int EPI>
__global__ void __launch_bounds__((WS_P + 1) * 32) w4a16_decode_ws(GemmArgs p) {
  extern __shared__ __align__(16) uint8_t wsm[];
  constexpr int SB = w4a16_ws_step_bytes(NT), NTH = (WS_P + 1) * 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64, NU = KS / WS_P;
  const int64_t rt = blockIdx.x;
  auto frag = [&](int st, int w) { return reinterpret_cast<uint4*>(wsm + (st * WS_P + w) * SB) + lane; };
  xpf_grid(p, false);
  if (warp < WS_P) {  // ------------------------------------------------------------------------------ producers
    const int w = warp;
    const uint4* wp = reinterpret_cast<const uint4*>(p.w) + (rt * KS + w) * 32 + lane;
    const uint8_t* sp = p.ws + lane * 8 + rt * (KS / 4) * 256 + 2 * w;  // step 4u + w: unit u, entry w
    uint4 a[WS_PP];
    uint32_t sa[WS_PP];
#pragma unroll
    for (int q = 0; q < WS_PP; ++q)
      if (q < NU) {
        a[q] = ldg_nc_v4(wp + int64_t(q) * WS_P * 32);
        sa[q] = *reinterpret_cast<const uint16_t*>(sp + q * 256);
      }
    if (w == 0 && p.pre > 0) prefetch_tiles<false>(p, rt, WS_PP * WS_P, lane);
    auto put_frag = [&](int st, const uint4& c, uint32_t s2) {
      uint32_t ag[8], ah[8];
      w4a16_dequant(c, s2, ag, ah);
      uint4* f = frag(st, w);
#pragma unroll
      for (int m = 0; m < 4; ++m) f[m * 32] = make_uint4(ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1]);
    };
#pragma unroll
    for (int q = 0; q < WS_ST; ++q)  // (WS_ST <= WS_PP: the first stages' codes are in registers)
      if (q < NU) put_frag(q, a[q], sa[q]);
    pdl_wait();
    // x rows of the step: lane (g, t) holds row min(8 j + g, T - 1), bytes 32 t .. 32 t + 31 (w4a16_decode's loads)
    const uint8_t* xbase = reinterpret_cast<const uint8_t*>(p.a) + 32 * t;
    uint32_t xoff[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) xoff[j] = uint32_t(min(8 * j + g, p.T - 1)) * uint32_t(p.K) * 2u;
    {  // the rows into L1 once (every producer of every CTA reads them; codes bypass L1)
      const uint8_t* x0 = reinterpret_cast<const uint8_t*>(p.a);
      const int lines = min(p.T, 8 * NT) * p.K * 2 / 128;
      for (int l = w * 32 + lane; l < lines; l += WS_P * 32) prefetch_l1(x0 + int64_t(l) * 128);
    }
    uint4 xr[2][NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      xr[0][j][0] = ldg_v4(xbase + xoff[j] + w * 128);
      xr[0][j][1] = ldg_v4(xbase + xoff[j] + w * 128 + 16);
    }
    for (int u0 = 0; u0 < NU; u0 += WS_PP) {
#pragma unroll
      for (int q = 0; q < WS_PP; ++q) {
        const int u = u0 + q, st = u % WS_ST, xb = q & 1;  // (WS_PP even: xb == u & 1)
        if (u < NU) {
          const int s = WS_P * u + w;
          if (u + 1 < NU)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              xr[xb ^ 1][j][0] = ldg_v4(xbase + xoff[j] + (s + WS_P) * 128);
              xr[xb ^ 1][j][1] = ldg_v4(xbase + xoff[j] + (s + WS_P) * 128 + 16);
            }
          if (u >= WS_ST) {
            named_sync(1 + WS_ST + st, NTH);  // the consumer is done with this stage's previous use
            put_frag(st, a[q], sa[q]);
          }
          uint4* xs = reinterpret_cast<uint4*>(wsm + (st * WS_P + w) * SB + 2048) + lane;
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            xs[(2 * j) * 32] = xr[xb][j][0];
            xs[(2 * j + 1) * 32] = xr[xb][j][1];
          }
          if (u + WS_PP < NU) {
            a[q] = ldg_nc_v4(wp + int64_t(u + WS_PP) * WS_P * 32);
            sa[q] = *reinterpret_cast<const uint16_t*>(sp + (u + WS_PP) * 256);
          }
          named_arrive(1 + st, NTH);
        }
      }
    }
    if (p.xn > 0 && p.xtail) xpf_issue(p, int(blockIdx.x) * WS_P + warp, int(gridDim.x) * WS_P);
    pdl_launch();
    return;
  }
  // -------------------------------------------------------------------------------------------------- consumer
  pdl_wait();
  float acc[1][NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;
  for (int u0 = 0; u0 < NU; u0 += WS_ST) {
#pragma unroll
    for (int st = 0; st < WS_ST; ++st) {
      const int u = u0 + st;
      if (u < NU) {
        named_sync(1 + st, NTH);
#pragma unroll
        for (int w = 0; w < WS_P; ++w) {  // k-step WS_P u + w: ascending
          const uint4* f = frag(st, w);
          const uint4* xs = reinterpret_cast<const uint4*>(wsm + (st * WS_P + w) * SB + 2048) + lane;
          uint4 af[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) af[m] = f[m * 32];
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            uint4 x0 = xs[(2 * j) * 32], x1 = xs[(2 * j + 1) * 32];
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int m = 0; m < 4; ++m) mma_bf16(acc[0][j], af[m].x, af[m].y, af[m].z, af[m].w, xw[2 * m], xw[2 * m + 1]);
          }
        }
        if (u + WS_ST < NU) named_arrive(1 + WS_ST + st, NTH);  // (no producer waits past the last uses)
      }
    }
  }
  pdl_launch();
  epilogue<EPI, false, 1, NT>(p, acc, rt, 0, nullptr, 0, 1, blockIdx.x);
}

// ------------------------------------------------------------------------------- #6 prefill W4A4 (smem staged)
// CTA = 16 rows x RT x WARPS weight rows by 64 tokens (8 n-tiles), STAGES-deep cp.async pipeline over 64-k steps.
// Activation rows are staged with a 48-byte stride (bank-conflict-free fragment reads).
// prefill perf: p.tmaj puts the token tiles on grid.x, so the ~170-340 resident CTAs are a few row blocks x every
// token tile and each weight tile comes from DRAM once (the old row-major order streamed all of gate|up's 150 MB,
// > the 96 MB L2, once per 64-token tile: 4.8 GB a layer, DRAM-bound). MINB = 2: two CTAs per SM (<= 128 regs).
// Scheduling only: every element's MMA chain is unchanged (same bits).
template <int RT, int WARPS, int EPI, int STAGES, int MINB = 1>
__global__ void __launch_bounds__(WARPS * 32, MINB) w4a4_prefill(GemmArgs p) {
  constexpr int NT = 8, TOK = 64, TILES = RT * WARPS;
  constexpr int A_BYTES = TILES * 512, AS_BYTES = TILES * 64, B_BYTES = TOK * 48, BS_BYTES = TOK * 4;
  constexpr int STAGE = A_BYTES + AS_BYTES + B_BYTES + BS_BYTES;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const int rblk = p.tmaj ? blockIdx.y : blockIdx.x;
  const int64_t cta_rt = int64_t(rblk) * TILES;
  const int tok0 = (p.tmaj ? blockIdx.x : blockIdx.y) * TOK;
  const uint8_t* act = reinterpret_cast<const uint8_t*>(p.a);
  auto load = [&](int s, int st) {
    uint8_t* base = smem + st * STAGE;
    for (int i = threadIdx.x; i < TILES * 32; i += WARPS * 32) {  // 16-byte chunks of the weight tiles
      int tl = i / 32, c = i % 32;
      cp_async16(base + tl * 512 + c * 16, p.w + ((cta_rt + tl) * KS + s) * 512 + c * 16);
    }
    for (int i = threadIdx.x; i < TILES * 4; i += WARPS * 32) {
      int tl = i / 4, c = i % 4;
      cp_async16(base + A_BYTES + tl * 64 + c * 16, p.ws + ((cta_rt + tl) * KS + s) * 64 + c * 16);
    }
    for (int i = threadIdx.x; i < TOK * 2; i += WARPS * 32) {
      int n = i / 2, c = i % 2, tok = min(tok0 + n, p.T - 1);
      cp_async16(base + A_BYTES + AS_BYTES + n * 48 + c * 16, act + int64_t(tok) * (p.K / 2) + s * 32 + c * 16);
    }
    for (int i = threadIdx.x; i < TOK; i += WARPS * 32) {
      int tok = min(tok0 + i, p.T - 1);
      uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(base + A_BYTES + AS_BYTES + B_BYTES + i * 4));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(p.as + int64_t(tok) * (p.K / 16) + s * 4));
    }
  };
  pdl_wait();
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KS) load(st, st);
    cp_async_commit();
  }
  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  for (int s = 0; s < KS; ++s) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (s + STAGES - 1 < KS) load(s + STAGES - 1, (s + STAGES - 1) % STAGES);
    cp_async_commit();
    const uint8_t* base = smem + (s % STAGES) * STAGE;
    uint32_t b0[NT], b1[NT], sb[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint8_t* br = base + A_BYTES + AS_BYTES + (8 * j + g) * 48 + 4 * t;
      b0[j] = *reinterpret_cast<const uint32_t*>(br);
      b1[j] = *reinterpret_cast<const uint32_t*>(br + 16);
      sb[j] = *reinterpret_cast<const uint32_t*>(base + A_BYTES + AS_BYTES + B_BYTES + (8 * j + g) * 4);
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int tl = warp * RT + r;
      uint4 a = *reinterpret_cast<const uint4*>(base + tl * 512 + lane * 16);
      uint32_t sa = *reinterpret_cast<const uint32_t*>(base + A_BYTES + tl * 64 + sfa_row(lane) * 4);
#pragma unroll
      for (int j = 0; j < NT; ++j) mma_nvf4(acc[r][j], reinterpret_cast<const uint32_t*>(&a), b0[j], b1[j], sa, sb[j]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  pdl_launch();
  epilogue<EPI, true, RT, NT>(p, acc, cta_rt + warp * RT, tok0, reinterpret_cast<float*>(smem), warp, WARPS, rblk);
}

// ------------------------------------------------------------------------- #6 v2 prefill W4A4 (prefill perf r2)
// v1 (256 rows x 64 tokens a CTA) moves 36 B of codes + scales per row and per token every 64-k step for 2.1 MFLOP:
// 182 FLOP/B of L2 -> SM traffic, so 895 TFLOPS needs ~4.9 TB/s of L2 reads (gu and down both stall at ~890 with
// nothing else near its limit). v2: CTA = WM x WN warps, warp tile RT row tiles x 64 tokens (4 x 2 x 4: 256 rows x
// 128 tokens, 128 accumulators a thread, one CTA per SM): 303 FLOP/B, each A fragment feeds 8 MMAs and each B
// fragment 4 (v1: 2), B fragments by ldmatrix.x4 (two n-tiles each), activation scales stored transposed
// ([g][n / 8], 8 WN + 4 words a row: conflict-free LDS.128 = 4 n-tiles' sb), per-thread copy pointers precomputed.
// Bits: every element is still one warp's acc chain over k-steps 0..KS-1 of the same mma_nvf4 on the same fragment
// registers (a, sa from the same smem bytes as v1; b0 / b1 / sb equal v1's LDS.32 values, emulated in
// tests/test_phase2_build.py), so v2 == v1 == decode bit for bit; only the tile and warp layout change.
// One v2 k-step of a warp on the stage at base: fragment loads, then RT x NT MMAs (shared by v2 and v2mb, prefill perf
// r3, so both run the same per-element chain on the same bytes).
template <int RT, int NT>
__device__ __forceinline__ void v2_mma_step(float (&acc)[RT][NT][4], const uint8_t* base, int b_lane, int sb_lane,
                                            int a_lane, int sa_lane) {
  uint32_t b0[NT], b1[NT], sb[NT];
#pragma unroll
  for (int jj = 0; jj < NT / 2; ++jj) {
    uint32_t r4[4];
    ldmatrix_x4(r4, base + b_lane + jj * 16 * 48);
    b0[2 * jj] = r4[0], b1[2 * jj] = r4[1], b0[2 * jj + 1] = r4[2], b1[2 * jj + 1] = r4[3];
  }
#pragma unroll
  for (int q = 0; q < NT / 4; ++q) {
    uint4 v = *reinterpret_cast<const uint4*>(base + sb_lane + q * 16);
    sb[4 * q] = v.x, sb[4 * q + 1] = v.y, sb[4 * q + 2] = v.z, sb[4 * q + 3] = v.w;
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    uint4 a = *reinterpret_cast<const uint4*>(base + a_lane + r * 512);
    uint32_t sa = *reinterpret_cast<const uint32_t*>(base + sa_lane + r * 64);
#pragma unroll
    for (int j = 0; j < NT; ++j) mma_nvf4(acc[r][j], reinterpret_cast<const uint32_t*>(&a), b0[j], b1[j], sa, sb[j]);
  }
}

// prefill perf r3: KSUB k-steps per stage (one cp.async group and one barrier per KSUB steps; KSUB = 1 is r2's v2).
// Stage layout per k-step unchanged; k-step s lives in sub-stage ((s / KSUB) % STAGES) * KSUB + s % KSUB.
template <int WM, int WN, int RT, int EPI, int STAGES, int KSUB = 1>
__global__ void __launch_bounds__(WM * WN * 32, 1) w4a4_prefill2(GemmArgs p) {
  constexpr int NT = 8, NTH = WM * WN * 32, TOK = 64 * WN, TILES = RT * WM, BSW = 8 * WN + 4;
  constexpr int A_BYTES = TILES * 512, AS_BYTES = TILES * 64, B_BYTES = TOK * 48, BS_BYTES = 8 * BSW * 4;
  constexpr int STAGE = A_BYTES + AS_BYTES + B_BYTES + BS_BYTES, WCH = TILES * 32 / NTH, ACH = TOK * 2 / NTH;
  static_assert(STAGE % 16 == 0 && TILES * 32 % NTH == 0 && TOK * 2 % NTH == 0 && TILES * 4 <= NTH && TOK <= NTH,
                "w4a4_prefill2 layout");
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp / WN, wn = warp % WN;
  const int KS = p.K / 64;  // (launcher: KS % KSUB == 0)
  const int rblk = p.tmaj ? blockIdx.y : blockIdx.x;
  const int64_t cta_rt = int64_t(rblk) * TILES;
  const int tok0 = (p.tmaj ? blockIdx.x : blockIdx.y) * TOK;
  // copy sources at k-step 0 (+ s * 512 / 64 / 32 / 4 per step) and their offsets in a stage
  const uint8_t* wsrc[WCH];
  int wdst[WCH];
#pragma unroll
  for (int q = 0; q < WCH; ++q) {
    const int i = threadIdx.x + q * NTH, tl = i / 32, c = i % 32;
    wsrc[q] = p.w + (cta_rt + tl) * KS * 512 + c * 16;
    wdst[q] = tl * 512 + c * 16;
  }
  const uint8_t* asrc[ACH];
  int adst[ACH];
#pragma unroll
  for (int q = 0; q < ACH; ++q) {
    const int i = threadIdx.x + q * NTH, n = i / 2, c = i % 2;
    asrc[q] = reinterpret_cast<const uint8_t*>(p.a) + int64_t(min(tok0 + n, p.T - 1)) * (p.K / 2) + c * 16;
    adst[q] = A_BYTES + AS_BYTES + n * 48 + c * 16;
  }
  const bool has_s = threadIdx.x < TILES * 4, has_bs = threadIdx.x < TOK;
  const uint8_t* ssrc = p.ws + (cta_rt + threadIdx.x / 4) * KS * 64 + (threadIdx.x % 4) * 16;
  const int sdst = A_BYTES + (threadIdx.x / 4) * 64 + (threadIdx.x % 4) * 16;
  const uint8_t* bsrc = p.as + int64_t(min(tok0 + int(threadIdx.x), p.T - 1)) * (p.K / 16);
  const int bdst = A_BYTES + AS_BYTES + B_BYTES + ((threadIdx.x % 8) * BSW + threadIdx.x / 8) * 4;
  auto load = [&](int s, int st) {
    uint8_t* base = smem + st * STAGE;
#pragma unroll
    for (int q = 0; q < WCH; ++q) cp_async16(base + wdst[q], wsrc[q] + s * 512);
#pragma unroll
    for (int q = 0; q < ACH; ++q) cp_async16(base + adst[q], asrc[q] + s * 32);
    if (has_s) cp_async16(base + sdst, ssrc + s * 64);
    if (has_bs) {
      uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(base + bdst));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(bsrc + s * 4));
    }
  };
  pdl_wait();
  const int SS = KS / KSUB;
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < SS)
#pragma unroll
      for (int u = 0; u < KSUB; ++u) load(st * KSUB + u, st * KSUB + u);
    cp_async_commit();
  }
  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  // ldmatrix row of lane L: token 16 jj + 8 (L >> 4) + (L & 7) of the warp's 64, bytes 16 ((L >> 3) & 1)
  const int b_lane = A_BYTES + AS_BYTES + (64 * wn + 8 * (lane >> 4) + (lane & 7)) * 48 + ((lane >> 3) & 1) * 16;
  const int sb_lane = A_BYTES + AS_BYTES + B_BYTES + ((lane >> 2) * BSW + 8 * wn) * 4;
  const int a_lane = wm * RT * 512 + lane * 16, sa_lane = A_BYTES + wm * RT * 64 + sfa_row(lane) * 4;
  for (int ss = 0; ss < SS; ++ss) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (ss + STAGES - 1 < SS) {
      const int sn = ss + STAGES - 1;
#pragma unroll
      for (int u = 0; u < KSUB; ++u) load(sn * KSUB + u, (sn % STAGES) * KSUB + u);
    }
    cp_async_commit();
#pragma unroll
    for (int u = 0; u < KSUB; ++u)
      v2_mma_step<RT, NT>(acc, smem + ((ss % STAGES) * KSUB + u) * STAGE, b_lane, sb_lane, a_lane, sa_lane);
  }
  cp_async_wait<0>();
  __syncthreads();
  pdl_launch();
  epilogue<EPI, true, RT, NT>(p, acc, cta_rt + wm * RT, tok0 + 64 * wn, reinterpret_cast<float*>(smem) + wn * WM * NT * 8,
                              wm, WM, rblk, wm * 32 + lane, WM * 32);
}

// --------------------------------------------------------- #6 v2mb prefill W4A4, mbarrier pipeline (prefill perf r3)
// v2 at 1,101 TFLOPS pulls ~3.6 TB/s of L2 (13.8 KB a CTA k-step), below the ~4.9 TB/s v1 reached, so v2 is not
// L2-bound; one CTA per SM with a CTA barrier every k-step keeps both warps of each sub-partition in the same phase
// (wait, barrier, fragment reads) with the tensor pipe draining. v2mb drops the CTA barrier: per stage a full mbarrier
// (each thread's cp.async.mbarrier.arrive.noinc: completes when every thread's copies landed) and an empty mbarrier
// (each thread arrives after its fragment reads). Thread copies for k-step s + D (D = STAGES - 2) go into the stage
// of step s + D - STAGES = s - 2 once every thread left it, so warps drift up to one k-step apart. (A dedicated copy
// warp would make 9 warps = 3 on one sub-partition: <= 168 registers, and the 128 accumulators spill.)
// Each thread issues exactly v2's copies and the MMA warps run v2_mma_step: v2mb == v2 == decode bit for bit.
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

// prefill perf r4: HOIST = the epilogue with the alphas computed once (MG_GEMM_V2 6; same bits).
template <int WM, int WN, int RT, int EPI, int STAGES, bool HOIST = false>
__global__ void __launch_bounds__(WM * WN * 32, 1) w4a4_prefill2mb(GemmArgs p) {
  constexpr int NT = 8, NTH = WM * WN * 32, TOK = 64 * WN, TILES = RT * WM, BSW = 8 * WN + 4, D = STAGES - 2;
  constexpr int A_BYTES = TILES * 512, AS_BYTES = TILES * 64, B_BYTES = TOK * 48, BS_BYTES = 8 * BSW * 4;
  constexpr int STAGE = A_BYTES + AS_BYTES + B_BYTES + BS_BYTES, WCH = TILES * 32 / NTH, ACH = TOK * 2 / NTH;
  static_assert(STAGE % 16 == 0 && TILES * 32 % NTH == 0 && TOK * 2 % NTH == 0 && TILES * 4 <= NTH && TOK <= NTH &&
                    D >= 1, "w4a4_prefill2mb layout");
  extern __shared__ __align__(16) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  float* red = reinterpret_cast<float*>(empty + STAGES);  // the SwiGLU amax partials (own region: no drain barrier)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp / WN, wn = warp % WN;
  const int KS = p.K / 64;
  const int rblk = p.tmaj ? blockIdx.y : blockIdx.x;
  const int64_t cta_rt = int64_t(rblk) * TILES;
  const int tok0 = (p.tmaj ? blockIdx.x : blockIdx.y) * TOK;
  const uint8_t* wsrc[WCH];  // v2's per-thread copy pointers
  int wdst[WCH];
#pragma unroll
  for (int q = 0; q < WCH; ++q) {
    const int i = threadIdx.x + q * NTH, tl = i / 32, c = i % 32;
    wsrc[q] = p.w + (cta_rt + tl) * KS * 512 + c * 16;
    wdst[q] = tl * 512 + c * 16;
  }
  const uint8_t* asrc[ACH];
  int adst[ACH];
#pragma unroll
  for (int q = 0; q < ACH; ++q) {
    const int i = threadIdx.x + q * NTH, n = i / 2, c = i % 2;
    asrc[q] = reinterpret_cast<const uint8_t*>(p.a) + int64_t(min(tok0 + n, p.T - 1)) * (p.K / 2) + c * 16;
    adst[q] = A_BYTES + AS_BYTES + n * 48 + c * 16;
  }
  const bool has_s = threadIdx.x < TILES * 4, has_bs = threadIdx.x < TOK;
  const uint8_t* ssrc = p.ws + (cta_rt + threadIdx.x / 4) * KS * 64 + (threadIdx.x % 4) * 16;
  const int sdst = A_BYTES + (threadIdx.x / 4) * 64 + (threadIdx.x % 4) * 16;
  const uint8_t* bsrc = p.as + int64_t(min(tok0 + int(threadIdx.x), p.T - 1)) * (p.K / 16);
  const int bdst = A_BYTES + AS_BYTES + B_BYTES + ((threadIdx.x % 8) * BSW + threadIdx.x / 8) * 4;
  auto load = [&](int s) {  // k-step s into stage s % STAGES, then this thread's arrive on its full barrier
    const int st = s % STAGES;
    uint8_t* base = smem + st * STAGE;
#pragma unroll
    for (int q = 0; q < WCH; ++q) cp_async16(base + wdst[q], wsrc[q] + s * 512);
#pragma unroll
    for (int q = 0; q < ACH; ++q) cp_async16(base + adst[q], asrc[q] + s * 32);
    if (has_s) cp_async16(base + sdst, ssrc + s * 64);
    if (has_bs) {
      uint32_t d = smem_u32(base + bdst);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(bsrc + s * 4));
    }
    cp_async_mbar_arrive(&full[st]);
  };
  if (threadIdx.x == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) mbar_init(&full[st], NTH), mbar_init(&empty[st], NTH);
    mbar_init_fence();
  }
  __syncthreads();
  pdl_wait();
  for (int s = 0; s < D && s < KS; ++s) load(s);
  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  const int b_lane = A_BYTES + AS_BYTES + (64 * wn + 8 * (lane >> 4) + (lane & 7)) * 48 + ((lane >> 3) & 1) * 16;
  const int sb_lane = A_BYTES + AS_BYTES + B_BYTES + ((lane >> 2) * BSW + 8 * wn) * 4;
  const int a_lane = wm * RT * 512 + lane * 16, sa_lane = A_BYTES + wm * RT * 64 + sfa_row(lane) * 4;
  for (int s = 0; s < KS; ++s) {
    const int sn = s + D;
    if (sn < KS) {
      if (sn >= STAGES) mbar_wait(&empty[sn % STAGES], ((sn / STAGES) + 1) & 1);  // step sn - STAGES released
      load(sn);
    }
    const int st = s % STAGES;
    mbar_wait(&full[st], (s / STAGES) & 1);
    v2_mma_step<RT, NT>(acc, smem + st * STAGE, b_lane, sb_lane, a_lane, sa_lane);
    mbar_arrive(&empty[st]);  // (release: this thread's fragment reads of the stage are done)
  }
  pdl_launch();
  epilogue<EPI, true, RT, NT, HOIST>(p, acc, cta_rt + wm * RT, tok0 + 64 * wn, red + wn * WM * NT * 8, wm, WM, rblk,
                                     wm * 32 + lane, WM * 32);
}

// ------------------------------------------- #6 v2p prefill W4A4, persistent mbarrier pipeline (prefill perf r4)
// v2mb's protocol over one stream of (tile, k-step) pairs: a CTA owns tiles L = blockIdx.x, + gridDim.x, ... (L in
// the grid order v2mb's blocks have: token tile fastest under p.tmaj), and its step g = i KS + s (i-th own tile)
// lives in stage g % STAGES. Each thread copies step g + D while the warps compute step g, so the copies of a tile's
// first D steps are in flight during the previous tile's last steps and its epilogue: no pipeline fill per tile, no
// CTA launch / barrier-init / pointer setup per tile (one CTA per SM for the whole GEMM). The copy pointers follow
// the tile being copied (re-derived when the copy stream enters a new tile); the stage / round counters run
// incrementally (STAGES 5 made v2mb divide by 5 twice a step on the uniform pipe). The SwiGLU amax partials reuse
// `red` every tile: a warp writes the next tile's partials only after its step D of that tile, which needs every
// thread's copy of step D, issued only after that thread left this tile's epilogue (KS > D; shorter K gets a CTA
// barrier per tile; tests/test_phase2_build.py replays both). Each element is still one warp's ascending k chain of v2_mma_step on the same bytes, and the
// epilogue is HOIST's: v2p == v2mb == decode bit for bit.
template <int WM, int WN, int RT, int EPI, int STAGES>
__global__ void __launch_bounds__(WM * WN * 32, 1) w4a4_prefill2p(GemmArgs p) {
  constexpr int NT = 8, NTH = WM * WN * 32, TOK = 64 * WN, TILES = RT * WM, BSW = 8 * WN + 4, D = STAGES - 2;
  constexpr int A_BYTES = TILES * 512, AS_BYTES = TILES * 64, B_BYTES = TOK * 48, BS_BYTES = 8 * BSW * 4;
  constexpr int STAGE = A_BYTES + AS_BYTES + B_BYTES + BS_BYTES, WCH = TILES * 32 / NTH, ACH = TOK * 2 / NTH;
  static_assert(STAGE % 16 == 0 && TILES * 32 % NTH == 0 && TOK * 2 % NTH == 0 && TILES * 4 <= NTH && TOK <= NTH &&
                    D >= 1, "w4a4_prefill2p layout");
  extern __shared__ __align__(16) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  float* red = reinterpret_cast<float*>(empty + STAGES);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp / WN, wn = warp % WN;
  const int KS = p.K / 64;
  const int nrb = p.N / (16 * TILES), ntb = (p.T + TOK - 1) / TOK, ntiles = nrb * ntb;
  const int my_tiles = (ntiles - int(blockIdx.x) + int(gridDim.x) - 1) / int(gridDim.x);  // (launcher: >= 1)
  auto rblk_of = [&](int L) { return p.tmaj ? L / ntb : L % nrb; };
  auto tok0_of = [&](int L) { return (p.tmaj ? L % ntb : L / nrb) * TOK; };
  // copy sources of the tile being copied, at its k-step 0 (v2's per-thread copies)
  const uint8_t* wsrc[WCH];
  const uint8_t* asrc[ACH];
  const uint8_t* ssrc;
  const uint8_t* bsrc;
  int wdst[WCH], adst[ACH];
#pragma unroll
  for (int q = 0; q < WCH; ++q) {
    const int i = threadIdx.x + q * NTH;
    wdst[q] = (i / 32) * 512 + (i % 32) * 16;
  }
#pragma unroll
  for (int q = 0; q < ACH; ++q) {
    const int i = threadIdx.x + q * NTH;
    adst[q] = A_BYTES + AS_BYTES + (i / 2) * 48 + (i % 2) * 16;
  }
  auto set_src = [&](int L) {
    const int64_t rt = int64_t(rblk_of(L)) * TILES;
    const int t0 = tok0_of(L);
#pragma unroll
    for (int q = 0; q < WCH; ++q) {
      const int i = threadIdx.x + q * NTH;
      wsrc[q] = p.w + (rt + i / 32) * KS * 512 + (i % 32) * 16;
    }
#pragma unroll
    for (int q = 0; q < ACH; ++q) {
      const int i = threadIdx.x + q * NTH;
      asrc[q] = reinterpret_cast<const uint8_t*>(p.a) + int64_t(min(t0 + i / 2, p.T - 1)) * (p.K / 2) + (i % 2) * 16;
    }
    ssrc = p.ws + (rt + threadIdx.x / 4) * KS * 64 + (threadIdx.x % 4) * 16;
    bsrc = p.as + int64_t(min(t0 + int(threadIdx.x), p.T - 1)) * (p.K / 16);
  };
  const bool has_s = threadIdx.x < TILES * 4, has_bs = threadIdx.x < TOK;
  const int sdst = A_BYTES + (threadIdx.x / 4) * 64 + (threadIdx.x % 4) * 16;
  const int bdst = A_BYTES + AS_BYTES + B_BYTES + ((threadIdx.x % 8) * BSW + threadIdx.x / 8) * 4;
  const uint32_t sm0 = smem_u32(smem), full0 = smem_u32(full), empty0 = smem_u32(empty);
  auto load = [&](int s, int st) {  // k-step s of the copy tile into stage st, then this thread's full arrive
    const uint32_t base = sm0 + st * STAGE;
#pragma unroll
    for (int q = 0; q < WCH; ++q)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + wdst[q]), "l"(wsrc[q] + s * 512));
#pragma unroll
    for (int q = 0; q < ACH; ++q)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + adst[q]), "l"(asrc[q] + s * 32));
    if (has_s) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + sdst), "l"(ssrc + s * 64));
    if (has_bs) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(base + bdst), "l"(bsrc + s * 4));
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(full0 + 8 * st) : "memory");
  };
  auto wait = [&](uint32_t bar, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  };
  if (threadIdx.x == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) mbar_init(&full[st], NTH), mbar_init(&empty[st], NTH);
    mbar_init_fence();
  }
  __syncthreads();
  pdl_wait();
  const int total = my_tiles * KS;  // steps of the stream
  // copy cursor: stream step gc = ic KS + sc (tile ic of this CTA), stage stc = gc % STAGES, round rc = gc / STAGES
  int ic = 0, sc = 0, stc = 0, rc = 0;
  set_src(int(blockIdx.x));
  auto copy_next = [&] {  // copy stream step gc, then advance the cursor
    load(sc, stc);
    if (++stc == STAGES) stc = 0, ++rc;
    if (++sc == KS) {
      sc = 0;
      if (++ic < my_tiles) set_src(int(blockIdx.x) + ic * int(gridDim.x));
    }
  };
  for (int g = 0; g < D && g < total; ++g) copy_next();
  const int b_lane = A_BYTES + AS_BYTES + (64 * wn + 8 * (lane >> 4) + (lane & 7)) * 48 + ((lane >> 3) & 1) * 16;
  const int sb_lane = A_BYTES + AS_BYTES + B_BYTES + ((lane >> 2) * BSW + 8 * wn) * 4;
  const int a_lane = wm * RT * 512 + lane * 16, sa_lane = A_BYTES + wm * RT * 64 + sfa_row(lane) * 4;
  int g = 0, st = 0, r = 0;  // compute cursor: step g in stage st, round r
  for (int i = 0; i < my_tiles; ++i) {
    const int L = int(blockIdx.x) + i * int(gridDim.x);
    float acc[RT][NT][4];
#pragma unroll
    for (int q = 0; q < RT; ++q)
#pragma unroll
      for (int j = 0; j < NT; ++j) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
    for (int s = 0; s < KS; ++s, ++g) {
      if (g + D < total) {  // copy step g + D into the stage of step g + D - STAGES = g - 2 once every thread left it
        if (g + D >= STAGES) wait(empty0 + 8 * stc, (rc + 1) & 1);
        copy_next();
      }
      wait(full0 + 8 * st, r & 1);
      v2_mma_step<RT, NT>(acc, smem + st * STAGE, b_lane, sb_lane, a_lane, sa_lane);
      mbar_arrive(&empty[st]);  // (release: this thread's fragment reads of the stage are done)
      if (++st == STAGES) st = 0, ++r;
    }
    if (i + 1 == my_tiles) pdl_launch();
    const int rb = rblk_of(L);
    epilogue<EPI, true, RT, NT, true>(p, acc, int64_t(rb) * TILES + wm * RT, tok0_of(L) + 64 * wn,
                                      red + wn * WM * NT * 8, wm, WM, rb, wm * 32 + lane, WM * 32);
    if (KS <= D) __syncthreads();  // (else the next tile's step D orders `red`: its copies follow every epilogue)
  }
}

// ------------------------------------------------------------------------------ #7 prefill W4A16 (smem staged)
// CTA = 16 x RT x WARPS rows by 64 tokens; 64-k steps; the 256 B scale unit of each tile is staged every step.
// x rows staged with a 144-byte stride.
template <int RT, int WARPS, int EPI, int STAGES>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a16_prefill(GemmArgs p) {
  constexpr int NT = 8, TOK = 64, TILES = RT * WARPS;
  constexpr int A_BYTES = TILES * 512, AS_BYTES = TILES * 256, B_BYTES = TOK * 144;
  constexpr int STAGE = A_BYTES + AS_BYTES + B_BYTES;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const int rblk = p.tmaj ? blockIdx.y : blockIdx.x;  // prefill perf: as w4a4_prefill
  const int64_t cta_rt = int64_t(rblk) * TILES;
  const int tok0 = (p.tmaj ? blockIdx.x : blockIdx.y) * TOK;
  const uint8_t* x = reinterpret_cast<const uint8_t*>(p.a);
  auto load = [&](int s, int st) {
    uint8_t* base = smem + st * STAGE;
    for (int i = threadIdx.x; i < TILES * 32; i += WARPS * 32) {
      int tl = i / 32, c = i % 32;
      cp_async16(base + tl * 512 + c * 16, p.w + ((cta_rt + tl) * KS + s) * 512 + c * 16);
    }
    for (int i = threadIdx.x; i < TILES * 16; i += WARPS * 32) {
      int tl = i / 16, c = i % 16;
      cp_async16(base + A_BYTES + tl * 256 + c * 16, p.ws + ((cta_rt + tl) * (KS / 4) + s / 4) * 256 + c * 16);
    }
    for (int i = threadIdx.x; i < TOK * 8; i += WARPS * 32) {
      int n = i / 8, c = i % 8, tok = min(tok0 + n, p.T - 1);
      cp_async16(base + A_BYTES + AS_BYTES + n * 144 + c * 16, x + (int64_t(tok) * p.K + s * 64) * 2 + c * 16);
    }
  };
  pdl_wait();
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KS) load(st, st);
    cp_async_commit();
  }
  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  for (int s = 0; s < KS; ++s) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (s + STAGES - 1 < KS) load(s + STAGES - 1, (s + STAGES - 1) % STAGES);
    cp_async_commit();
    const uint8_t* base = smem + (s % STAGES) * STAGE;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int tl = warp * RT + r;
      uint4 c = *reinterpret_cast<const uint4*>(base + tl * 512 + lane * 16);
      uint32_t sc2 = *reinterpret_cast<const uint16_t*>(base + A_BYTES + tl * 256 + lane * 8 + 2 * (s % 4));
      uint32_t ag[8], ah[8];
      w4a16_dequant(c, sc2, ag, ah);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint8_t* xr = base + A_BYTES + AS_BYTES + (8 * j + g) * 144 + 32 * t;
        uint4 x0 = *reinterpret_cast<const uint4*>(xr), x1 = *reinterpret_cast<const uint4*>(xr + 16);
        uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m)
          mma_bf16(acc[r][j], ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1], xw[2 * m], xw[2 * m + 1]);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  pdl_launch();
  epilogue<EPI, false, RT, NT>(p, acc, cta_rt + warp * RT, tok0, nullptr, warp, WARPS, rblk);
}

// ------------------------------------------------------------- #7x8 prefill W4A16 weights x e4m3 activations (r3)
// MG_PROJ_FP8 (default off; new numerics, kref.gemm_w4a16_x8): q|k|v|gate / o_proj prefill rows with e4m3 activations
// (act_quant8: per-token gs = 448 / amax) and the NVFP4 weight rounded to e4m3 in registers (e2m1 x scale x 2^-wsh is
// exact in f16, then one cvt.rn.satfinite), e4m3 m16n8k32 MMAs with fp32 accumulate: 2x the bf16 rate. NVFP4 can't
// stay exact here: e2m1 x e4m3 needs 5 significant bits (e4m3 has 4), and the block-scaled mxf8f6f4 kind takes ue8m0
// per 32, not e4m3 per 16. CTA = WARPS x 16 rows by 128 tokens (16 n-tiles a warp: the per-warp dequant feeds 32
// MMAs a k-step), activation rows staged unpadded (64 B: the LDS.128 phases of 2 rows x 64 B hit 32 banks).
// Each element is one warp's ascending k-step chain (per-row numerics: batched == alone, chunked == whole).
__device__ __forceinline__ void e2m1x16_to_e4m3x16(uint32_t lo, uint32_t hi, uint32_t sc, uint32_t out[4]) {
  uint32_t h[8];
  e2m1x8_to_f16x8(lo, h);
  e2m1x8_to_f16x8(hi, h + 4);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = f16x2_to_e4m3x2(f16x2_mul(h[2 * i], sc)) | (f16x2_to_e4m3x2(f16x2_mul(h[2 * i + 1], sc)) << 16);
}

template <int WARPS, int STAGES, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB) w4a16_prefill8(GemmArgs p) {
  constexpr int NT = 16, TOK = 128, TILES = WARPS, NTH = WARPS * 32;
  constexpr int A_BYTES = TILES * 512, AS_BYTES = TILES * 256, B_BYTES = TOK * 64;
  constexpr int STAGE = A_BYTES + AS_BYTES + B_BYTES;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const int rblk = p.tmaj ? blockIdx.y : blockIdx.x;
  const int64_t cta_rt = int64_t(rblk) * TILES;
  const int tok0 = (p.tmaj ? blockIdx.x : blockIdx.y) * TOK;
  const uint8_t* x = reinterpret_cast<const uint8_t*>(p.a);
  auto load = [&](int s, int st) {
    uint8_t* base = smem + st * STAGE;
    for (int i = threadIdx.x; i < TILES * 32; i += NTH) {
      int tl = i / 32, c = i % 32;
      cp_async16(base + tl * 512 + c * 16, p.w + ((cta_rt + tl) * KS + s) * 512 + c * 16);
    }
    for (int i = threadIdx.x; i < TILES * 16; i += NTH) {
      int tl = i / 16, c = i % 16;
      cp_async16(base + A_BYTES + tl * 256 + c * 16, p.ws + ((cta_rt + tl) * (KS / 4) + s / 4) * 256 + c * 16);
    }
    for (int i = threadIdx.x; i < TOK * 4; i += NTH) {
      int n = i / 4, c = i % 4, tok = min(tok0 + n, p.T - 1);
      cp_async16(base + A_BYTES + AS_BYTES + n * 64 + c * 16, x + int64_t(tok) * p.K + s * 64 + c * 16);
    }
  };
  pdl_wait();
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KS) load(st, st);
    cp_async_commit();
  }
  float acc[1][NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;
  for (int s = 0; s < KS; ++s) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (s + STAGES - 1 < KS) load(s + STAGES - 1, (s + STAGES - 1) % STAGES);
    cp_async_commit();
    const uint8_t* base = smem + (s % STAGES) * STAGE;
    // lane (g, t): rows g / g + 8, k 16 t .. 16 t + 15 of the step (the W4A16 tile order); ag[i] = k 16 t + 4 i ..
    const uint4 c = *reinterpret_cast<const uint4*>(base + warp * 512 + lane * 16);
    const uint32_t sc2 = *reinterpret_cast<const uint16_t*>(base + A_BYTES + warp * 256 + lane * 8 + 2 * (s % 4));
    uint32_t ag[4], ah[4];
    e2m1x16_to_e4m3x16(c.x, c.y, f16x2_bcast(__fmul_rn(e4m3_to_f32(sc2 & 255), p.w8)), ag);
    e2m1x16_to_e4m3x16(c.z, c.w, f16x2_bcast(__fmul_rn(e4m3_to_f32(sc2 >> 8), p.w8)), ah);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint4 xv = *reinterpret_cast<const uint4*>(base + A_BYTES + AS_BYTES + (8 * j + g) * 64 + 16 * t);
      mma_e4m3(acc[0][j], ag[0], ah[0], ag[1], ah[1], xv.x, xv.y);
      mma_e4m3(acc[0][j], ag[2], ah[2], ag[3], ah[3], xv.z, xv.w);
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  pdl_launch();
  epilogue<EPI_PLAIN, true, 1, NT>(p, acc, cta_rt + warp, tok0, nullptr, warp, WARPS, rblk);  // alpha = ws2 / gs[t]
}

// act_quant8 (r3): x bf16 [T, K] -> x8 e4m3 [T, K], gs fp32 [T]: gs = 448 / max(amax, 1e-12), x8 = e4m3(x * gs)
// (kref.act_quant8, bit-exact). One CTA of 256 threads a row, 8 elements a thread step.
__global__ void __launch_bounds__(256) act_quant8_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ x8,
                                                         float* __restrict__ gs, int K) {
  __shared__ float red[8];
  pdl_wait();
  const int64_t row = blockIdx.x;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * K);
  float a = 0.f;
  for (int i = threadIdx.x; i < K / 8; i += 256) {
    const uint4 v = xr[i];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(b[e]);
      a = fmaxf(a, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  a = warp_max(a);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 8; ++w) a = fmaxf(a, red[w]);
  const float g = __fdiv_rn(448.0f, fmaxf(a, 1e-12f));
  if (threadIdx.x == 0) gs[row] = g;
  uint2* xo = reinterpret_cast<uint2*>(x8 + row * K);
  for (int i = threadIdx.x; i < K / 8; i += 256) {
    const uint4 v = xr[i];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint32_t q[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(b[e]);
      q[e] = f32x2_to_e4m3x2(__fmul_rn(f.x, g), __fmul_rn(f.y, g));
    }
    xo[i] = make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16));
  }
  pdl_launch();
}

// ------------------------------------------------------------------------------------------------- repack
// dst[i] = src[row, byte] per the index.h tile order (one launch per weight at load; same bytes, new order)
template <int KIND>  // 0: W4A4 codes, 1: W4A4 scales, 2: W4A16 codes, 3: W4A16 scales
__global__ void repack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t n, int64_t K,
                              int64_t row_bytes, int map, int64_t half) {
  pdl_wait();  // writes: never overlap the previous kernel (PDL)
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
    int64_t row, byte;
    if constexpr (KIND == 0) w4a4_code_src(i, K, map, half, &row, &byte);
    else if constexpr (KIND == 1) w4a4_scale_src(i, K, map, half, &row, &byte);
    else if constexpr (KIND == 2) w4a16_code_src(i, K, &row, &byte);
    else w4a16_scale_src(i, K, &row, &byte);
    dst[i] = src[row * row_bytes + byte];
  }
}

}  // namespace mg
