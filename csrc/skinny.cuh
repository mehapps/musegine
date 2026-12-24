// spec r8 (ARCHITECTURE §8 "spec r8"): skinny-M decode GEMMs for 17..64 rows (the 32 / 64-row verify buckets), exact.
// Every output element is still one warp's ascending k-step chain of the same mma on the same fragment registers as
// w4a4_decode / w4a16_decode (and so prefill): only where the activation fragments come from (W4A4: a shared-memory
// stage instead of per-warp L1 loads) or which CTA owns which tokens (W4A16) changes. So skinny == decode == prefill,
// verify == single, batched == alone, bit for bit (matrix: "skinny == decode").
//
// W4A4 (w4a4_skinny): w4a4_decode at NT = 4 / 8 issues 3 NT scattered 32-bit loads per lane and k-step (lane g reads
// token 8 j + g: 8 lines a load), ~1,500 / 3,000 L1 wavefronts per SM and k-step for gate|up at 32 / 64 rows against
// ~2,400 cycles of its DRAM time, and gate|up at 64 rows fell back to the smem-staged prefill kernel (156 CTAs, one
// barrier a k-step). Here the CTA stages the activations of SK_KC k-steps for all its tokens once (cp.async, double
// buffered, one barrier per SK_KC steps) and every warp reads its b0 / b1 / sb words from shared memory (conflict-free
// strides), while the weights stream straight into registers exactly as in w4a4_decode (PF-deep prefetch, L2 prefetch
// before the PDL wait, the same xpf hooks).
//
// W4A16 (w4a16_skinny): at 32 / 64 rows w4a16_decode is bound by one warp per 16-row tile running its dequant (~170
// instructions a k-step) and 4 NT bf16 HMMAs (~26 cycles each per sub-partition at the GeForce bf16 rate) in series:
// q|k|v|gate is 544 tiles on 680 sub-partitions. The token columns are split over G CTAs per row block (consecutive
// block ids, so the G copies of a weight line are co-resident and DRAM reads it once); each runs w4a16_decode's loop on
// its own 8 NT / G tokens. Sub-partitions then hold two or more warps whose dequant overlaps the other's MMAs.
#pragma once
#include "gemm.cuh"

namespace mg {

constexpr int SK_KC = 8;                     // k-steps per activation stage (W4A4)
constexpr int SK_CS = 32 * SK_KC + 16;       // codes bytes per token row: word stride 68 = 4 (mod 32), conflict-free
constexpr int SK_SS = 4 * (SK_KC + 4);       // scale bytes per token row: word stride 12, 8 rows on distinct banks
constexpr int w4a4_skinny_smem(int nt) { return 2 * 8 * nt * (SK_CS + SK_SS); }

// grid.x = N / (16 RT WARPS); EPI_SWIGLU needs 16 RT WARPS == 256. K % (64 SK_KC) == 0, K % 256 == 0, SK_KC % PF == 0.
template <int RT, int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a4_skinny(GemmArgs p) {
  static_assert(SK_KC % PF == 0, "the register prefetch ring position must follow the stage");
  static_assert(EPI != EPI_SWIGLU || 16 * RT * WARPS == 256, "one SwiGLU amax partial per CTA");
  constexpr int TP = 8 * NT, BUF = TP * (SK_CS + SK_SS);
  extern __shared__ __align__(16) uint8_t sk_smem[];
  __shared__ float red[WARPS * NT * 8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64, NCH = KS / SK_KC;
  const int64_t rt0 = (int64_t(blockIdx.x) * WARPS + warp) * RT;
  const uint4* wp = reinterpret_cast<const uint4*>(p.w) + lane;
  const uint32_t* sp = reinterpret_cast<const uint32_t*>(p.ws) + sfa_row(lane);
  uint4 a[PF][RT];
  uint32_t sa[PF][RT];
  // (w4a4_decode's prologue: weights don't depend on the previous kernel)
#pragma unroll
  for (int q = 0; q < PF; ++q)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int64_t tile = (rt0 + r) * KS + q;
      a[q][r] = ldg_nc_v4(wp + tile * 32);
      sa[q][r] = ldg_nc_u32(sp + tile * 16);
    }
  if (p.pre > 0)
#pragma unroll
    for (int r = 0; r < RT; ++r) prefetch_tiles<true>(p, rt0 + r, PF, lane);
  xpf_grid(p, false);
  pdl_wait();
  const uint8_t* act = reinterpret_cast<const uint8_t*>(p.a);
  // stage c of the activations: token row n (padding rows read row T - 1, as w4a4_decode's min(8 j + g, T - 1)):
  // codes of k-steps [c SK_KC, (c + 1) SK_KC) at n SK_CS, their scale words at TP SK_CS + n SK_SS
  auto fill = [&](int c, int buf) {
    uint8_t* sc = sk_smem + buf * BUF;
    constexpr int NC = TP * 2 * SK_KC, NS = TP * (SK_KC / 4);
    for (int i = threadIdx.x; i < NC + NS; i += WARPS * 32) {
      if (i < NC) {
        const int n = i / (2 * SK_KC), u = i % (2 * SK_KC), row = min(n, p.T - 1);
        cp_async16(sc + n * SK_CS + 16 * u, act + int64_t(row) * (p.K / 2) + int64_t(c) * (SK_KC * 32) + 16 * u);
      } else {
        const int k = i - NC, n = k / (SK_KC / 4), u = k % (SK_KC / 4), row = min(n, p.T - 1);
        cp_async16(sc + TP * SK_CS + n * SK_SS + 16 * u,
                   p.as + int64_t(row) * (p.K / 16) + int64_t(c) * (SK_KC * 4) + 16 * u);
      }
    }
    cp_async_commit();
  };
  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  fill(0, 0);
  for (int c = 0; c < NCH; ++c) {
    cp_async_wait<0>();
    __syncthreads();  // stage c landed for every thread; stage c - 1 (the buffer refilled next) fully read
    if (c + 1 < NCH) fill(c + 1, (c + 1) & 1);
    const uint8_t* sc = sk_smem + (c & 1) * BUF;
#pragma unroll
    for (int q8 = 0; q8 < SK_KC; ++q8) {
      const int s = c * SK_KC + q8, q = q8 % PF;  // (s % PF == q8 % PF: SK_KC is a multiple of PF)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint8_t* br = sc + (8 * j + g) * SK_CS + q8 * 32 + 4 * t;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br), b1 = *reinterpret_cast<const uint32_t*>(br + 16);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(sc + TP * SK_CS + (8 * j + g) * SK_SS + 4 * q8);
#pragma unroll
        for (int r = 0; r < RT; ++r)
          mma_nvf4(acc[r][j], reinterpret_cast<const uint32_t*>(&a[q][r]), b0, b1, sa[q][r], sb);
      }
      const int sn = s + PF;
      if (sn < KS) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int64_t tile = (rt0 + r) * KS + sn;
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

// grid.x = (N / (16 WARPS)) G: block b = row block b / G, token group b % G (tokens [8 NT grp, 8 NT (grp + 1))).
template <int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a16_skinny(GemmArgs p, int G) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int rb = int(blockIdx.x) / G, tok0 = (int(blockIdx.x) % G) * 8 * NT;
  const int64_t rt0 = int64_t(rb) * WARPS + warp;
  const int KS = p.K / 64;
  // (w4a16_decode_main with x rows min(tok0 + 8 j + g, T - 1))
  const uint4* wp = reinterpret_cast<const uint4*>(p.w) + lane;
  const uint8_t* sp = p.ws + lane * 8;
  uint4 a[PF];
  uint32_t sa[PF];
#pragma unroll
  for (int q = 0; q < PF; ++q) {
    a[q] = ldg_nc_v4(wp + (rt0 * KS + q) * 32);
    sa[q] = *reinterpret_cast<const uint16_t*>(sp + (rt0 * (KS / 4) + q / 4) * 256 + 2 * (q % 4));
  }
  if (p.pre > 0) prefetch_tiles<false>(p, rt0, PF, lane);
  xpf_grid(p, false);
  pdl_wait();
  const uint8_t* xbase = reinterpret_cast<const uint8_t*>(p.a) + 32 * t;
  uint32_t xoff[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) xoff[j] = uint32_t(min(tok0 + 8 * j + g, p.T - 1)) * uint32_t(p.K) * 2u;
  float acc[1][NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;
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
      uint32_t ag[8], ah[8];
      w4a16_dequant(a[q], sa[q], ag, ah);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&x[j][0]);
#pragma unroll
        for (int m = 0; m < 4; ++m)
          mma_bf16(acc[0][j], ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1], xw[2 * m], xw[2 * m + 1]);
      }
      const int sn = s + PF;
      if (sn < KS) {
        a[q] = ldg_nc_v4(wp + (rt0 * KS + sn) * 32);
        sa[q] = *reinterpret_cast<const uint16_t*>(sp + (rt0 * (KS / 4) + sn / 4) * 256 + 2 * (sn % 4));
      }
    }
  }
  xpf_grid(p, true);
  pdl_launch();
  epilogue<EPI, false, 1, NT>(p, acc, rt0, tok0, nullptr, warp, WARPS, rb);
}

}  // namespace mg
