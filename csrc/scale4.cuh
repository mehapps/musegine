// scale4 (ARCHITECTURE §7 "scale4", MG_SCALE4=1): decode GEMMs that read compact NVFP4 block scales, exact.
// Format (tests/kref.py scale4_*, written offline by scale4.py): per (16-row tile, 64-k step) a 36-byte record of 32
// nibble bytes + 4 escape bytes, and a base byte per physical row. Nibble v < 15 is the scale byte base + v; 15 is an
// escape whose byte is the next of the record's escape bytes in the kref.scale4_order rank; a record with more than 4
// escapes (overflow) takes its scales from the full repacked array (p.ws, kept for prefill). The kernels below are
// w4a4_decode / w4a4_skinny / w4a16_decode (= w4a16_skinny at G = 1) with the scale loads replaced: every MMA gets the
// same scale word from the same e4m3 bytes, so each output bit equals the old kernel's (matrix: "scale4 == old").
//
// Latency: a record is decoded H = PF / 2 k-steps after its load (a ring of decoded words beside the code ring), so
// the decode ALU work and an overflow record's dependent load of the full scales sit H k-steps ahead of their MMA,
// off the load -> MMA path. The common case is 5 ALU ops a step (spread, add); records with an escape (about half)
// add a vote, 2-4 ballots and popcounts.
#pragma once
#include "skinny.cuh"

namespace mg {

constexpr int S4_REC = 36;  // record bytes (kref.S4_REC)
constexpr int S4_ESC = 4;   // escape slots (kref.S4_ESC)

struct S4Args {
  const uint8_t* rec;   // records [N / 16][K / 64][36]
  const uint8_t* base;  // [N] physical rows
  const uint8_t* xrec;  // MG_XPF: the next GEMM's records (its scale lines), nullptr = its full scales (p.xws)
};

__device__ __forceinline__ uint32_t ldg_nc_u16(const void* p) {
  unsigned short r;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_nc_u8(const void* p) {
  unsigned short r;
  asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=h"(r) : "l"(p));
  return r;
}

// 4 nibbles (u16, nibble j = block j) -> byte j; 2 nibbles (u8: row g, row g + 8) -> bytes 0, 1
__device__ __forceinline__ uint32_t s4_spread(uint32_t x, bool a4) {
  return a4 ? (__byte_perm(x, x >> 4, 0x5140) & 0x0F0F0F0Fu) : ((x & 0xFu) | ((x & 0xF0u) << 4));
}

// The scale word an MMA takes (A4: the lane's u32 of its sfa_row, blocks 0..3; A16: its u16, rows g / g + 8 of block
// t) from the spread nibbles v, the lane's base bytes bw and the record's escape word. full: the lane's word in the
// full repacked scales (read only for an overflow record). Warp-uniform control flow (every lane calls it).
template <bool A4>
__device__ __forceinline__ uint32_t s4_word(uint32_t v, uint32_t bw, uint32_t esc, const uint8_t* full) {
  constexpr uint32_t ONES = A4 ? 0x01010101u : 0x0101u;
  constexpr int NJ = A4 ? 4 : 2;
  const uint32_t e = ((v + ONES) >> 4) & ONES;  // byte j: 1 where the nibble is 15
  uint32_t s = v + bw;                          // no carry between bytes: v <= 15, base + 15 <= 255 (scale4.py)
  if (__any_sync(0xffffffffu, e != 0)) {
    const int lane = threadIdx.x & 31;
    // lanes that own a value (A4: the two lanes of a row hold the same word: lanes with bit 1 clear) and those of them
    // ranked before this lane (A4: before its owner)
    const uint32_t own = A4 ? 0x33333333u : 0xffffffffu;
    const uint32_t before = own & ((1u << (A4 ? (lane & ~2) : lane)) - 1u);
    int tot = 0, r = 0;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const uint32_t m = __ballot_sync(0xffffffffu, (e >> (8 * j)) & 1u);
      tot += __popc(m & own);
      r += __popc(m & before);
    }
    if (tot > S4_ESC) return A4 ? ldg_nc_u32(full) : ldg_nc_u16(full);  // overflow record (warp-uniform)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      if ((e >> (8 * j)) & 1u) {
        s = (s & ~(0xFFu << (8 * j))) | (((esc >> (8 * r)) & 0xFFu) << (8 * j));
        ++r;
      }
  }
  return s;
}

// L2 prefetch of k-steps [s0, s0 + p.pre) of row tile rt: codes as prefetch_tiles, then the records' lines
__device__ __forceinline__ void s4_prefetch(const GemmArgs& p, const S4Args& s4, int64_t rt, int s0, int lane) {
  const int KS = p.K / 64;
  const uint8_t* cw = p.w + (rt * KS + s0) * 512;
  for (int l = lane; l < p.pre * 4; l += 32) prefetch_l2(cw + l * 128);
  const int64_t lo = (rt * KS + s0) * S4_REC, hi = lo + int64_t(p.pre) * S4_REC;
  for (int64_t l = lo / 128 + lane; l <= (hi - 1) / 128; l += 32) prefetch_l2(s4.rec + l * 128);
}

// xpf_grid with the next GEMM's records in place of its full scales when it is compact (s4.xrec)
__device__ __forceinline__ void s4_xpf_grid(const GemmArgs& p, const S4Args& s4, bool tail) {
  if (p.xn <= 0 || (p.xtail != 0) != tail) return;
  const int lane = threadIdx.x & 31, wid = int(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const int nw = int(gridDim.x * (blockDim.x >> 5));
  for (int64_t rt = wid; rt < p.xtiles; rt += nw)
#pragma unroll 1
    for (int sc = 0; sc < 2; ++sc) {
      int64_t f, c;
      const uint8_t* b;
      if (sc && s4.xrec) {
        const int64_t lo = rt * p.xks * S4_REC, hi = lo + int64_t(p.xn) * S4_REC;
        f = lo / 128, c = (hi - 1) / 128 - f + 1, b = s4.xrec + f * 128;
      } else {
        xpf_lines(rt, p.xks, 0, p.xn, p.xa4, sc, &f, &c);
        b = (sc ? p.xws : p.xw) + f * 128;
      }
      for (int64_t l = lane; l < c; l += 32) {
        if (p.xhint) prefetch_l2_last(b + l * 128);
        else prefetch_l2(b + l * 128);
      }
    }
}

// --------------------------------------------------------------------------------------- the weight + scale ring
// PF slots of (codes, nibbles, escape word) loads and PF decoded scale words; slot q holds k-step s with s % PF == q.
template <bool A4, int PF>
struct S4Ring {
  static constexpr int H = PF / 2;  // decode distance
  uint4 a[PF];
  uint32_t nb[PF], es[PF], sa[PF];
  const uint4* wp;
  const uint8_t *rp, *ep, *fp;  // the lane's nibbles / the escape word / the lane's full scales, at k-step 0
  uint32_t bw;
  int64_t tile0;

  __device__ __forceinline__ void init(const GemmArgs& p, const S4Args& s4, int64_t rt, int KS) {
    const int lane = threadIdx.x & 31, g = lane >> 2;
    tile0 = rt * KS;
    ep = s4.rec + tile0 * S4_REC + 32;
    wp = reinterpret_cast<const uint4*>(p.w) + lane;
    if constexpr (A4) {
      const int r = sfa_row(lane);
      rp = s4.rec + tile0 * S4_REC + 2 * r;
      fp = p.ws + tile0 * 64 + 4 * r;
      bw = uint32_t(s4.base[rt * 16 + r]) * 0x01010101u;
    } else {
      rp = s4.rec + tile0 * S4_REC + lane;
      fp = p.ws + rt * (KS / 4) * 256 + lane * 8;
      bw = uint32_t(s4.base[rt * 16 + g]) | (uint32_t(s4.base[rt * 16 + g + 8]) << 8);
    }
  }
  __device__ __forceinline__ void load(int q, int s) {
    a[q] = ldg_nc_v4(wp + (tile0 + s) * 32);
    const uint8_t* r = rp + int64_t(s) * S4_REC;
    nb[q] = A4 ? ldg_nc_u16(r) : ldg_nc_u8(r);
    es[q] = ldg_nc_u32(ep + int64_t(s) * S4_REC);  // (the same word in every lane: one transaction)
  }
  __device__ __forceinline__ void decode(int q, int s) {
    const uint8_t* f = A4 ? fp + int64_t(s) * 64 : fp + (s / 4) * 256 + 2 * (s % 4);
    sa[q] = s4_word<A4>(s4_spread(nb[q], A4), bw, es[q], f);
  }
};

// ------------------------------------------------------------------------------------- #1 decode W4A4, scale4
// w4a4_decode<1, NT, WARPS, EPI, PF> with the S4Ring
template <int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a4_decode_s4(GemmArgs p, S4Args s4) {
  using Ring = S4Ring<true, PF>;
  constexpr int H = Ring::H;
  __shared__ float red[WARPS * NT * 8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64;
  const int64_t rt0 = int64_t(blockIdx.x) * WARPS + warp;
  Ring R;
  R.init(p, s4, rt0, KS);
#pragma unroll
  for (int q = 0; q < PF; ++q) R.load(q, q);
  if (p.pre > 0) s4_prefetch(p, s4, rt0, PF, lane);
  s4_xpf_grid(p, s4, false);
  pdl_wait();
  const uint8_t* abase = reinterpret_cast<const uint8_t*>(p.a) + 4 * t;
  uint32_t aoff[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) aoff[j] = uint32_t(min(8 * j + g, p.T - 1)) * uint32_t(p.K / 16);
  float acc[1][NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;
#pragma unroll
  for (int q = 0; q < H; ++q) R.decode(q, q);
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
      for (int j = 0; j < NT; ++j)
        mma_nvf4(acc[0][j], reinterpret_cast<const uint32_t*>(&R.a[q]), b0[j], b1[j], R.sa[q], sb[j]);
      if (s + PF < KS) R.load(q, s + PF);
      if (s + H < KS) R.decode((q + H) % PF, s + H);
    }
  }
  s4_xpf_grid(p, s4, true);
  pdl_launch();
  epilogue<EPI, true, 1, NT>(p, acc, rt0, 0, red, warp, WARPS, blockIdx.x);
}

// ------------------------------------------------------------------------------- spec r8 skinny W4A4, scale4
// w4a4_skinny<1, NT, WARPS, EPI, PF> with the S4Ring (activations staged in shared memory as there)
template <int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a4_skinny_s4(GemmArgs p, S4Args s4) {
  static_assert(SK_KC % PF == 0, "the ring position must follow the stage");
  static_assert(EPI != EPI_SWIGLU || 16 * WARPS == 256, "one SwiGLU amax partial per CTA");
  using Ring = S4Ring<true, PF>;
  constexpr int H = Ring::H, TP = 8 * NT, BUF = TP * (SK_CS + SK_SS);
  extern __shared__ __align__(16) uint8_t sk_smem[];
  __shared__ float red[WARPS * NT * 8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int KS = p.K / 64, NCH = KS / SK_KC;
  const int64_t rt0 = int64_t(blockIdx.x) * WARPS + warp;
  Ring R;
  R.init(p, s4, rt0, KS);
#pragma unroll
  for (int q = 0; q < PF; ++q) R.load(q, q);
  if (p.pre > 0) s4_prefetch(p, s4, rt0, PF, lane);
  s4_xpf_grid(p, s4, false);
  pdl_wait();
  const uint8_t* act = reinterpret_cast<const uint8_t*>(p.a);
  auto fill = [&](int c, int buf) {  // (w4a4_skinny's stage fill)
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
  float acc[1][NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;
  fill(0, 0);
#pragma unroll
  for (int q = 0; q < H; ++q) R.decode(q, q);
  for (int c = 0; c < NCH; ++c) {
    cp_async_wait<0>();
    __syncthreads();
    if (c + 1 < NCH) fill(c + 1, (c + 1) & 1);
    const uint8_t* sc = sk_smem + (c & 1) * BUF;
#pragma unroll
    for (int q8 = 0; q8 < SK_KC; ++q8) {
      const int s = c * SK_KC + q8, q = q8 % PF;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint8_t* br = sc + (8 * j + g) * SK_CS + q8 * 32 + 4 * t;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br), b1 = *reinterpret_cast<const uint32_t*>(br + 16);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(sc + TP * SK_CS + (8 * j + g) * SK_SS + 4 * q8);
        mma_nvf4(acc[0][j], reinterpret_cast<const uint32_t*>(&R.a[q]), b0, b1, R.sa[q], sb);
      }
      if (s + PF < KS) R.load(q, s + PF);
      if (s + H < KS) R.decode((q + H) % PF, s + H);
    }
  }
  s4_xpf_grid(p, s4, true);
  pdl_launch();
  epilogue<EPI, true, 1, NT>(p, acc, rt0, 0, red, warp, WARPS, blockIdx.x);
}

// ------------------------------------------------------------------- #2 decode / skinny W4A16, scale4
// w4a16_skinny<NT, WARPS, EPI, PF>(p, G) with the S4Ring; G = 1 is w4a16_decode<1, NT, WARPS, EPI, PF> (same row tile
// per warp, tokens 0 ..), so one kernel serves both.
template <int NT, int WARPS, int EPI, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a16_s4(GemmArgs p, S4Args s4, int G) {
  using Ring = S4Ring<false, PF>;
  constexpr int H = Ring::H;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int rb = int(blockIdx.x) / G, tok0 = (int(blockIdx.x) % G) * 8 * NT;
  const int64_t rt0 = int64_t(rb) * WARPS + warp;
  const int KS = p.K / 64;
  Ring R;
  R.init(p, s4, rt0, KS);
#pragma unroll
  for (int q = 0; q < PF; ++q) R.load(q, q);
  if (p.pre > 0) s4_prefetch(p, s4, rt0, PF, lane);
  s4_xpf_grid(p, s4, false);
  pdl_wait();
  const uint8_t* xbase = reinterpret_cast<const uint8_t*>(p.a) + 32 * t;
  uint32_t xoff[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) xoff[j] = uint32_t(min(tok0 + 8 * j + g, p.T - 1)) * uint32_t(p.K) * 2u;
  float acc[1][NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;
#pragma unroll
  for (int q = 0; q < H; ++q) R.decode(q, q);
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
      w4a16_dequant(R.a[q], R.sa[q], ag, ah);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&x[j][0]);
#pragma unroll
        for (int m = 0; m < 4; ++m)
          mma_bf16(acc[0][j], ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1], xw[2 * m], xw[2 * m + 1]);
      }
      if (s + PF < KS) R.load(q, s + PF);
      if (s + H < KS) R.decode((q + H) % PF, s + H);
    }
  }
  s4_xpf_grid(p, s4, true);
  pdl_launch();
  epilogue<EPI, false, 1, NT>(p, acc, rt0, tok0, nullptr, warp, WARPS, rb);
}

// ------------------------------------------------------------------------------------- load-time check
// One warp per record (grid-stride): the word every lane would feed the MMA (s4_word, as the GEMMs) vs the full
// repacked scales; *bad += lanes that differ. model.Cuda links a matrix only when this counts 0.
template <bool A4>
__global__ void __launch_bounds__(256) scale4_check_kernel(const uint8_t* rec, const uint8_t* base, const uint8_t* ws,
                                                          int64_t NB, int KS, int* bad) {
  const int lane = threadIdx.x & 31, g = lane >> 2;
  const int64_t nw = int64_t(gridDim.x) * (blockDim.x >> 5);
  int n = 0;
  for (int64_t tile = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5); tile < NB * KS; tile += nw) {
    const int64_t rt = tile / KS;
    const int s = int(tile % KS);
    const uint8_t* r = rec + tile * S4_REC;
    uint32_t got, want;
    if constexpr (A4) {
      const int m = sfa_row(lane);
      const uint8_t* f = ws + tile * 64 + 4 * m;
      got = s4_word<true>(s4_spread(ldg_nc_u16(r + 2 * m), true), uint32_t(base[rt * 16 + m]) * 0x01010101u,
                          ldg_nc_u32(r + 32), f);
      want = ldg_nc_u32(f);
    } else {
      const uint8_t* f = ws + (rt * (KS / 4) + s / 4) * 256 + lane * 8 + 2 * (s % 4);
      got = s4_word<false>(s4_spread(ldg_nc_u8(r + lane), false),
                           uint32_t(base[rt * 16 + g]) | (uint32_t(base[rt * 16 + g + 8]) << 8), ldg_nc_u32(r + 32), f);
      want = ldg_nc_u16(f);
    }
    n += got != want;
  }
  if (n) atomicAdd(bad, n);
}

}  // namespace mg
