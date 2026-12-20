// Index math shared by the kernels and the CPU tests (ARCHITECTURE §6 kernel rules, §10.4): weight tile orders,
// MMA fragment coordinates, page / ring slots, attention split boundaries, the sampler hash, and software NVFP4 /
// e4m3 rounding (host reference only; kernels use the hardware cvt). Everything here compiles as plain C++20.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define MG_HD __host__ __device__ __forceinline__
#else
#define MG_HD inline
#endif

namespace mg {

constexpr int SPLIT = 512;      // attention key split (kref.SPLIT): splits sit at absolute multiples of 512
constexpr int PART = 128;       // edit / amax partial tile (kref.PART)
constexpr int PAGE = 256;       // tokens per pool page (kvpool.PAGE)
constexpr float ACT_RANGE = 2688.0f;
// splits per attention group (phase 2 cuda, ARCHITECTURE §6): splits fold into a group state, groups fold into the
// row's state, both ascending; the group size is per layer kind and identical in decode and prefill kernels.
constexpr int G_GLOBAL = 8;     // 4,096 keys (window A perf: was 32)
constexpr int G_SLIDING = 1;    // == kref's single-level combine
constexpr int G_VIT = 1;

// ------------------------------------------------------------------------------------------- W4A4 tile order (#1, #6)
// Weight W [N, K] NVFP4 (codes u8 [N, K/2], e4m3 scales [N, K/16]) is repacked at load into tiles of 16 rows x 64 k
// in the mma.m16n8k64 A-fragment order (CUTLASS SM120_16x8x64_TN_VS ALayout): tile (nb, kb) at byte
// (nb * K/64 + kb) * 512; lane L (g = L/4, t = L%4) owns 16 bytes = regs r 0..3: row g + 8 (r & 1),
// k = 8 t + 32 (r >> 1) + 2 b (+1 in the high nibble) of byte b. Scales: 64 B per tile, row m at 4 m, block j at +j.
// A physical tile row maps to a logical weight row through `row_map` (identity, or the gate|up interleave).

enum RowMap : int { ROWS_PLAIN = 0, ROWS_SWIGLU = 1 };

// physical (repacked) row -> logical row of the fused [gate; up] weight: tile rows 0..7 = gate 8 nb.., 8..15 = up
MG_HD int64_t logical_row(int64_t prow, int map, int64_t half) {
  if (map == ROWS_PLAIN) return prow;
  int64_t nb = prow / 16, p = prow % 16;
  return p < 8 ? 8 * nb + p : half + 8 * nb + (p - 8);
}

// repacked code byte -> (logical row, source byte within the row)
MG_HD void w4a4_code_src(int64_t dst, int64_t K, int map, int64_t half, int64_t* row, int64_t* byte) {
  int64_t tile = dst / 512, in = dst % 512, KB = K / 64;
  int L = int(in / 16), r = int((in % 16) / 4), b = int(in % 4);
  int64_t nb = tile / KB, kb = tile % KB;
  int64_t prow = nb * 16 + L / 4 + 8 * (r & 1);
  int64_t k = kb * 64 + 8 * (L % 4) + 32 * (r >> 1) + 2 * b;
  *row = logical_row(prow, map, half);
  *byte = k / 2;
}

MG_HD void w4a4_scale_src(int64_t dst, int64_t K, int map, int64_t half, int64_t* row, int64_t* byte) {
  int64_t tile = dst / 64, in = dst % 64, KB = K / 64;
  int64_t nb = tile / KB, kb = tile % KB;
  *row = logical_row(nb * 16 + in / 4, map, half);
  *byte = kb * 4 + in % 4;
}

// the A-scale row a lane supplies (SFALayout: lane bit 0 picks the row half, lane / 4 the row)
MG_HD int sfa_row(int lane) { return (lane >> 2) + 8 * (lane & 1); }

// B fragment (activation codes [T, K/2] row-major, token n = 8 j + g): byte offsets of b0 / b1 for k-step s
MG_HD int64_t w4a4_b_off(int64_t n, int64_t K, int64_t s, int t, int reg) {
  return n * (K / 2) + s * 32 + 4 * t + 16 * reg;
}

// ------------------------------------------------------------------------------------------ W4A16 tile order (#2, #7)
// mma.m16n8k16 bf16 with a k permutation inside each 64-k chunk (A and B agree, so the dot is unchanged): MMA step s
// (0..3), lane t's MMA-k {2t, 2t+1, 2t+8, 2t+9} = real k 16 t + 4 s + {0, 1, 2, 3}. So lane L (g, t) needs real k
// 16 t .. 16 t + 15 (one scale block) of rows g and g + 8: 16 code bytes, bytes 0..7 row g, 8..15 row g + 8.
// Scales: per (16 rows x 256 k) unit 256 B, lane L's 8 bytes at 8 L: byte 2 c + h = scale of row g + 8 h, block
// 4 c + t of the unit (chunk c).
MG_HD void w4a16_code_src(int64_t dst, int64_t K, int64_t* row, int64_t* byte) {
  int64_t tile = dst / 512, in = dst % 512, KB = K / 64;
  int L = int(in / 16), i = int(in % 16);
  int64_t nb = tile / KB, kb = tile % KB;
  *row = nb * 16 + L / 4 + 8 * (i / 8);
  *byte = (kb * 64 + 16 * (L % 4)) / 2 + (i % 8);
}

MG_HD void w4a16_scale_src(int64_t dst, int64_t K, int64_t* row, int64_t* byte) {
  int64_t unit = dst / 256, in = dst % 256, KQ = K / 256;
  int L = int(in / 8), c = int((in % 8) / 2), h = int(in % 2);
  int64_t nb = unit / KQ, kq = unit % KQ;
  *row = nb * 16 + L / 4 + 8 * h;
  *byte = kq * 16 + 4 * c + L % 4;
}

// real k (within the 64-chunk) of A/B element (MMA step s, lane t, half q: 0 -> MMA-k 2t.., 1 -> 2t + 8..; e: 0/1)
MG_HD int w4a16_real_k(int s, int t, int q, int e) { return 16 * t + 4 * s + 2 * q + e; }

// --------------------------------------------------------------------------------------------- KV addressing (#3 #12)
MG_HD int64_t page_slot(const int32_t* tbl, int64_t pos) { return int64_t(tbl[pos / PAGE]) * PAGE + pos % PAGE; }
MG_HD int64_t ring_slot(int64_t pos, int64_t R) { return pos % R; }
MG_HD int64_t split_of(int64_t kpos) { return kpos / SPLIT; }
MG_HD int64_t group_of(int64_t kpos, int G) { return kpos / (int64_t(SPLIT) * G); }
// first key a decode / prefill row group needs: global 0, sliding first_pos - (W - 1)
MG_HD int64_t first_key(int64_t first_pos, int window) {
  return window > 0 ? (first_pos - (window - 1) > 0 ? first_pos - (window - 1) : 0) : 0;
}
MG_HD bool visible(int64_t qpos, int64_t kpos, int window) {
  return kpos <= qpos && (window <= 0 || qpos - kpos < window);
}

// attention warp row r (0..15) -> token offset / head-in-group: GQA rows are 16 / hpg tokens x hpg heads (hpg 16
// target, 4 drafter); hpg = 1 means 16 tokens of one head (ViT)
MG_HD int attn_row_tok(int r, int hpg) { return hpg == 1 ? r : r / hpg; }
MG_HD int attn_row_head(int r, int hpg, int kvh) { return hpg == 1 ? kvh : kvh * hpg + r % hpg; }

// -------------------------------------------------------------------------------------------------- #9 noise hash
MG_HD uint32_t fmix32(uint32_t h) {
  h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; return h ^ (h >> 16);
}
MG_HD uint32_t gumbel_key(uint64_t seed, uint64_t step) {
  return fmix32(uint32_t(step) * 0x9E3779B1u + fmix32(uint32_t(seed)));
}
// u in (0, 1): (float(h >> 9) + 0.5) * 2^-23, exact in fp32
MG_HD float gumbel_u(uint32_t key, uint32_t v) {
  uint32_t h = fmix32(v * 0x85EBCA77u + key);
  return (float(h >> 9) + 0.5f) * 1.1920928955078125e-07f;
}

// ------------------------------------------------------------------------------ conversions (host + device)
// prmt (byte permute, default mode): byte k of the result = byte (s >> 4k) & 7 of {b, a} (a = bytes 0..3)
MG_HD uint32_t byte_perm(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__CUDA_ARCH__)
  return __byte_perm(a, b, s);
#else
  uint64_t v = (uint64_t(b) << 32) | a;
  uint32_t r = 0;
  for (int k = 0; k < 4; ++k) r |= uint32_t((v >> (8 * ((s >> (4 * k)) & 7))) & 255) << (8 * k);
  return r;
#endif
}

// 8 e2m1 codes (u32, element i in nibble i) -> 4 bf16x2 (exact), via two byte-permute lookups per 4 codes.
// bf16 of the magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}: low bytes 00 00 80 c0 00 40 80 c0, high 00 3f 3f 3f 40 40 40 40.
MG_HD void e2m1x8_to_bf16x8(uint32_t w, uint32_t out[4]) {
  constexpr uint32_t LO0 = 0xC0800000u, LO1 = 0xC0804000u, HI0 = 0x3F3F3F00u, HI1 = 0x40404040u;
  uint32_t s0 = w & 0x7777u, s1 = (w >> 16) & 0x7777u;
  uint32_t l0 = byte_perm(LO0, LO1, s0), h0 = byte_perm(HI0, HI1, s0);
  uint32_t l1 = byte_perm(LO0, LO1, s1), h1 = byte_perm(HI0, HI1, s1);
  // sign of element 2p -> bit 15, of 2p + 1 -> bit 31
  uint32_t sg = w & 0x88888888u;
  out[0] = byte_perm(l0, h0, 0x5140) | ((sg << 12) & 0x8000u) | ((sg << 24) & 0x80000000u);
  out[1] = byte_perm(l0, h0, 0x7362) | ((sg << 4) & 0x8000u) | ((sg << 16) & 0x80000000u);
  out[2] = byte_perm(l1, h1, 0x5140) | ((sg >> 4) & 0x8000u) | ((sg << 8) & 0x80000000u);
  out[3] = byte_perm(l1, h1, 0x7362) | ((sg >> 12) & 0x8000u) | (sg & 0x80000000u);
}

// sin / cos of an fp32 angle for RoPE (kref.rope_tables: angles up to ~1e6 rad). CUDA's cosf / sinf keep a
// Payne-Hanek slow path in local memory, which the build gate forbids, so: fdlibm-style reduction by pi/2 in double
// (33-bit pi/2 head, exact k * head for k < 2^20) and fdlibm's double kernels on [-pi/4, pi/4], rounded once to
// fp32: within 1 ulp of torch like cosf / sinf (the contract's tolerance), usually correctly rounded.
// The pi/2 split and the polynomial coefficients are fdlibm's (e_rem_pio2.c, k_sin.c, k_cos.c):
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at SunSoft, a Sun Microsystems,
//   Inc. business. Permission to use, copy, modify, and distribute this software is freely granted, provided that
//   this notice is preserved.
MG_HD void sincos_rope(float a, float* s, float* c) {
  const double x = a;
  const double k = ::rint(x * 6.36619772367581382433e-01);
  double r = ::fma(-k, 1.57079632673412561417e+00, x);
  r = ::fma(-k, 6.07710050650619224932e-11, r);
  const double z = r * r;
  const double sp = r + r * z * (-1.66666666666666324348e-01 + z * (8.33333333332248946124e-03 +
                    z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 +
                    z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
  const double cp = 1.0 - 0.5 * z + z * z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 +
                    z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 +
                    z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
  const int n = int(int64_t(k) & 3);
  const double sv = n == 0 ? sp : n == 1 ? cp : n == 2 ? -sp : -cp;
  const double cv = n == 0 ? cp : n == 1 ? -sp : n == 2 ? -cp : sp;
  *s = static_cast<float>(sv);
  *c = static_cast<float>(cv);
}

// --------------------------------------------------------------------------- software rounding (CPU reference only)
// e2m1 code of q (kref.e2m1_codes): RTNE on the magnitude grid, saturating, sign bit from the value
inline uint8_t e2m1_code_sw(float q) {
  float a = std::fabs(q);
  uint8_t i = 0;
  if (a > 0.25f) i = 1;
  if (a >= 0.75f) i = 2;
  if (a > 1.25f) i = 3;
  if (a >= 1.75f) i = 4;
  if (a > 2.5f) i = 5;
  if (a >= 3.5f) i = 6;
  if (a > 5.0f) i = 7;
  return uint8_t(i | (std::signbit(q) ? 8 : 0));
}

inline float e2m1_value(uint8_t c) {
  static const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (c & 8) ? -v[c & 7] : v[c & 7];
}

// fp32 x >= 0 (finite) -> e4m3fn byte, RTNE, saturating at 448 (kref.e4m3)
inline uint8_t e4m3_sw(float x) {
  if (!(x > 0.f)) return 0;
  if (x >= 448.f) return 0x7E;
  int e;
  (void)std::frexp(x, &e);             // x = m 2^e, m in [0.5, 1)
  int E = e - 1;                        // x = (2m) 2^E
  if (E < -6) E = -6;                   // subnormal: fixed exponent -6, 3 fraction bits of 2^-6
  float q = std::ldexp(x, 3 - E);       // units of 2^(E-3)
  float r = std::nearbyint(q);          // RTNE (default rounding mode)
  int ri = int(r);
  if (ri >= 16) { E += 1; ri >>= 1; }   // carried into the next binade (16 -> 8 exactly)
  if (E > 8 || (E == 8 && ri > 14)) return 0x7E;
  if (ri < 8) return uint8_t(ri);       // subnormal (E == -6)
  return uint8_t(((E + 7) << 3) | (ri - 8));
}

inline float e4m3_value(uint8_t b) {
  int e = (b >> 3) & 15, m = b & 7;
  float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), e - 10);
  return (b & 0x80) ? -v : v;
}

// kref.nvfp4_quant of one 16-block (x, gs) -> codes[16], scale byte
inline uint8_t nvfp4_block_sw(const float* x, float gs, uint8_t* codes) {
  float amax = 0.f;
  for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(x[i]));
  volatile float d = amax / 6.0f;       // volatile: keep the two roundings separate on the host as well
  volatile float sv = d * gs;
  uint8_t sc = e4m3_sw(sv);
  float s = e4m3_value(sc);
  for (int i = 0; i < 16; ++i) {
    float q = 0.f;
    if (s > 0.f) { volatile float xg = x[i] * gs; q = xg / s; }
    codes[i] = e2m1_code_sw(q);
  }
  return sc;
}

}  // namespace mg
