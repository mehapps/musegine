// CPU tests of csrc/index.h (ARCHITECTURE §10.4): tile orders checked by emulating the mma.sync fragment semantics
// (CUTLASS SM120_16x8x64_TN_VS / SM80 m16n8k16 layouts) on repacked weights, the e2m1 -> bf16 lookup, page / ring
// / split math, and the host rounding / hash / sincos functions against kref (driven by tests/test_phase2_build.py).
//   host_test selftest                         -> prints "ok" or the first mismatch, exit 1
//   host_test quant in.f32 gs codes.u8 scales.u8   (kref.nvfp4_quant, per 16-block; codes unpacked one per byte)
//   host_test gumbel seed step V out.f32
//   host_test sincos in.f32 out.f32            (sin, cos interleaved)
//   host_test repack kind K map half row_bytes in.u8 out.u8   (the repack kernel's gather on the host)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "index.h"

using namespace mg;

static int fails = 0;
#define CHECK(c, ...)                         \
  do {                                        \
    if (!(c)) {                               \
      if (fails++ < 10) {                     \
        std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__);             \
        std::printf("\n");                    \
      }                                       \
    }                                         \
  } while (0)

static std::mt19937 rng(1234);
static uint8_t rnd8() { return uint8_t(rng() & 255); }
static uint8_t rnd_scale() { return uint8_t(rng() % 0x7E); }  // e4m3 0 .. 448 (no NaN)

static double nib(const std::vector<uint8_t>& codes, int64_t row_bytes, int64_t row, int64_t k) {
  uint8_t b = codes[row * row_bytes + k / 2];
  return e2m1_value(uint8_t((b >> (4 * (k & 1))) & 15));
}

static uint32_t u32_at(const std::vector<uint8_t>& v, int64_t off) {
  uint32_t r;
  std::memcpy(&r, v.data() + off, 4);
  return r;
}

// ---------------------------------------------------------------------------------------------- W4A4 fragments
static void test_w4a4(int map) {
  const int N = 64, K = 192, T = 8, KB = K / 64;
  const int64_t half = N / 2;
  std::vector<uint8_t> w(N * K / 2), ws(N * K / 16), a(T * K / 2), as(T * K / 16);
  for (auto& x : w) x = rnd8();
  for (auto& x : ws) x = rnd_scale();
  for (auto& x : a) x = rnd8();
  for (auto& x : as) x = rnd_scale();
  std::vector<uint8_t> wp(w.size()), sp(ws.size());
  for (int64_t i = 0; i < int64_t(wp.size()); ++i) {
    int64_t row, byte;
    w4a4_code_src(i, K, map, half, &row, &byte);
    wp[i] = w[row * (K / 2) + byte];
  }
  for (int64_t i = 0; i < int64_t(sp.size()); ++i) {
    int64_t row, byte;
    w4a4_scale_src(i, K, map, half, &row, &byte);
    sp[i] = ws[row * (K / 16) + byte];
  }
  for (int nb = 0; nb < N / 16; ++nb) {
    double D[16][8] = {};
    for (int kb = 0; kb < KB; ++kb) {
      const int64_t tile = int64_t(nb) * KB + kb;
      // what each lane holds (as the kernel loads it)
      uint32_t areg[32][4], sfa[32], breg[32][2], sfb[32];
      for (int L = 0; L < 32; ++L) {
        for (int r = 0; r < 4; ++r) areg[L][r] = u32_at(wp, tile * 512 + L * 16 + r * 4);
        sfa[L] = u32_at(sp, tile * 64 + sfa_row(L) * 4);
        const int n = L / 4, t = L % 4;
        for (int r = 0; r < 2; ++r) breg[L][r] = u32_at(a, w4a4_b_off(n, K, kb, t, r));
        sfb[L] = u32_at(as, int64_t(n) * (K / 16) + kb * 4);
      }
      // the MMA's view (CUTLASS layouts): A(m, k) lane (k / 8) % 4 + 4 (m % 8), reg m / 8 + 2 (k / 32), nibble k % 8
      for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 8; ++n)
          for (int k = 0; k < 64; ++k) {
            int La = (k / 8) % 4 + 4 * (m % 8), ra = m / 8 + 2 * (k / 32);
            double av = e2m1_value(uint8_t((areg[La][ra] >> (4 * (k % 8))) & 15));
            int Ls = (m / 8) + 4 * (m % 8);  // SFA: lane bit 0 = row half, lane / 4 = row % 8
            double sa = e4m3_value(uint8_t(sfa[Ls] >> (8 * (k / 16))));
            int Lb = (k / 8) % 4 + 4 * n, rb = k / 32;
            double bv = e2m1_value(uint8_t((breg[Lb][rb] >> (4 * (k % 8))) & 15));
            double sb = e4m3_value(uint8_t(sfb[4 * n] >> (8 * (k / 16))));
            D[m][n] += av * sa * bv * sb;
          }
    }
    for (int m = 0; m < 16; ++m) {
      int64_t row = logical_row(int64_t(nb) * 16 + m, map, half);
      for (int n = 0; n < 8; ++n) {
        double ref = 0;
        for (int k = 0; k < K; ++k)
          ref += nib(w, K / 2, row, k) * e4m3_value(ws[row * (K / 16) + k / 16]) * nib(a, K / 2, n, k) *
                 e4m3_value(as[n * (K / 16) + k / 16]);
        CHECK(ref == D[m][n], "w4a4 map %d tile %d row %d tok %d: %g vs %g", map, nb, m, n, D[m][n], ref);
      }
    }
  }
}

// --------------------------------------------------------------------------------------------- W4A16 fragments
static double bf16_bits(uint32_t h) {
  uint32_t b = (h & 0xFFFF) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

static void test_w4a16() {
  const int N = 32, K = 512, T = 8, KB = K / 64;
  std::vector<uint8_t> w(N * K / 2), ws(N * K / 16);
  std::vector<uint16_t> x(T * K);
  for (auto& v : w) v = rnd8();
  for (auto& v : ws) v = rnd_scale();
  for (auto& v : x) v = uint16_t((rng() & 0x7FFF) % 0x4400 + 0x3000) | uint16_t((rng() & 1) << 15);  // modest bf16s
  std::vector<uint8_t> wp(w.size()), sp(ws.size());
  for (int64_t i = 0; i < int64_t(wp.size()); ++i) {
    int64_t row, byte;
    w4a16_code_src(i, K, &row, &byte);
    wp[i] = w[row * (K / 2) + byte];
  }
  for (int64_t i = 0; i < int64_t(sp.size()); ++i) {
    int64_t row, byte;
    w4a16_scale_src(i, K, &row, &byte);
    sp[i] = ws[row * (K / 16) + byte];
  }
  for (int nb = 0; nb < N / 16; ++nb) {
    double D[16][8] = {};
    for (int kb = 0; kb < KB; ++kb) {
      const int64_t tile = int64_t(nb) * KB + kb;
      double A[4][32][4][2], B[4][32][2][2];  // [step][lane][reg][elem]
      for (int L = 0; L < 32; ++L) {
        const int g = L / 4, t = L % 4;
        uint32_t c[4];
        for (int r = 0; r < 4; ++r) c[r] = u32_at(wp, tile * 512 + L * 16 + r * 4);
        int64_t so = (int64_t(nb) * (K / 256) + kb / 4) * 256 + L * 8 + 2 * (kb % 4);
        double sg = e4m3_value(sp[so]), sh = e4m3_value(sp[so + 1]);
        uint32_t ag[8], ah[8];
        e2m1x8_to_bf16x8(c[0], ag);
        e2m1x8_to_bf16x8(c[1], ag + 4);
        e2m1x8_to_bf16x8(c[2], ah);
        e2m1x8_to_bf16x8(c[3], ah + 4);
        for (int s = 0; s < 4; ++s) {
          uint32_t regs[4] = {ag[2 * s], ah[2 * s], ag[2 * s + 1], ah[2 * s + 1]};  // a0..a3 as the kernel passes them
          double sc[4] = {sg, sh, sg, sh};
          for (int r = 0; r < 4; ++r)
            for (int e = 0; e < 2; ++e) A[s][L][r][e] = bf16_bits(regs[r] >> (16 * e)) * sc[r];
          const uint16_t* xr = x.data() + int64_t(g) * K + kb * 64 + 16 * t;  // the lane's 32 bytes
          for (int r = 0; r < 2; ++r)
            for (int e = 0; e < 2; ++e) B[s][L][r][e] = bf16_bits(xr[4 * s + 2 * r + e]);
        }
      }
      // m16n8k16 semantics: A(g, 2t + e) = a0, A(g + 8, ..) = a1, A(g, 2t + 8 + e) = a2, A(g + 8, ..) = a3;
      // B(2t + e, g) = b0, B(2t + 8 + e, g) = b1
      for (int s = 0; s < 4; ++s)
        for (int m = 0; m < 16; ++m)
          for (int n = 0; n < 8; ++n)
            for (int kk = 0; kk < 16; ++kk) {
              int t = (kk % 8) / 2, e = kk % 2, hi = kk / 8;
              double av = A[s][4 * (m % 8) + t][(m / 8) + 2 * hi][e];
              double bv = B[s][4 * n + t][hi][e];
              D[m][n] += av * bv;
            }
    }
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        int64_t row = int64_t(nb) * 16 + m;
        double ref = 0;
        for (int k = 0; k < K; ++k)
          ref += nib(w, K / 2, row, k) * e4m3_value(ws[row * (K / 16) + k / 16]) * bf16_bits(x[int64_t(n) * K + k]);
        CHECK(std::fabs(ref - D[m][n]) <= 1e-9 * (1 + std::fabs(ref)), "w4a16 row %d tok %d: %.17g vs %.17g",
              int(row), n, D[m][n], ref);
      }
  }
  // the permutation covers each real k of a 64-chunk exactly once
  int seen[64] = {};
  for (int s = 0; s < 4; ++s)
    for (int t = 0; t < 4; ++t)
      for (int q = 0; q < 2; ++q)
        for (int e = 0; e < 2; ++e) seen[w4a16_real_k(s, t, q, e)]++;
  for (int k = 0; k < 64; ++k) CHECK(seen[k] == 1, "w4a16_real_k covers %d %d times", k, seen[k]);
}

static void test_lut() {
  for (int it = 0; it < 200000; ++it) {
    uint32_t w = uint32_t(rng());
    uint32_t o[4];
    e2m1x8_to_bf16x8(w, o);
    for (int i = 0; i < 8; ++i) {
      double v = bf16_bits(o[i / 2] >> (16 * (i % 2)));
      uint8_t c = uint8_t((w >> (4 * i)) & 15);
      double ref = e2m1_value(c);
      uint32_t bits = (o[i / 2] >> (16 * (i % 2))) & 0xFFFF;
      CHECK(v == ref && ((bits >> 15) == uint32_t(c >> 3)), "lut word %08x elem %d: %g vs %g", w, i, v, ref);
    }
  }
}

// ------------------------------------------------------------------------- fp8 prefill attention fragments
// e4m3 byte of a small integer-or-half value (exact in e4m3; products and sums stay exact in double)
static uint8_t e4m3_signed(double x) { return uint8_t(e4m3_sw(float(std::fabs(x))) | (x < 0 ? 0x80 : 0)); }

// emulated ldmatrix.x4 b16 (rows of matrix m from lanes 8m..8m+7): lane L, reg m = word L % 4 of row L / 4
// (non-trans), or b16 elements (row 2 (L % 4), col L / 4) low and (row 2 (L % 4) + 1, col L / 4) high (trans)
static void ldmatrix_emu(const uint8_t* smem, const int* row_off, bool trans, uint32_t out[32][4]) {
  for (int L = 0; L < 32; ++L)
    for (int m = 0; m < 4; ++m) {
      if (!trans) {
        std::memcpy(&out[L][m], smem + row_off[8 * m + L / 4] + 4 * (L % 4), 4);
      } else {
        uint16_t lo, hi;
        std::memcpy(&lo, smem + row_off[8 * m + 2 * (L % 4)] + 2 * (L / 4), 2);
        std::memcpy(&hi, smem + row_off[8 * m + 2 * (L % 4) + 1] + 2 * (L / 4), 2);
        out[L][m] = uint32_t(lo) | (uint32_t(hi) << 16);
      }
    }
}

// emulated mma.m16n8k32 e4m3 (index.h layouts): D[16][8] += A B
static void mma_f8_emu(const uint32_t a[32][4], const uint32_t b[32][2], double d[16][8]) {
  double A[16][32], B[32][8];
  for (int L = 0; L < 32; ++L) {
    const int g = L / 4, t = L % 4;
    for (int r = 0; r < 4; ++r)
      for (int j = 0; j < 4; ++j) A[g + 8 * (r & 1)][4 * t + j + 16 * (r >> 1)] = e4m3_value(uint8_t(a[L][r] >> (8 * j)));
    for (int r = 0; r < 2; ++r)
      for (int j = 0; j < 4; ++j) B[4 * t + j + 16 * r][g] = e4m3_value(uint8_t(b[L][r] >> (8 * j)));
  }
  for (int i = 0; i < 16; ++i)
    for (int n = 0; n < 8; ++n)
      for (int k = 0; k < 32; ++k) d[i][n] += A[i][k] * B[k][n];
}

// decode attn r14: coop3's register-built QK^T B fragments (raw K in c3k_chunk order, byte_perm with c3k_sel, the
// e2m1 pair of byte r, times scale kk) == the r6 body's (bf16 tile, non-trans ldmatrix_x4 at its row addresses), per
// warp / lane / k-step; and every LDS.128 of 8 keys hits 8 distinct 16 B bank groups. -0 codes keep their sign bit.
static uint32_t bf16_of(double v) {  // (exact values only)
  float f = float(v);
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b >> 16;
}
static void test_c3k() {
  uint8_t code[64][64], sc[64][8], raw[64 * 64];
  static uint8_t tile[64 * 256];
  for (int k = 0; k < 64; ++k) {
    for (int j = 0; j < 64; ++j) code[k][j] = rnd8();
    for (int j = 0; j < 8; ++j) sc[k][j] = rnd_scale();
    for (int ch = 0; ch < 4; ++ch) std::memcpy(raw + k * 64 + 16 * c3k_chunk(k, ch), &code[k][16 * ch], 16);
    for (int d = 0; d < 128; ++d) {
      const uint8_t c = uint8_t((code[k][d / 2] >> (4 * (d & 1))) & 15);
      uint32_t b = bf16_of(e2m1_value(c) * e4m3_value(sc[k][d / 16]));
      if (c >> 3) b |= 0x8000u;  // (bf16 multiply of -0 by a positive scale)
      tile[k * 256 + 2 * d] = uint8_t(b), tile[k * 256 + 2 * d + 1] = uint8_t(b >> 8);
    }
  }
  for (int w = 0; w < 4; ++w)
    for (int kk = 0; kk < 8; ++kk) {
      int off[32];
      for (int m = 0; m < 4; ++m)
        for (int r = 0; r < 8; ++r) off[8 * m + r] = (16 * w + (m >> 1) * 8 + r) * 256 + 16 * (2 * kk + (m & 1));
      uint32_t ref[32][4];
      ldmatrix_emu(tile, off, false, ref);
      for (int L = 0; L < 32; ++L) {
        const int g = L >> 2, t = L & 3;
        for (int n = 0; n < 2; ++n) {
          const int key = 16 * w + 8 * n + g;
          const int base = key * 64 + 16 * c3k_chunk(key, kk / 2) + 4 * ((2 * kk) % 4);
          uint32_t w2[2];
          std::memcpy(w2, raw + base, 8);
          const uint32_t pr = byte_perm(w2[0], w2[1], c3k_sel(t));
          for (int r = 0; r < 2; ++r) {
            uint32_t e[4];
            e2m1x8_to_bf16x8((pr >> (8 * r)) & 255u, e);
            uint32_t got = 0;
            for (int h = 0; h < 2; ++h) {
              const uint32_t eb = (e[0] >> (16 * h)) & 0xFFFFu;
              uint32_t b = bf16_of(bf16_bits(eb) * e4m3_value(sc[key][kk]));
              if (eb >> 15) b |= 0x8000u;
              got |= b << (16 * h);
            }
            CHECK(got == ref[L][2 * n + r], "c3k w %d kk %d lane %d n %d r %d: %08x vs %08x", w, kk, L, n, r, got,
                  ref[L][2 * n + r]);
          }
        }
      }
    }
  for (int k0 = 0; k0 < 64; k0 += 8)
    for (int c = 0; c < 4; ++c) {
      int seen = 0;
      for (int g = 0; g < 8; ++g) seen |= 1 << (((k0 + g) * 64 + 16 * c3k_chunk(k0 + g, c)) / 16 % 8);
      CHECK(seen == 255, "c3k bank groups keys %d.. chunk %d: %02x", k0, c, seen);
    }
}

// the attn_prefill8 kernel's fragment flow on one 64-key sub-chunk: S = Q K^T (Q regs, swz8 K, non-trans ldmatrix)
// and O = P V (P bytes packed from the S accumulator layout, swz8 V, trans ldmatrix + f8_vfrag, f8_o_col) == direct
static void test_f8_attn() {
  const int D = 128, KC = 64;
  static const double vals[] = {0, .5, 1, 1.5, 2, 3, -1, -2, 4, -0.5, 6, -3};
  auto rv = [] { return vals[rng() % 12]; };
  double Q[16][D], K[KC][D], P[16][KC], V[KC][D];
  for (auto& r : Q) for (auto& x : r) x = rv();
  for (auto& r : K) for (auto& x : r) x = rv();
  for (auto& r : P) for (auto& x : r) x = std::fabs(rv());
  for (auto& r : V) for (auto& x : r) x = rv();
  std::vector<uint8_t> sk(KC * 128), sv(KC * 128);
  for (int key = 0; key < KC; ++key)
    for (int d = 0; d < D; ++d) {
      sk[swz8(key, d / 16) + d % 16] = e4m3_signed(K[key][d]);
      sv[swz8(key, d / 16) + d % 16] = e4m3_signed(V[key][d]);
    }
  // ---- S = Q K^T
  double S[16][KC] = {};
  for (int np = 0; np < 4; ++np)
    for (int kk = 0; kk < 4; ++kk) {
      int off[32];
      for (int L = 0; L < 32; ++L) off[L] = swz8(f8_k_key(np, L), f8_k_chunk(kk, L)) - 0;
      // ldmatrix row addresses: matrix m's row i comes from lane 8m + i
      uint32_t r[32][4];
      ldmatrix_emu(sk.data(), off, false, r);
      uint32_t a[32][4], b0[32][2], b1[32][2];
      for (int L = 0; L < 32; ++L) {
        const int g = L / 4, t = L % 4;
        for (int q = 0; q < 4; ++q) {
          uint32_t w = 0;
          for (int j = 0; j < 4; ++j)
            w |= uint32_t(e4m3_signed(Q[g + 8 * (q & 1)][32 * kk + 16 * (q >> 1) + 4 * t + j])) << (8 * j);
          a[L][q] = w;
        }
        b0[L][0] = r[L][0]; b0[L][1] = r[L][1];
        b1[L][0] = r[L][2]; b1[L][1] = r[L][3];
      }
      double d0[16][8] = {}, d1[16][8] = {};
      mma_f8_emu(a, b0, d0);
      mma_f8_emu(a, b1, d1);
      for (int i = 0; i < 16; ++i)
        for (int n = 0; n < 8; ++n) {
          S[i][16 * np + n] += d0[i][n];
          S[i][16 * np + 8 + n] += d1[i][n];
        }
    }
  for (int i = 0; i < 16; ++i)
    for (int key = 0; key < KC; ++key) {
      double want = 0;
      for (int d = 0; d < D; ++d) want += Q[i][d] * K[key][d];
      CHECK(S[i][key] == want, "f8 QK^T row %d key %d: %g vs %g", i, key, S[i][key], want);
    }
  // ---- O = P V: lane (g, t) holds P at the C layout (nt, i): row g + 8 (i >> 1), key 8 nt + 2t + (i & 1)
  double O[16][D] = {};
  for (int kk2 = 0; kk2 < 2; ++kk2) {
    uint32_t a[32][4] = {};
    for (int L = 0; L < 32; ++L) {
      const int g = L / 4, t = L % 4;
      for (int nt = 4 * kk2; nt < 4 * kk2 + 4; ++nt) {  // the kernel's packing: pa8[nt >> 2][(nt & 2) + h] << 16 (nt & 1)
        for (int h = 0; h < 2; ++h) {
          uint32_t pr = uint32_t(e4m3_signed(P[g + 8 * h][8 * nt + 2 * t])) |
                        uint32_t(e4m3_signed(P[g + 8 * h][8 * nt + 2 * t + 1])) << 8;
          a[L][(nt & 2) + h] |= pr << (16 * (nt & 1));
        }
      }
      for (int r = 0; r < 4; ++r)  // the packing above is f8_pv_key's permutation
        for (int j = 0; j < 4; ++j)
          CHECK(e4m3_value(uint8_t(a[L][r] >> (8 * j))) == P[g + 8 * (r & 1)][32 * kk2 + f8_pv_key(r, t, j)],
                "f8 P pack lane %d r %d j %d", L, r, j);
    }
    for (int c = 0; c < D / 16; ++c) {
      int off[32];
      for (int L = 0; L < 32; ++L) off[L] = swz8(f8_v_key(kk2, L), c);
      uint32_t r[32][4];
      ldmatrix_emu(sv.data(), off, true, r);
      uint32_t be[32][2], bo[32][2];
      for (int L = 0; L < 32; ++L) {
        f8_vfrag(r[L][0], r[L][1], be[L][0], bo[L][0]);
        f8_vfrag(r[L][2], r[L][3], be[L][1], bo[L][1]);
      }
      double de[16][8] = {}, dd[16][8] = {};
      mma_f8_emu(a, be, de);
      mma_f8_emu(a, bo, dd);
      // accumulator element (row, n) of n-tile nd = 2c + odd is lane (row % 8, n / 2)'s o[nd][2 (row / 8) + n % 2]
      for (int i = 0; i < 16; ++i)
        for (int n = 0; n < 8; ++n) {
          O[i][f8_o_col(2 * c, n / 2, n % 2)] += de[i][n];
          O[i][f8_o_col(2 * c + 1, n / 2, n % 2)] += dd[i][n];
        }
    }
  }
  for (int i = 0; i < 16; ++i)
    for (int d = 0; d < D; ++d) {
      double want = 0;
      for (int key = 0; key < KC; ++key) want += P[i][key] * V[key][d];
      CHECK(O[i][d] == want, "f8 P V row %d d %d: %g vs %g", i, d, O[i][d], want);
    }
  int seen[16] = {};
  for (int nd = 0; nd < 2; ++nd)
    for (int t = 0; t < 4; ++t)
      for (int e = 0; e < 2; ++e) seen[f8_o_col(nd, t, e)]++;
  for (int d = 0; d < 16; ++d) CHECK(seen[d] == 1, "f8_o_col covers %d %d times", d, seen[d]);
}

// cold prefill r8: V transposed (f8_vt_off, written by kv8_fill_kernel VT) read by non-trans ldmatrix at f8_vt_row
// gives, for every k-step, 16-d chunk and lane, exactly the B registers of ldmatrix.trans at f8_v_key + f8_vfrag on
// the swz8 rows (so pv8t's MMAs see pv8's operands: same bits); f8_vt_off is a bijection onto the 8 KB sub-chunk;
// each 8-lane phase of the ldmatrix hits 8 distinct 16-byte bank groups.
static void test_f8_vt() {
  std::vector<uint8_t> sv(64 * 128), vt(64 * 128, 0);
  std::vector<int> hit(64 * 128, 0);
  for (int key = 0; key < 64; ++key)
    for (int d = 0; d < 128; ++d) {
      const uint8_t b = rnd8();
      sv[swz8(key, d / 16) + d % 16] = b;
      const int o = f8_vt_off(key, d);
      CHECK(o >= 0 && o < 64 * 128, "f8_vt_off range %d %d", key, d);
      if (o >= 0 && o < 64 * 128) vt[o] = b, hit[o]++;
    }
  for (int o = 0; o < 64 * 128; ++o) CHECK(hit[o] == 1, "f8_vt_off byte %d written %d times", o, hit[o]);
  for (int kk2 = 0; kk2 < 2; ++kk2)
    for (int c = 0; c < 8; ++c) {
      int off[32], offt[32];
      for (int L = 0; L < 32; ++L) off[L] = swz8(f8_v_key(kk2, L), c), offt[L] = f8_vt_row(kk2, c, L);
      uint32_t r[32][4], rt[32][4];
      ldmatrix_emu(sv.data(), off, true, r);
      ldmatrix_emu(vt.data(), offt, false, rt);
      for (int L = 0; L < 32; ++L) {
        uint32_t e0, o0, e1, o1;
        f8_vfrag(r[L][0], r[L][1], e0, o0);
        f8_vfrag(r[L][2], r[L][3], e1, o1);
        CHECK(rt[L][0] == e0 && rt[L][1] == e1 && rt[L][2] == o0 && rt[L][3] == o1, "f8 vt frag kk2 %d c %d lane %d",
              kk2, c, L);
      }
      for (int m = 0; m < 4; ++m) {
        int seen[8] = {};
        for (int i = 0; i < 8; ++i) {
          CHECK(offt[8 * m + i] % 16 == 0, "f8_vt_row alignment");
          seen[(offt[8 * m + i] / 16) % 8]++;
        }
        for (int g = 0; g < 8; ++g) CHECK(seen[g] == 1, "f8_vt_row bank group %d kk2 %d c %d m %d", g, kk2, c, m);
      }
    }
}

static void test_slots() {
  int32_t tbl[4] = {7, 2, 9, 0};
  CHECK(page_slot(tbl, 0) == 7 * 256, "page_slot 0");
  CHECK(page_slot(tbl, 300) == 2 * 256 + 44, "page_slot 300");
  CHECK(page_slot(tbl, 1023) == 255, "page_slot 1023");
  CHECK(ring_slot(2112 + 5, 2112) == 5, "ring_slot");
  // decode attn r7: kv_row is a bijection slot x layer -> row in both layouts; layer-major keeps a layer's page
  // contiguous (rows of consecutive slots of one page and layer are consecutive)
  for (int lm = 0; lm < 2; ++lm) {
    std::vector<int> seen(4 * 256 * 13, 0);
    for (int64_t sl = 0; sl < 4 * 256; ++sl)
      for (int gl = 0; gl < 13; ++gl) seen[size_t(kv_row(sl, 13, gl, lm))]++;
    for (int v : seen) CHECK(v == 1, "kv_row lm %d not a bijection", lm);
  }
  CHECK(kv_row(3 * 256 + 17, 13, 5, 1) == (3 * 13 + 5) * 256 + 17 && kv_row(700, 13, 5, 0) == 700 * 13 + 5 &&
            kv_row(256 + 18, 13, 5, 1) == kv_row(256 + 17, 13, 5, 1) + 1, "kv_row");
  CHECK(split_of(511) == 0 && split_of(512) == 1, "split_of");
  CHECK(group_of(4095, G_GLOBAL) == 0 && group_of(4096, G_GLOBAL) == 1, "group_of");
  CHECK(first_key(5000, 2048) == 2953 && first_key(100, 2048) == 0 && first_key(5000, 0) == 0, "first_key");
  CHECK(visible(5000, 2953, 2048) && !visible(5000, 2952, 2048) && !visible(5000, 5001, 0), "visible");
  CHECK(tree_key(99, 102, 0b1011u) == 99 && tree_key(100, 102, 0b1011u) == 100 && tree_key(101, 102, 0b1011u) == 101 &&
            tree_key(102, 102, 0b1011u) == 103 && tree_key(7, 9, 0u) == 7 && tree_key(5, 7, 0b111u) == 5 &&
            tree_key(7, 7, 0b111u) == 7 && tree_key(1, 1, (1u << 31) | 1u) == 31,
        "tree_key");
  // spec r8: 64-row trees (bits past 31; a path straddling the two words)
  CHECK(tree_key(1, 1, (1ull << 63) | 1ull) == 63 && tree_key(10, 12, 1ull | (1ull << 5) | (1ull << 40)) == 10 &&
            tree_key(11, 12, 1ull | (1ull << 5) | (1ull << 40)) == 15 &&
            tree_key(12, 12, 1ull | (1ull << 5) | (1ull << 40)) == 50 && tree_key(9, 12, 1ull | (1ull << 40)) == 9,
        "tree_key 64");
  for (int L = 0; L < 32; ++L) CHECK(sfa_row(L) == (L >> 2) + 8 * (L & 1), "sfa_row");
  // attention warp rows cover each (token, head) of their tokens exactly once: 16 / hpg tokens x hpg heads
  for (int hpg : {16, 4, 1}) {
    int seen[16][32] = {};
    for (int r = 0; r < 16; ++r) seen[attn_row_tok(r, hpg)][attn_row_head(r, hpg, 1)]++;
    int tok = hpg == 1 ? 16 : 16 / hpg;
    for (int t = 0; t < tok; ++t)
      for (int hh = 0; hh < (hpg == 1 ? 1 : hpg); ++hh)
        CHECK(seen[t][hpg == 1 ? 1 : hpg + hh] == 1, "attn rows hpg %d tok %d head %d", hpg, t, hh);
  }
}

// decode attn r6: attn_coop3_kernel's unit-end decisions (index.h c3_*) replayed with symbolic states (the ascending
// list of split ids a fold holds) over random ragged row sets and CTA counts, CTAs arriving in random order: every
// group's partial must be written once and hold exactly its splits in order (= coop2's in-register group fold), and
// each handoff slot is written once per launch, before it is read.
static void test_c3() {
  for (int trial = 0; trial < 400; ++trial) {
    const int G = 8, nkv = 2, rows = 1 + int(rng() % 6);
    std::vector<int> s0(rows), ns(rows), base(rows + 1, 0);
    for (int e = 0; e < rows; ++e) {
      s0[e] = int(rng() % 20);
      ns[e] = rng() % 5 == 0 ? 0 : 1 + int(rng() % (trial % 3 == 0 ? 70 : 12));  // (0: a skipped row)
      base[e + 1] = base[e] + nkv * ns[e];
    }
    const int U = base[rows];
    if (U == 0) continue;
    const int P = 1 + int(rng() % (trial % 2 ? 9 : 400));
    // unit -> (row, head, split) and its group's unit range
    auto decode = [&](int u, int& e, int& s, int& u0, int& u1) {
      e = 0;
      while (base[e + 1] <= u) ++e;
      const int rel = u - base[e], i = rel % ns[e], jg = (s0[e] + i) / G;
      s = s0[e] + i;
      const int s0g = std::max(jg * G, s0[e]), s1g = std::min(jg * G + G - 1, s0[e] + ns[e] - 1);
      u0 = u - (s - s0g);
      u1 = u + (s1g - s);
    };
    std::vector<std::vector<int>> slot(size_t(P) * 8);
    std::vector<int> written(size_t(P) * 8, 0), cnt(P, 0);
    std::vector<std::vector<int>> part(U);  // indexed by the group's first unit
    std::vector<int> nparts(U, 0);
    std::vector<int> order(P);
    for (int i = 0; i < P; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (int i : order) {
      const int lo = c3_lo(i, U, P), hi = c3_lo(i + 1, U, P);
      std::vector<int> g;
      for (int u = lo; u < hi; ++u) {
        int e, s, u0, u1;
        decode(u, e, s, u0, u1);
        const bool own = u0 >= lo;
        if (own) {
          if (u == u0) g.clear();
          g.push_back(u);  // (the unit id stands for its split state)
        } else {
          const int k = c3_piece(u, lo);
          CHECK(k >= 1 && k <= 7, "c3 piece slot %d", k);
          slot[size_t(i) * 8 + k] = {u};
          written[size_t(i) * 8 + k]++;
        }
        if (u != u1 && u != hi - 1) continue;
        if (own && u == u1) {
          part[u0] = g;
          nparts[u0]++;
          continue;
        }
        if (own) {
          slot[size_t(i) * 8] = g;
          written[size_t(i) * 8]++;
        }
        const int owner = own ? i : c3_cta(u0, U, P);
        if (++cnt[owner] < c3_contrib(u0, u1, U, P)) continue;
        cnt[owner] = 0;  // last arriver: prefix, then every later CTA's pieces
        std::vector<int> f = slot[size_t(owner) * 8];
        for (int v = c3_lo(owner + 1, U, P); v <= u1; ++v) {
          const int c = c3_cta(v, U, P);
          const auto& r = slot[size_t(c) * 8 + c3_piece(v, c3_lo(c, U, P))];
          CHECK(r.size() == 1 && r[0] == v, "c3 piece of unit %d missing (U %d P %d)", v, U, P);
          f.insert(f.end(), r.begin(), r.end());
        }
        part[u0] = f;
        nparts[u0]++;
      }
    }
    for (int u = 0; u < U; ++u) {
      int e, s, u0, u1;
      decode(u, e, s, u0, u1);
      if (u != u0) continue;
      std::vector<int> want;
      for (int v = u0; v <= u1; ++v) want.push_back(v);
      CHECK(nparts[u0] == 1 && part[u0] == want, "c3 group at unit %d (U %d P %d): %d writes, %zu splits", u0, U, P,
            nparts[u0], part[u0].size());
    }
    for (int i = 0; i < P; ++i) CHECK(cnt[i] == 0, "c3 counter %d left at %d", i, cnt[i]);
    for (size_t k = 0; k < written.size(); ++k) CHECK(written[k] <= 1, "c3 slot %zu written %d times", k, written[k]);
    for (int u = 0; u < U; ++u) CHECK(c3_lo(c3_cta(u, U, P), U, P) <= u && u < c3_lo(c3_cta(u, U, P) + 1, U, P),
                                      "c3_cta %d", u);
  }
}

// r12 (MG_ATTN_KSPLIT): gp_lo deals each group once, ascending; replaying the kernels' piece / split / slot formulas
// with group ids as states, the fold kernel's per-row sequence (reset, folds, output) == the unsplit kernel's
static void test_gp() {
  for (int ng = 1; ng <= 70; ++ng)
    for (int S = 1; S <= 40; ++S) {
      int next = 0;
      for (int s = 0; s < S; ++s) {
        const int a = gp_lo(s, ng, S), b = gp_lo(s + 1, ng, S);
        CHECK(a == next && b >= a && (S > ng || b > a), "gp_lo ng %d S %d split %d: [%d, %d)", ng, S, s, a, b);
        next = b;
      }
      CHECK(next == ng, "gp_lo ng %d S %d covers %d", ng, S, next);
    }
  for (int trial = 0; trial < 300; ++trial) {
    const int GK = 4096, gpp = 1 + int(rng() % 9), P = gpp * GK, S = 2 + int(rng() % 12);
    const int last = int(rng() % (40 * GK)), keys = last + 1;  // (a CTA row block: keys [0, last])
    std::vector<int> want, got;                                // -1 reset, g fold group g, -2 output
    for (int k0 = 0; k0 < keys; k0 += P) {
      int jg0 = 0, jg1 = last / GK;
      const bool init = jg0 * GK >= k0, fin = (jg1 + 1) * GK <= k0 + P;
      jg0 = std::max(jg0, k0 / GK);
      jg1 = std::min(jg1, (k0 + P) / GK - 1);
      if (jg0 > jg1) continue;
      if (init) want.push_back(-1);  // unsplit: folds at each group end of [jg0, jg1]
      for (int g = jg0; g <= jg1; ++g) want.push_back(g);
      if (fin) want.push_back(-2);
      std::vector<int> slot(gpp, -9), wr(gpp, 0);
      for (int z = 0; z < S; ++z) {  // GP kernel: split z's groups, each closed group's state to its slot
        const int a = jg0 + gp_lo(z, jg1 - jg0 + 1, S), b = jg0 + gp_lo(z + 1, jg1 - jg0 + 1, S) - 1;
        for (int g = a; g <= b; ++g) slot[g - k0 / GK] = g, wr[g - k0 / GK]++;
      }
      if (init) got.push_back(-1);  // fold kernel
      for (int g = jg0; g <= jg1; ++g) {
        CHECK(wr[g - k0 / GK] == 1, "gp slot of group %d written %d times", g, wr[g - k0 / GK]);
        got.push_back(slot[g - k0 / GK]);
      }
      if (fin) got.push_back(-2);
    }
    CHECK(got == want && !want.empty() && want.back() == -2, "gp fold sequence (keys %d, P %d, S %d)", keys, P, S);
  }
  CHECK(gp_splits(510, 170, 64, 32, 2040, 2) == 1, "gp_splits: a 2,040-row chunk stays unsplit");
  CHECK((int64_t(64) << 20) / (int64_t(2040) * 2 * GP_STATE * 4) < 2, "r12b: 2,040 rows never fit 2 group slots");
  for (int lm = 0; lm < 2; ++lm)  // r12b (coop3 issue): kv_row(slot0 + key) == kv_row(slot0) + key x step in a sub-chunk
    for (int64_t slot0 = 0; slot0 < 4 * PAGE; slot0 += 64)
      for (int key = 0; key < 64; ++key)
        CHECK(kv_row(slot0 + key, 13, 5, lm) == kv_row(slot0, 13, 5, lm) + key * (lm ? 1 : 13), "kv_row step lm %d", lm);
  for (int C : {2, 26, 76}) {  // (4 / 100 / 300 rows at 256k: split, and the model's time at most 1/2 / 1/3 / 0.6)
    const int s = gp_splits(C, 170, 64, 32, 4 * C, 2);
    const double r = gp_cost(C, 170, 64, 32, 4 * C, 2, s) / gp_cost(C, 170, 64, 32, 4 * C, 2, 1);
    CHECK(s > 1 && r <= (C == 2 ? 0.1 : C == 26 ? 0.34 : 0.6), "gp_splits C %d -> %d (x%.2f)", C, s, 1 / r);
  }
  CHECK(gp_splits(2, 170, 1, 32, 4, 2) == 1, "gp_splits: one group");
  for (int C = 1; C <= 600; C += 7)
    for (int NG : {2, 5, 33, 256}) {
      const int s = gp_splits(C, 170, NG, 12, 8 * C / 2, 2);
      CHECK(s >= 1 && s <= std::min(12, NG), "gp_splits C %d NG %d -> %d", C, NG, s);
      CHECK(C < 170 || s == 1 || C % 170 != 0, "gp_splits full waves C %d -> %d", C, s);
    }
}

static std::vector<float> read_f32(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) std::exit(2);
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f) / 4;
  std::fseek(f, 0, SEEK_SET);
  std::vector<float> v(n);
  if (std::fread(v.data(), 4, n, f) != size_t(n)) std::exit(2);
  std::fclose(f);
  return v;
}
template <typename T>
static void write_v(const char* path, const std::vector<T>& v) {
  FILE* f = std::fopen(path, "wb");
  std::fwrite(v.data(), sizeof(T), v.size(), f);
  std::fclose(f);
}

// the fp8 smem state's layout, writer vs readers (cold prefill r11: window s8 read the sliding fp8 row state, which
// is fold_into_smem<D, true>'s swizzled smem state, with out_row's plain indices: rel rms ~1). The writer (o.x / .y /
// .z / .w = o[2k][2h], o[2k + 1][2h], o[2k][2h + 1], o[2k + 1][2h + 1] at f8_st_col(r, 16 k + 4 t) + 0..3) puts the
// accumulator of f8_o_col column c at the position each reader looks up for column c: out_row<D, F8, true> (lane t,
// columns 2 t + 8 j + e) and fold_smem_smem<D, true> (the same); and the layout really is swizzled for odd rows, so a
// plain-index reader (the r11 bug) fails this check.
static void test_f8_state_layout() {
  const int D = 128;
  for (int r = 0; r < 16; ++r) {
    int at[D];  // position -> f8_o_col column written there
    for (int i = 0; i < D; ++i) at[i] = -1;
    for (int t = 0; t < 4; ++t)
      for (int k = 0; k < D / 16; ++k) {
        const int base = f8_st_col(r, 16 * k + 4 * t);
        const int src[4][2] = {{2 * k, 0}, {2 * k + 1, 0}, {2 * k, 1}, {2 * k + 1, 1}};  // (nd, e)
        for (int q = 0; q < 4; ++q) at[base + q] = f8_o_col(src[q][0], t, src[q][1]);
      }
    int swz = 0;
    for (int t = 0; t < 4; ++t)
      for (int j = 0; j < D / 8; ++j)
        for (int e = 0; e < 2; ++e) {
          const int c = 2 * t + 8 * j + e;
          CHECK(at[f8_st_col(r, c)] == c, "f8 state row %d col %d: reader finds col %d", r, c, at[f8_st_col(r, c)]);
          swz += at[c] != c;
        }
    CHECK((swz != 0) == (r & 1), "f8 state row %d: swizzled %d (odd rows only)", r, swz);
  }
}

// decode r6: xpf_lines covers exactly the bytes of k-steps [s0, s0 + n) of a tile (no line outside the buffer, every
// byte of the range in a returned line), for both scale layouts and the real decode shapes
static void test_xpf() {
  const int KSs[] = {64, 104, 312};
  for (int KS : KSs)
    for (int a4 = 0; a4 < 2; ++a4)
      for (int sc = 0; sc < 2; ++sc) {
        const int64_t tiles = 5, size = tiles * KS * (sc ? 64 : 512);
        for (int64_t rt = 0; rt < tiles; ++rt)
          for (int s0 = 0; s0 < KS; s0 += 7)
            for (int n = 0; s0 + n <= KS; n += 5) {
              int64_t f, c;
              xpf_lines(rt, KS, s0, n, a4, sc, &f, &c);
              int64_t lo, hi;  // the range's bytes (W4A16 scales: whole 256-B units)
              if (!sc) lo = (rt * KS + s0) * 512, hi = lo + int64_t(n) * 512;
              else if (a4) lo = (rt * KS + s0) * 64, hi = lo + int64_t(n) * 64;
              else lo = (rt * (KS / 4) + s0 / 4) * 256, hi = n ? (rt * (KS / 4) + (s0 + n - 1) / 4 + 1) * 256 : lo;
              CHECK(n == 0 ? c == 0 : (f * 128 <= lo && (f + c) * 128 >= hi && f * 128 + 128 > lo &&
                                       (f + c - 1) * 128 < hi && (f + c - 1) * 128 < size),
                    "xpf KS %d a4 %d sc %d rt %lld s0 %d n %d", KS, a4, sc, (long long)rt, s0, n);
            }
      }
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::string mode = argv[1];
  if (mode == "selftest") {
    test_w4a4(ROWS_PLAIN);
    test_w4a4(ROWS_SWIGLU);
    test_w4a16();
    test_lut();
    for (int i = 0; i < 4; ++i) test_f8_attn();
    for (int i = 0; i < 4; ++i) test_f8_vt();
    test_f8_state_layout();
    test_slots();
    test_c3();
    test_c3k();
    test_gp();
    test_xpf();
    std::printf(fails ? "%d failures\n" : "ok\n", fails);
    return fails ? 1 : 0;
  }
  if (mode == "quant" && argc == 6) {
    auto x = read_f32(argv[2]);
    float gs = std::strtof(argv[3], nullptr);
    std::vector<uint8_t> codes(x.size()), sc(x.size() / 16);
    for (size_t b = 0; b < sc.size(); ++b) sc[b] = nvfp4_block_sw(x.data() + 16 * b, gs, codes.data() + 16 * b);
    write_v(argv[4], codes);
    write_v(argv[5], sc);
    return 0;
  }
  if (mode == "gumbel" && argc == 6) {
    uint32_t key = gumbel_key(std::strtoull(argv[2], nullptr, 10), std::strtoull(argv[3], nullptr, 10));
    int V = std::atoi(argv[4]);
    std::vector<float> u(V);
    for (int v = 0; v < V; ++v) u[v] = gumbel_u(key, uint32_t(v));
    write_v(argv[5], u);
    return 0;
  }
  if (mode == "repack" && argc == 9) {  // repack kind K map half row_bytes in.u8 out.u8 (repack_kernel's gather)
    const int kind = std::atoi(argv[2]);
    const int64_t K = std::atoll(argv[3]), half = std::atoll(argv[5]), rb = std::atoll(argv[6]);
    const int map = std::atoi(argv[4]);
    FILE* f = std::fopen(argv[7], "rb");
    if (!f) return 3;
    std::fseek(f, 0, SEEK_END);
    const int64_t n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> src(n), dst(n);
    if (std::fread(src.data(), 1, n, f) != size_t(n)) return 3;
    std::fclose(f);
    for (int64_t i = 0; i < n; ++i) {
      int64_t row, byte;
      if (kind == 0) w4a4_code_src(i, K, map, half, &row, &byte);
      else if (kind == 1) w4a4_scale_src(i, K, map, half, &row, &byte);
      else if (kind == 2) w4a16_code_src(i, K, &row, &byte);
      else w4a16_scale_src(i, K, &row, &byte);
      dst[i] = src[row * rb + byte];
    }
    write_v(argv[8], dst);
    return 0;
  }
  if (mode == "sincos" && argc == 4) {
    auto a = read_f32(argv[2]);
    std::vector<float> out(2 * a.size());
    for (size_t i = 0; i < a.size(); ++i) sincos_rope(a[i], &out[2 * i], &out[2 * i + 1]);
    write_v(argv[3], out);
    return 0;
  }
  return 2;
}
