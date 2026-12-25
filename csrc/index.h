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

// decode r6 (cross-kernel L2 prefetch, MG_XPF): the 128-byte lines holding k-steps [s0, s0 + n) of row tile rt of a
// repacked matrix with KS k-steps, from the buffer start: codes (512 B a step, both orders), scales W4A4 (64 B a step)
// or W4A16 (256 B per 4 steps). Every line returned lies inside the buffer (it holds a byte of the range).
MG_HD void xpf_lines(int64_t rt, int KS, int s0, int n, int a4, int scales, int64_t* first, int64_t* count) {
  int64_t lo, hi;
  if (!scales) lo = (rt * KS + s0) * 512, hi = lo + int64_t(n) * 512;
  else if (a4) lo = (rt * KS + s0) * 64, hi = lo + int64_t(n) * 64;
  else lo = (rt * (KS / 4) + s0 / 4) * 256, hi = (rt * (KS / 4) + (s0 + n - 1) / 4 + 1) * 256;
  *first = lo / 128;
  *count = n > 0 ? (hi - 1) / 128 - lo / 128 + 1 : 0;
}

// real k (within the 64-chunk) of A/B element (MMA step s, lane t, half q: 0 -> MMA-k 2t.., 1 -> 2t + 8..; e: 0/1)
MG_HD int w4a16_real_k(int s, int t, int q, int e) { return 16 * t + 4 * s + 2 * q + e; }

// --------------------------------------------------------------------------------------------- KV addressing (#3 #12)
MG_HD int64_t page_slot(const int32_t* tbl, int64_t pos) { return int64_t(tbl[pos / PAGE]) * PAGE + pos % PAGE; }
// sparse r3 (per-kv-head page sets): a negative row slot r names kv head h's own page-table row ~r + h (rows ~r and
// ~r + 1 hold the two heads' virtual tables); r >= 0 is the row of both heads, as before
MG_HD int64_t tbl_row(int r, int h) { return r < 0 ? int64_t(~r) + h : int64_t(r); }
// decode attn r7: the pool row (of [rows, nkv, bytes]) holding key slot `slot` of pool layer gl (Gl layers).
// Token-major (lm = 0, before r7): [slot][layer]; layer-major (lm = 1, kvpool MG_KV_LAYOUT=layer): [page][layer][slot
// in page], so one layer's keys of a page are one contiguous span (256 x nkv x 64 B codes, x 8 B scales).
MG_HD int64_t kv_row(int64_t slot, int Gl, int gl, int lm) {
  return lm ? ((slot / PAGE) * Gl + gl) * PAGE + slot % PAGE : slot * Gl + gl;
}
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
// tree spec (ARCHITECTURE §8 "tree spec"): a verify row of a draft tree attends to the context plus its own path.
// Its K / V rows are stored at the request's anchor position + row index (qkvg_post: row_flags bits 8-13 = row index -
// depth), its RoPE / key range use the logical position anchor + depth. tmask bit i = the request's row i is the row
// itself or one of its ancestors (popc = depth + 1; ancestors precede it, one per depth). Logical key kp at or after
// the anchor lives at anchor + (index of the (kp - anchor)-th set bit): the key sequence a row reads equals the W = 1
// decode of its path, so every kernel decision (splits, groups, sub-chunks, masks) and every bit match it.
MG_HD int64_t tree_key(int64_t kp, int64_t qpos, uint64_t m) {
  // (spec r8: 64-bit masks for the 64-row bucket; a path is still <= 16 rows, so popc <= 16)
#ifdef __CUDA_ARCH__  // (the same answer from the bit intrinsics: fewer registers in the coop kernels' load loops)
  const int64_t anchor = qpos - (__popcll(m) - 1);
  if (m == 0 || kp < anchor || kp > qpos) return kp;
  const int k = int(kp - anchor);
  const uint32_t lo = uint32_t(m), hi = uint32_t(m >> 32);
  const int pl = __popc(lo);
  return anchor + int64_t(k < pl ? __fns(lo, 0u, k + 1) : 32 + __fns(hi, 0u, k - pl + 1));
#else
  int n = 0;
  for (int i = 0; i < 64; ++i) n += int((m >> i) & 1);
  const int64_t anchor = qpos - (n - 1);
  if (m == 0 || kp < anchor) return kp;
  int64_t k = kp - anchor;
  for (int i = 0; i < 64; ++i)
    if ((m >> i) & 1) {
      if (k == 0) return anchor + i;
      --k;
    }
  return kp;  // (kp past the row: never visible)
#endif
}

// decode attn r6 (attn.cuh attn_coop3_kernel): U split units (row, kv head, 512-key split; split fastest) dealt to P
// persistent CTAs in contiguous ranges, CTA i owning [c3_lo(i), c3_lo(i + 1)). A group's units [u0, u1] fold in
// order: the CTA holding u0 (the owner) folds its run of them in registers; when the group continues past the
// owner's range, the owner leaves that prefix state in its handoff slot 0, every later CTA holding units of the group
// leaves each one's split state in slot c3_piece(u, lo) (1 .. 7: only a CTA's first group can start before it), and
// the last of the c3_contrib CTAs to arrive folds prefix, then pieces, ascending (int: U P < 2^31 at <= 256 rows).
MG_HD int c3_lo(int i, int U, int P) { return int(int64_t(i) * U / P); }
MG_HD int c3_cta(int u, int U, int P) { return int((int64_t(u + 1) * P - 1) / U); }  // the CTA whose range holds u
MG_HD int c3_piece(int u, int lo) { return 1 + (u - lo); }
MG_HD int c3_contrib(int u0, int u1, int U, int P) {  // CTAs holding units of [u0, u1]
  int n = 1;
  for (int u = u0 + 1; u <= u1; ++u) n += c3_lo(c3_cta(u, U, P), U, P) == u;
  return n;
}

// r12 (attn.cuh attn_prefill8pp_kernel GP, MG_ATTN_KSPLIT): a direct-mode fp8 prefill CTA's ng key groups of one
// piece dealt to S splits (blockIdx.z), split s owning [gp_lo(s), gp_lo(s + 1)): contiguous, ascending, each group
// once; every split non-empty when S <= ng.
MG_HD int gp_lo(int s, int ng, int S) { return int(int64_t(s) * ng / S); }
// fp32 floats of one warp's group state (16 rows x (128 o + m + l)): a partial slot, as the row_ws state
constexpr int GP_STATE = 16 * (128 + 2);
// cold prefill r13 (MG_ATTN_FP8X=18): SM slots of the 3-warpgroup kernel's group states (%smid < this; GB202 has
// at most 192 SMs), 12 warp states each
constexpr int TRI_SLOTS = 256;
// Splits S for a call of C CTAs (ncta x nkv) over NG key groups at `slots` resident CTAs, a piece holding <= gmax
// groups. The CTAs of a long-context call all take ~the same time (~86 us a group a CTA at fp8x 10: window kvl's
// 2,040 rows at 128k, 3 waves), so a piece costs ceil(C S / slots) waves of a split's ceil(groups / S) groups; a
// split call adds a fold launch per piece (~8 us) and the group states' round trip (T nkv GP_STATE x 4 B a group,
// written and read, ~1.5 TB/s). S = 1 (the unsplit kernel) unless the model saves >= 10%; else the smallest S within
// 5% of the best.
MG_HD double gp_cost(int C, int slots, int NG, int gmax, int64_t T, int nkv, int S) {
  const double tg = 86e-6, tl = 8e-6, bw = 1.5e12;
  if (S <= 1) return double((C + slots - 1) / slots) * NG * tg;
  const int np = (NG + gmax - 1) / gmax, gpc = (NG + np - 1) / np;
  return double(np) * double((int64_t(C) * S + slots - 1) / slots) * double((gpc + S - 1) / S) * tg + np * tl +
         double(NG) * double(T) * nkv * GP_STATE * 4.0 * 2.0 / bw;
}
MG_HD int gp_splits(int C, int slots, int NG, int gmax, int64_t T, int nkv) {
  if (C < 1 || slots < 1 || NG < 2 || gmax < 2) return 1;
  const int smax = (gmax < NG ? gmax : NG) < 32 ? (gmax < NG ? gmax : NG) : 32;
  double tb = gp_cost(C, slots, NG, gmax, T, nkv, 1);
  const double t1 = tb;
  for (int S = 2; S <= smax; ++S) {
    const double t = gp_cost(C, slots, NG, gmax, T, nkv, S);
    tb = t < tb ? t : tb;
  }
  if (tb >= 0.9 * t1) return 1;
  for (int S = 2; S <= smax; ++S)
    if (gp_cost(C, slots, NG, gmax, T, nkv, S) <= 1.05 * tb) return S;
  return 1;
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

// decode attn r14 (attn.cuh attn_coop3_kernel R14): raw K 16 B chunk ch of key `key` sits at chunk position
// c3k_chunk(key, ch) of its 64 B row (the 8 keys of one LDS.128 land on 8 bank groups); lane (g, t)'s mma B register r
// of k-step kk for key `key` is the e2m1 pair byte_perm(word 2 kk, word 2 kk + 1, c3k_sel(t)) byte r (byte t of each)
MG_HD int c3k_chunk(int key, int ch) { return ch ^ ((key >> 1) & 3); }
MG_HD uint32_t c3k_sel(int t) { return uint32_t(t) | (uint32_t(t + 4) << 4); }

// ------------------------------------------------------------------- fp8 prefill attention (#8, MG_ATTN_FP8)
// mma.m16n8k32 e4m3 fragments (A: lane (g, t) reg r byte j = row g + 8 (r & 1), k 4t + j + 16 (r >> 1); B: reg r byte
// j = k 4t + j + 16 r, column g; C as m16n8k16). K / V sub-chunks sit in smem as e4m3 [64 keys][128 B], 16-byte
// chunks xor-swizzled per key like the bf16 rows (swz), so ldmatrix rows of 8 keys hit 8 distinct bank groups.
MG_HD int swz8(int key, int chunk) { return key * 128 + ((chunk ^ (key & 7)) << 4); }
// QK^T B (non-trans ldmatrix x4, b16 = 2 e4m3): lane -> (key, chunk) of n-tile pair (2 np, 2 np + 1), k-step kk;
// regs 0 / 1 = b0 / b1 of n-tile 2 np, 2 / 3 of 2 np + 1
MG_HD int f8_k_key(int np, int lane) { return 16 * np + 8 * (lane >> 4) + (lane & 7); }
MG_HD int f8_k_chunk(int kk, int lane) { return 2 * kk + ((lane >> 3) & 1); }
// P V: the MMA-k order inside a 32-key step is permuted (A and B agree, so the sum is unchanged): MMA-k 4t + j of A reg
// r <-> key 2t + (j & 1) + 8 (j >> 1) + 16 (r >> 1). Lane t's QK^T accumulators (keys 8 nt + 2t, + 1) then are its A
// bytes with no shuffle, and B comes from ldmatrix.trans b16 (x4: key rows 32 kk2 + 8 m .., matrix m = lane / 8) by
// two byte permutes per pair of registers (f8_vfrag).
MG_HD int f8_pv_key(int r, int t, int j) { return 2 * t + (j & 1) + 8 * (j >> 1) + 16 * (r >> 1); }
MG_HD int f8_v_key(int kk2, int lane) { return 32 * kk2 + 8 * (lane >> 3) + (lane & 7); }
// trans registers of keys (k0 + 2t, k0 + 2t + 1) and (k0 + 8 + ..) at d (2g, 2g + 1) -> B of the even-d / odd-d n-tile
MG_HD void f8_vfrag(uint32_t lo, uint32_t hi, uint32_t& even, uint32_t& odd) {
  even = byte_perm(lo, hi, 0x6420);
  odd = byte_perm(lo, hi, 0x7531);
}
// head-dim column of P V accumulator o[nd][2 h + e] of lane t: n-tiles 2c / 2c + 1 = even / odd d of 16-d chunk c
MG_HD int f8_o_col(int nd, int t, int e) { return 16 * (nd >> 1) + 4 * t + 2 * e + (nd & 1); }
// cold prefill r5: where an fp8 smem state (fold_into_smem<D, true>) keeps column c of row r (c ^ 16 (r & 1): a lane's
// 4 columns one float4, conflict-free). Every reader of such a state goes through it: fold_smem_smem<D, true> and
// (cold prefill r11, sliding fp8, whose row state is that smem state) out_row<D, F8, true>.
MG_HD int f8_st_col(int r, int c) { return c ^ (16 * (r & 1)); }
// cold prefill r8 (MG_ATTN_FP8X 9 / 10): a V sub-chunk stored transposed, so P V's B fragments come from plain
// ldmatrix with no byte permutes. 128 rows of 64 B: row (d & 1) 64 + d / 2 (even d first, so the 8 rows a lane group
// reads are adjacent), 16-byte segment s = key / 16 xor'd with (d / 4) & 3 (8 distinct bank groups a phase), and
// inside a segment the P V MMA-k order (f8_pv_key: byte 4t + j <-> key 2t + (j & 1) + 8 (j >> 1)).
MG_HD int f8_vt_off(int key, int d) {
  const int k = key & 15;
  return ((d & 1) * 64 + (d >> 1)) * 64 + (((key >> 4) ^ ((d >> 2) & 3)) << 4) + 4 * ((k >> 1) & 3) + 2 * (k >> 3) +
         (k & 1);
}
// lane's row address for the non-trans ldmatrix x4 of k-step kk2, 16-d chunk c: regs 0 / 1 = b0 / b1 of the even-d
// n-tile 2c, 2 / 3 of the odd 2c + 1 (the registers f8_vfrag builds from ldmatrix.trans at f8_v_key)
MG_HD int f8_vt_row(int kk2, int c, int lane) {
  const int m = lane >> 3, r = lane & 7;
  return (m >> 1) * 4096 + c * 512 + r * 64 + (((2 * kk2 + (m & 1)) ^ (r >> 1)) << 4);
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
