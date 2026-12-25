// #3 decode global (NVFP4 pages), #4 decode sliding (bf16 ring), #8 prefill (pages / ring + chunk scratch) and the
// ViT bidirectional variant, all from one per-warp routine so decode rows == prefill rows bit for bit (kref.attention).
//
// A warp owns 16 query rows: one token's 16 heads of a KV group (QM_GQA), or 16 tokens of one head (QM_TOK, ViT).
// Keys stream through shared memory in 64-key sub-chunks at absolute 64-aligned positions. Inside a 512-key split
// the state is updated online (FA2 style); at each split end the split state folds into the group state, at each
// group end (G splits, absolute) the group state folds into the row state: fold() is kref's combine step
// (mn = max(m, m_s); a = expf(m - mn), b = expf(m_s - mn); l = l a + l_s b; o = o a + o_s b), ascending. Decode
// writes each group's state to a workspace and attn_combine folds them; prefill folds them in shared memory. A key
// that no row of a warp can see leaves every row's state unchanged bit for bit, so which sub-chunks a kernel visits
// does not change any result. (phase 2 cuda: the within-split online update and the two-level fold are tolerance-
// level deviations from kref's per-split max / single-level combine; kref allows tolerance for attention.)
#pragma once
#include "common.cuh"
#include "smem.h"

namespace mg {

enum QMode : int { QM_GQA = 0, QM_TOK = 1 };
enum KSrc : int { KS_PAGES = 0, KS_RING = 1, KS_GATHER = 2 };

struct AttnArgs {
  const __nv_bfloat16* q;     // QM_GQA: [T, nh, D]; QM_TOK: [n, nh, D] (rows through idx)
  const __nv_bfloat16* gate;  // [T, nh D] or null
  __nv_bfloat16* out;         // [T, nh D]
  int nh, nkv;
  float scale;                // fp32(D^-0.5)
  int window;                 // sliding window (0: none)
  int G;                      // splits per group
  const int32_t* pos;         // [T] absolute positions (QM_GQA)
  const int32_t* row_slot;    // [T] sequence slot
  const int4* cta;            // [ncta]: rows [x, y) of this CTA; z / w: the sequence's (or ViT set's) row range
  // KS_PAGES
  const uint8_t *pk, *pks, *pv, *pvs;
  const int32_t* tbl;
  int tbl_stride, Gl, glayer;  // pool layers, this layer's index
  int lmaj;                    // decode attn r7: layer-major pool (index.h kv_row)
  // KS_RING (+ prefill scratch: keys at positions >= pos[seq row 0] come from scratch rows)
  const __nv_bfloat16* ring;
  int R, SW, layer;
  const __nv_bfloat16 *k_scr, *v_scr;  // [T, nkv, D] or null
  // KS_GATHER (ViT): k / v [n, nh, D], set rows through idx
  const __nv_bfloat16 *kg, *vg;
  const int32_t* idx;
  // decode workspace (null: direct output)
  float* part_o;   // [T, nh, J, D]
  float* part_ml;  // [T, nh, J, 2]
  int J;
  int block;      // drafter block visibility (kref.attention block=)
  int early;      // coop kernels / combine release the next kernel: 1 right after their PDL wait (perf round 1),
                  // 2 before it (perf round 2), 0 at the end
  float* row_ws;  // perf round 2: prefill row states [T, nkv, 16, D + 2] fp32 (attn_prefill_kernel)
  int csel;       // perf round 3 (coop / coop2 page kernels): > 0 skip rows with >= csel keys, < 0 skip rows with
                  // < -csel keys, 0 every row (the launcher splits rows between the two kernels by context)
  int vsel;       // spec perf (global decode, one CTA entry per row): > 0: 8-entry groups of one request whose
                  // context (first row position + 1) is >= vsel run on attn_verify (mma_owns), the coop kernels skip
                  // them; 0 off
  int ncta;       // CTA entries (vsel)
  const int64_t* tmask;  // tree spec (coop / coop2 decode rows only): [T] ancestor mask of each row (index.h
                         // tree_key), 0 = not a tree row (keys read in place); null: none
  // cold prefill (attn_prefill8x_kernel / kv8_fill_kernel): e4m3 K / V of key piece [kv8_k0, kv8_k0 + kv8_P) of
  // kv8_n sequences, K at ((j P + kp - k0) nkv + h) 128, V after the kv8_n P nkv 128 K bytes; sequence j's rows start
  // at kv8_row[j] (= the CTA table's z) and it has kv8_keys[j] keys
  uint8_t* kv8;
  int kv8_P, kv8_k0, kv8_n;
  int kv8_row[4], kv8_keys[4];
  int kv8_s0[4];  // cold prefill r11 (MG_ATTN_SLIDE8): sequence j's scratch rows are keys [kv8_s0[j], + P); global 0
  int fcomb;      // decode r5 (coop / coop2): the combine runs inside the attention kernel (coop_finish), no launch
  // r12 (MG_ATTN_KSPLIT, attn_prefill8pp_kernel GP + attn_gfold8_kernel): the current piece's group states
  // [T][nkv][gp_n][GP_STATE] fp32 (slot = group - kv8_k0 / GK), gp_s key splits a CTA row block (blockIdx.z)
  float* gpart;
  int gp_n, gp_s;
};

constexpr int ATT_WARPS = 4, ATT_KC = 64;  // warps per CTA, keys per sub-chunk

template <int D>
struct AttnSmem {
  static constexpr int ROWB = 256;                         // bytes per key row (16 chunks, xor-swizzled)
  static constexpr int KV = 2 * ATT_KC * ROWB;             // K and V
  static constexpr int ST = ATT_WARPS * 16 * (D + 2) * 4;  // one state set (o + m + l) for every warp
};

__device__ __forceinline__ int swz(int key, int chunk) { return key * 256 + ((chunk ^ (key & 7)) << 4); }

// per-element combine (kref.attention 'Combine'), fp32. L2 (cold prefill r7, MG_ATTN_FP8X=7): m in log2 units, ex2a
template <bool L2 = false>
__device__ __forceinline__ void fold_ml(float& m, float& l, float ms, float ls, float& a, float& b) {
  float mn = fmaxf(m, ms);
  if constexpr (L2) {  // (2^0 spelled 1: a fold with an empty side must be the identity bit for bit, whatever MUFU
                       // returns for 0, or chunked == whole would break on the splits past a row's last key)
    a = m == -INFINITY ? 0.f : m == mn ? 1.f : ex2a(m - mn);
    b = ms == -INFINITY ? 0.f : ms == mn ? 1.f : ex2a(ms - mn);
  } else {
    a = m == -INFINITY ? 0.f : expf(m - mn);
    b = ms == -INFINITY ? 0.f : expf(ms - mn);
  }
  l = __fadd_rn(__fmul_rn(l, a), __fmul_rn(ls, b));
  m = mn;
}

// key-range of a CTA (absolute positions for QM_GQA; set indices for QM_TOK) and whether key kp is valid
struct KeyRange {
  int64_t first, last;  // inclusive
};

template <int D, int QM, int KS>
__device__ __forceinline__ KeyRange cta_keys(const AttnArgs& p, int4 c) {
  KeyRange r;
  if constexpr (QM == QM_TOK) {
    r.first = 0;
    r.last = c.w - c.z - 1;
  } else {
    int64_t p0 = p.pos[c.x], p1 = p.pos[(p.block ? c.w : c.y) - 1];  // block mode: every block row's key
    r.first = first_key(p0, p.window);
    r.last = p1;
  }
  return r;
}

// Load (dequantize) the keys [kp0, kp0 + 64) of kv head h into swizzled smem; invalid keys are zero (their V must
// not carry NaN into the P V product). All threads of the CTA take part.
//
// window A perf: the NVFP4-page load is split into fetch_pages (global -> registers) and store_pages (dequant ->
// smem), so the kernel issues sub-chunk n + 1's loads before computing on sub-chunk n; the bf16 ring (decode mode)
// streams sub-chunk n + 1 with cp.async into a second buffer. Same bytes reach the same smem slots: results are
// unchanged bit for bit.
struct PageFrag {  // one thread's share of a 64-key NVFP4 sub-chunk: key tid / 2, half tid % 2
  uint4 kc[2], vc[2];
  uint32_t ksc, vsc;
  bool ok;
};

__device__ __forceinline__ void fetch_pages(const AttnArgs& p, int4 c, int h, int64_t kp0, KeyRange kr, PageFrag& f) {
  // thread -> (key, half): 64 keys x 2 halves of 64 elements = 128 threads
  const int tid = threadIdx.x, key = tid >> 1, hf = tid & 1;
  const int64_t kp = kp0 + key;
  f.ok = kp >= kr.first && kp <= kr.last;
  if (f.ok) {
    int64_t slot = page_slot(p.tbl + tbl_row(p.row_slot[c.x], h) * p.tbl_stride, kp);
    int64_t base = kv_row(slot, p.Gl, p.glayer, p.lmaj) * p.nkv + h;
    const uint4* kq = reinterpret_cast<const uint4*>(p.pk + base * 64 + hf * 32);
    const uint4* vq = reinterpret_cast<const uint4*>(p.pv + base * 64 + hf * 32);
    f.kc[0] = kq[0]; f.kc[1] = kq[1]; f.vc[0] = vq[0]; f.vc[1] = vq[1];
    f.ksc = *reinterpret_cast<const uint32_t*>(p.pks + base * 8 + hf * 4);
    f.vsc = *reinterpret_cast<const uint32_t*>(p.pvs + base * 8 + hf * 4);
  }
}

// NB blocks of 16 e2m1 codes (2 words each, w[2b], w[2b + 1]) with e4m3 scale byte b of sc -> bf16 chunks chunk0 +
// 2b, + 1 of key row `key` (zeros when !ok). perf round 2: shared by every NVFP4 page dequant (same ops as before).
template <int NB>
__device__ __forceinline__ void store_blocks(const uint32_t* w, uint32_t sc, bool ok, uint8_t* dst, int key, int chunk0) {
#pragma unroll
  for (int b = 0; b < NB; ++b) {  // a block of 16 elements = 2 chunks of 8 bf16
    uint4 o0 = make_uint4(0, 0, 0, 0), o1 = o0;
    if (ok) {
      uint32_t s2 = bf16x2_bcast(e4m3_to_f32((sc >> (8 * b)) & 255));
      uint32_t e0[4], e1[4];
      e2m1x8_to_bf16x8(w[2 * b], e0);
      e2m1x8_to_bf16x8(w[2 * b + 1], e1);
      o0 = make_uint4(bf16x2_mul(e0[0], s2), bf16x2_mul(e0[1], s2), bf16x2_mul(e0[2], s2), bf16x2_mul(e0[3], s2));
      o1 = make_uint4(bf16x2_mul(e1[0], s2), bf16x2_mul(e1[1], s2), bf16x2_mul(e1[2], s2), bf16x2_mul(e1[3], s2));
    }
    const int chunk = chunk0 + 2 * b;
    *reinterpret_cast<uint4*>(dst + swz(key, chunk)) = o0;
    *reinterpret_cast<uint4*>(dst + swz(key, chunk + 1)) = o1;
  }
}

// decode attn r14: store_blocks with the hardware e2m1 / e4m3 -> bf16 cvts (same values, same stores)
template <int NB>
__device__ __forceinline__ void store_blocks_hw(const uint32_t* w, uint32_t sc, bool ok, uint8_t* dst, int key, int chunk0) {
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    uint4 o0 = make_uint4(0, 0, 0, 0), o1 = o0;
    if (ok) {
      const uint32_t s2 = e4m3_bcast_bf16x2_hw(sc, b);
      uint32_t e0[4], e1[4];
      e2m1x8_to_bf16x8_hw(w[2 * b], e0);
      e2m1x8_to_bf16x8_hw(w[2 * b + 1], e1);
      o0 = make_uint4(bf16x2_mul(e0[0], s2), bf16x2_mul(e0[1], s2), bf16x2_mul(e0[2], s2), bf16x2_mul(e0[3], s2));
      o1 = make_uint4(bf16x2_mul(e1[0], s2), bf16x2_mul(e1[1], s2), bf16x2_mul(e1[2], s2), bf16x2_mul(e1[3], s2));
    }
    const int chunk = chunk0 + 2 * b;
    *reinterpret_cast<uint4*>(dst + swz(key, chunk)) = o0;
    *reinterpret_cast<uint4*>(dst + swz(key, chunk + 1)) = o1;
  }
}

__device__ __forceinline__ void store_pages(const PageFrag& f, uint8_t* sk, uint8_t* sv) {
  const int tid = threadIdx.x, key = tid >> 1, hf = tid & 1;
  store_blocks<4>(&f.kc[0].x, f.ksc, f.ok, sk, key, hf * 8);
  store_blocks<4>(&f.vc[0].x, f.vsc, f.ok, sv, key, hf * 8);
}

// bf16 source row of key kp (K: kv 0, V: kv 1) of kv head h: ring / prefill scratch (KS_RING), gathered set row (ViT)
template <int D, int KS>
__device__ __forceinline__ const __nv_bfloat16* kv_src(const AttnArgs& p, int4 c, int h, int64_t kp, int kv) {
  if constexpr (KS == KS_RING) {
    const int64_t ps0 = p.pos[c.z];  // the sequence's first row position in this step
    if (p.k_scr != nullptr && kp >= ps0) return (kv ? p.v_scr : p.k_scr) + ((c.z + (kp - ps0)) * p.nkv + h) * D;
    return p.ring + ((((int64_t(p.row_slot[c.x]) * p.R + ring_slot(kp, p.R)) * p.SW + p.layer) * 2 + kv) * p.nkv +
                     h) * D;
  } else {
    return (kv ? p.vg : p.kg) + (int64_t(p.idx[c.z + kp]) * p.nkv + h) * D;
  }
}

template <int D, int QM, int KS, int NTH = ATT_WARPS * 32>
__device__ __forceinline__ void load_kv(const AttnArgs& p, int4 c, int h, int64_t kp0, KeyRange kr, uint8_t* sk,
                                        uint8_t* sv) {
  if constexpr (KS == KS_PAGES) {
    static_assert(D == 128 && NTH == ATT_WARPS * 32, "pages hold head_dim 128 (128-thread fetch)");
    PageFrag f;
    fetch_pages(p, c, h, kp0, kr, f);
    store_pages(f, sk, sv);
  } else {
    constexpr int CH = D / 8;  // 16-byte chunks per key row
    for (int i = threadIdx.x; i < ATT_KC * CH * 2; i += NTH) {
      const int kv = i / (ATT_KC * CH), key = (i / CH) % ATT_KC, ch = i % CH;
      const int64_t kp = kp0 + key;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kp >= kr.first && kp <= kr.last) v = *reinterpret_cast<const uint4*>(kv_src<D, KS>(p, c, h, kp, kv) + ch * 8);
      *reinterpret_cast<uint4*>((kv ? sv : sk) + swz(key, ch)) = v;
    }
  }
}

// load_kv's bf16 path as cp.async (the caller commits / waits); invalid keys are zero-filled
template <int D, int KS>
__device__ __forceinline__ void issue_kv_async(const AttnArgs& p, int4 c, int h, int64_t kp0, KeyRange kr,
                                               uint8_t* sk, uint8_t* sv) {
  constexpr int CH = D / 8;
  for (int i = threadIdx.x; i < ATT_KC * CH * 2; i += ATT_WARPS * 32) {
    const int kv = i / (ATT_KC * CH), key = (i / CH) % ATT_KC, ch = i % CH;
    const int64_t kp = kp0 + key;
    const bool ok = kp >= kr.first && kp <= kr.last;
    const __nv_bfloat16* src = ok ? kv_src<D, KS>(p, c, h, kp, kv) + ch * 8 : p.ring;  // (!ok: not read)
    cp_async16_z((kv ? sv : sk) + swz(key, ch), src, ok);
  }
}

// cold prefill r4 (MG_ATTN_PROF): clock()-instrumented builds of the fp8 ping-pong and sliding prefill kernels (separate
// template instances; the production ones carry none of it). Lane 0 of every warp adds its per-phase SM cycles into
// g_attn_prof[kernel][phase] (op attn_prof reads / resets them): a measured breakdown where ncu can't run.
constexpr int PROF_PH = 8;  // phases per kernel; slot 7 = sub-chunks visited (summed over warps)
__device__ unsigned long long g_attn_prof[3 * PROF_PH];  // (decode attn r6: row 2 = attn_coop3_kernel)
template <bool ON>
struct Prof {
  uint32_t t = 0, a[PROF_PH - 1] = {};
  __device__ __forceinline__ void start() {
    if constexpr (ON) t = uint32_t(clock());
  }
  __device__ __forceinline__ void lap(int i) {  // (i compile-time after unrolling)
    if constexpr (ON) {
      const uint32_t n = uint32_t(clock());
      a[i] += n - t;
      t = n;
    }
  }
  __device__ __forceinline__ void flush(int kern, uint32_t subchunks) {
    if constexpr (ON) {
      if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int i = 0; i < PROF_PH - 1; ++i) atomicAdd(&g_attn_prof[kern * PROF_PH + i], (unsigned long long)a[i]);
        atomicAdd(&g_attn_prof[kern * PROF_PH + PROF_PH - 1], (unsigned long long)subchunks);
      }
    }
  }
};

// one output row (lane t's columns d = 2t + 8j, + 1) from a folded state row: o / l (/ 256 when F8: o carries P's
// scale), gated, bf16. cold prefill r5: every state value and gate is loaded before the first store (a store to
// p.out could alias the next load, so load -> store per element serialized 32 L2 round trips). Same arithmetic.
// SW (cold prefill r11): orow is row r of an fp8 smem state (fold_into_smem<D, true>'s swizzled columns, f8_st_col)
// JB (cold prefill r13, FP8X=18): columns in batches of JB n-tiles (fewer values live across the division's
// slow-path call in a 168-register kernel); same elements, same arithmetic
template <int D, bool F8, bool SW = false, int JB = D / 8>
__device__ __forceinline__ void out_row(const AttnArgs& p, const float* orow, float l, int64_t o0, int r = 0) {
  const int t = threadIdx.x & 3;
#pragma unroll
  for (int j0 = 0; j0 < D / 8; j0 += JB) {
    float v[JB][2], gt[JB][2];
#pragma unroll
    for (int jj = 0; jj < JB; ++jj)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = j0 + jj;
        v[jj][e] = orow[SW ? f8_st_col(r, 2 * t + 8 * j + e) : 2 * t + 8 * j + e];
        gt[jj][e] = p.gate != nullptr ? __bfloat162float(p.gate[o0 + 2 * t + 8 * j + e]) : 0.f;
      }
#pragma unroll
    for (int jj = 0; jj < JB; ++jj)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = j0 + jj;
        float x = __fdiv_rn(v[jj][e], l);
        if constexpr (F8) x = __fmul_rn(x, 1.f / 256.f);  // (1 / F8_P)
        if (p.gate != nullptr) x = __fmul_rn(x, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt[jj][e]))));
        p.out[o0 + 2 * t + 8 * j + e] = __float2bfloat16_rn(x);
      }
  }
}

// issue_kv_async for one of K / V by NTH threads, for the sliding prefill kernel (KS_RING, head_dim 128), with the
// address math strength-reduced (cold prefill r5: kv_src per 16-byte copy re-read pos / row_slot from global and
// took an int64 modulo, ~650 cycles a copy in the r4 profile). ps0 = pos[c.z], rrow = row_slot[c.x] * R come from the caller; one int modulo per
// sub-chunk, then +16 keys per copy with a wrap. Same source rows as kv_src (kp >= 0, R >= 16), same slots.
template <int NTH>
__device__ __forceinline__ void issue_ring1_async(const AttnArgs& p, int z, int h, int kp0, int first, int last,
                                                  int kv, uint8_t* dst, int ps0, int64_t rrow) {
  constexpr int D = 128, CH = D / 8, STEP = NTH / CH;
  const int ch = threadIdx.x % CH, key0 = threadIdx.x / CH;
  const __nv_bfloat16* scr = kv ? p.v_scr : p.k_scr;
  int slot = (kp0 + key0) % p.R;
#pragma unroll
  for (int u = 0; u < ATT_KC / STEP; ++u) {
    const int key = key0 + STEP * u, kp = kp0 + key;
    const bool ok = kp >= first && kp <= last;
    const __nv_bfloat16* src =
        p.k_scr != nullptr && kp >= ps0  // (kv_src's test)
            ? scr + ((int64_t(z) + (kp - ps0)) * p.nkv + h) * D
            : p.ring + ((((rrow + slot) * p.SW + p.layer) * 2 + kv) * p.nkv + h) * D;
    cp_async16_z(dst + swz(key, ch), ok ? src + ch * 8 : p.ring, ok);
    slot += STEP;
    if (slot >= p.R) slot -= p.R;
  }
}

template <int D>
struct WarpState {
  float o[D / 8][4];
  float m[2], l[2];
};

// state in smem: per warp [16][D] o, then m[16], l[16]
template <int D>
__device__ __forceinline__ float* st_o(float* base, int warp) { return base + warp * 16 * (D + 2); }

// fold a frag-held state (ms, ls, os) into a smem state (lane-owned elements; m / l written by lane t == 0).
// F8: o in the fp8 P V accumulator layout (index.h f8_o_col; the smem state keeps plain columns)
// PL (cold prefill r13, FP8X=18; F8 only): plain columns instead of f8_st_col's swizzle (a global-memory state: no
// banks, and lane-constant offsets keep the addresses out of registers); same elements, same arithmetic
template <int D, bool F8 = false, bool L2 = false, bool PL = false>
__device__ __forceinline__ void fold_into_smem(float* st, const WarpState<D>& s) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float* so = st;
  float* sm = st + 16 * D;
  float* sl = sm + 16;
  float a[2], b[2], mm[2], ll[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mm[h] = sm[g + 8 * h];
    ll[h] = sl[g + 8 * h];
    fold_ml<L2>(mm[h], ll[h], s.m[h], s.l[h], a[h], b[h]);
  }
  if constexpr (F8) {
    // cold prefill r5: the fp8 group state in smem is swizzled (row r keeps column c at c ^ 16 (r & 1)), so a lane's
    // 4 columns 16 k + 4 t .. + 3 (n-tiles 2k, 2k + 1 x e) are one float4 and the 8 lanes of a 128-byte wavefront
    // (rows g, g + 1) hit different banks; the plain layout put all 8 rows g of an access in one bank (8-way). fp8
    // states only (fold_smem_smem<D, true> reads them back); same elements, same arithmetic.
#pragma unroll
    for (int k0 = 0; k0 < D / 16; k0 += 4) {
      float4* x[4][2];
      float4 v[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = g + 8 * h;
          const int cc = 16 * (k0 + j) + 4 * t;
          x[j][h] = reinterpret_cast<float4*>(so + r * D + (PL ? cc : f8_st_col(r, cc)));
          v[j][h] = *x[j][h];
        }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int nd = 2 * (k0 + j);  // (f8_o_col: col 16 k + 4 t + 2 e + (nd & 1))
          float4 o;
          o.x = __fadd_rn(__fmul_rn(v[j][h].x, a[h]), __fmul_rn(s.o[nd][2 * h], b[h]));
          o.y = __fadd_rn(__fmul_rn(v[j][h].y, a[h]), __fmul_rn(s.o[nd + 1][2 * h], b[h]));
          o.z = __fadd_rn(__fmul_rn(v[j][h].z, a[h]), __fmul_rn(s.o[nd][2 * h + 1], b[h]));
          o.w = __fadd_rn(__fmul_rn(v[j][h].w, a[h]), __fmul_rn(s.o[nd + 1][2 * h + 1], b[h]));
          *x[j][h] = o;
        }
    }
  } else {
  // cold prefill r5: 4 n-tiles' 16 values loaded, then folded and stored. One load -> store at a time made every
  // element a round trip (the compiler can't move a load above the previous element's store through `st`): 64
  // serialized L2 round trips per fold into row_ws (sliding layers fold there every 512 keys). Same arithmetic.
#pragma unroll
  for (int n0 = 0; n0 < D / 8; n0 += 4) {
    float* x[4][2][2];
    float v[4][2][2];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int nd = n0 + j;
          x[j][h][e] = so + (g + 8 * h) * D + 8 * nd + 2 * t + e;
          v[j][h][e] = *x[j][h][e];
        }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          *x[j][h][e] = __fadd_rn(__fmul_rn(v[j][h][e], a[h]), __fmul_rn(s.o[n0 + j][2 * h + e], b[h]));
  }
  }
  __syncwarp();
  if (t == 0)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      sm[g + 8 * h] = mm[h];
      sl[g + 8 * h] = ll[h];
    }
  __syncwarp();
}

// fold_into_smem(st, s) of a just-reset state st (o 0, m -inf, l 0) into s itself: the same fold_ml and per-element
// operations on the same values, so s ends up holding exactly what st would (cold prefill r6, sliding G = 1)
template <int D>
__device__ __forceinline__ void fold_into_reset(WarpState<D>& s) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float mm = -INFINITY, ll = 0.f, a, b;
    fold_ml(mm, ll, s.m[h], s.l[h], a, b);
#pragma unroll
    for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
      for (int e = 0; e < 2; ++e) s.o[nd][2 * h + e] = __fadd_rn(__fmul_rn(0.f, a), __fmul_rn(s.o[nd][2 * h + e], b));
    s.m[h] = mm;
    s.l[h] = ll;
  }
}

// fold smem state `src` into smem state `dst` (same lane-owned elements), then reset src. SW: src is an fp8 state
// (fold_into_smem<D, true>'s swizzled columns)
template <int D, bool SW = false, bool L2 = false>
__device__ __forceinline__ void fold_smem_smem(float* dst, float* src) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  WarpState<D> s;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    s.m[h] = src[16 * D + g + 8 * h];
    s.l[h] = src[16 * D + 16 + g + 8 * h];
  }
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        s.o[nd][2 * h + e] = src[(g + 8 * h) * D + (SW ? f8_st_col(g + 8 * h, 8 * nd + 2 * t + e) : 8 * nd + 2 * t + e)];
  fold_into_smem<D, false, L2>(dst, s);
}

// cold prefill r13 (FP8X=18): fold_smem_smem<D, SW, L2> four n-tiles at a time (16 src + 16 dst values live, not
// the whole 64-value src state): the same fold_ml and the same per-element operations on the same values
template <int D, bool SW = false, bool L2 = false>
__device__ __forceinline__ void fold_smem_smem_n(float* dst, const float* src) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float* sm = dst + 16 * D;
  float* sl = sm + 16;
  float a[2], b[2], mm[2], ll[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mm[h] = sm[g + 8 * h];
    ll[h] = sl[g + 8 * h];
    fold_ml<L2>(mm[h], ll[h], src[16 * D + g + 8 * h], src[16 * D + 16 + g + 8 * h], a[h], b[h]);
  }
#pragma unroll
  for (int n0 = 0; n0 < D / 8; n0 += 4) {
    float v[4][2][2], w[4][2][2];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = g + 8 * h, c = 8 * (n0 + j) + 2 * t + e;
          v[j][h][e] = dst[r * D + c];
          w[j][h][e] = src[r * D + (SW ? f8_st_col(r, c) : c)];
        }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          dst[(g + 8 * h) * D + 8 * (n0 + j) + 2 * t + e] =
              __fadd_rn(__fmul_rn(v[j][h][e], a[h]), __fmul_rn(w[j][h][e], b[h]));
  }
  __syncwarp();
  if (t == 0)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      sm[g + 8 * h] = mm[h];
      sl[g + 8 * h] = ll[h];
    }
  __syncwarp();
}

template <int D>
__device__ __forceinline__ void reset_smem_state(float* st) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e) st[(g + 8 * h) * D + 8 * nd + 2 * t + e] = 0.f;
  __syncwarp();
  if (t == 0)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      st[16 * D + g + 8 * h] = -INFINITY;
      st[16 * D + 16 + g + 8 * h] = 0.f;
    }
  __syncwarp();
}

template <int D>
__device__ __forceinline__ void reset_state(WarpState<D>& s) {
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd) s.o[nd][0] = s.o[nd][1] = s.o[nd][2] = s.o[nd][3] = 0.f;
  s.m[0] = s.m[1] = -INFINITY;
  s.l[0] = s.l[1] = 0.f;
}

// one 64-key sub-chunk for one warp's 16 rows: online update of the split state. FULL (perf round 2): every key
// is visible to every row, so vis is not read (the masked path with vis all true: same operations, same bits).
// (cold prefill r3: split into qk16 / softmax_pv16 so the sliding prefill kernel can load V between them; same ops)
template <int D>
__device__ __forceinline__ void qk16(float (&sc)[8][4], const uint32_t (&qa)[D / 16][4], const uint8_t* sk) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
  const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
  for (int np = 0; np < 4; ++np)
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, sk + swz(16 * np + (mi >> 1) * 8 + mr, 2 * kk + (mi & 1)));
      mma_bf16(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_bf16(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
}

template <int D, bool FULL = false>
__device__ __forceinline__ void softmax_pv16(WarpState<D>& s, float (&sc)[8][4], const uint8_t* sv,
                                             const bool (&vis)[8][2][2], float scale) {
  const int lane = threadIdx.x & 31, t = lane & 3;
  const int mi = lane >> 3, mr = lane & 7;
  // scale, mask, chunk row max
  float cmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = (FULL || vis[nt][i & 1][i >> 1]) ? __fmul_rn(sc[nt][i], scale) : -INFINITY;
      sc[nt][i] = v;
      cmax[i >> 1] = fmaxf(cmax[i >> 1], v);
    }
  float alpha[2], mnew[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    cmax[h] = fmaxf(cmax[h], __shfl_xor_sync(0xffffffffu, cmax[h], 1));
    cmax[h] = fmaxf(cmax[h], __shfl_xor_sync(0xffffffffu, cmax[h], 2));
    mnew[h] = fmaxf(s.m[h], cmax[h]);
    live[h] = mnew[h] != -INFINITY;
    alpha[h] = expf(s.m[h] == -INFINITY ? -INFINITY : s.m[h] - mnew[h]);  // (branch-free: softmax8's note)
  }
  float psum[2] = {0.f, 0.f};
  uint32_t pa[4][4];  // P as the A operand of 4 k16 steps
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    float pv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = i >> 1;
      pv[i] = expf(live[h] ? sc[nt][i] - mnew[h] : -INFINITY);
      psum[h] = __fadd_rn(psum[h], pv[i]);
    }
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(pv[0], pv[1]);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(pv[2], pv[3]);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    psum[h] = __fadd_rn(psum[h], __shfl_xor_sync(0xffffffffu, psum[h], 1));
    psum[h] = __fadd_rn(psum[h], __shfl_xor_sync(0xffffffffu, psum[h], 2));
    if (live[h]) {
      s.l[h] = __fadd_rn(__fmul_rn(s.l[h], alpha[h]), psum[h]);
      s.m[h] = mnew[h];
    }
  }
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (live[i >> 1]) s.o[nd][i] = __fmul_rn(s.o[nd][i], alpha[i >> 1]);
  // pa regs: [kk][0] = (row g, keys 16kk + 2t..), [kk][1] = (row g + 8, ..), [kk][2] = (row g, + 8), [kk][3]
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    uint32_t a0 = pa[kk][0], a1 = pa[kk][1], a2 = pa[kk][2], a3 = pa[kk][3];
#pragma unroll
    for (int nd = 0; nd < D / 8; nd += 2) {
      uint32_t r[4];
      ldmatrix_x4_trans(r, sv + swz(16 * kk + (mi & 1) * 8 + mr, nd + (mi >> 1)));
      mma_bf16(s.o[nd], a0, a1, a2, a3, r[0], r[1]);
      mma_bf16(s.o[nd + 1], a0, a1, a2, a3, r[2], r[3]);
    }
  }
  (void)t;
}

template <int D, bool FULL = false>
__device__ __forceinline__ void attend_chunk(WarpState<D>& s, const uint32_t (&qa)[D / 16][4], const uint8_t* sk,
                                             const uint8_t* sv, const bool (&vis)[8][2][2], float scale) {
  float sc[8][4];
  qk16<D>(sc, qa, sk);
  softmax_pv16<D, FULL>(s, sc, sv, vis, scale);
}

// grid: (ncta, nkv (QM_GQA) | nh (QM_TOK), Jz). Direct mode (part_o == null) folds every group in smem.
// QM_GQA rows: HPG heads per KV group (16 for the target, 4 for the drafter), so a warp's 16 rows are 16 / HPG
// tokens x HPG heads; QM_TOK rows: 16 tokens of one head. Block mode (drafter): keys at positions >= the sequence's
// first row position are visible to every row (kref.attention block=).
template <int D, int QM, int KS, int HPG>
__global__ void __launch_bounds__(ATT_WARPS * 32, 1) attn_kernel(AttnArgs p) {
  static_assert(D % 16 == 0 && (D / 8) % 2 == 0, "head_dim");
  static_assert(QM == QM_TOK ? HPG == 1 : (HPG == 16 || HPG == 4 || HPG == 8), "heads per group");
  constexpr int TPW = QM == QM_GQA ? 16 / HPG : 16;  // tokens per warp
  constexpr bool PER_ROW = QM == QM_GQA && HPG < 16;  // rows of a warp at different positions
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sk = smem;
  uint8_t* sv = smem + ATT_KC * 256;
  float* grp = reinterpret_cast<float*>(smem + AttnSmem<D>::KV);
  float* glob = grp + ATT_WARPS * 16 * (D + 2);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.y;
  pdl_wait();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM, KS>(p, c);
  const bool direct = p.part_o == nullptr;
  const int64_t bstart = (QM == QM_GQA && p.block) ? int64_t(p.pos[c.z]) : INT64_MAX;
  int64_t jg0 = group_of(kr.first, p.G), jg1 = group_of(kr.last, p.G);
  if (!direct) {
    jg0 += blockIdx.z;
    if (jg0 > jg1) return;
    jg1 = jg0;
  }
  const int nrows = c.y - c.x;
  // the sub-chunks a pass visits are the consecutive 64-aligned positions [cs, ce] (splits are 512-aligned), so the
  // one after kp0 is kp0 + 64 up to ce.
  // decode mode keeps no row state: that region holds the ring path's second K / V buffer (at a fixed offset)
  const bool dbuf = KS == KS_RING && !direct;
  if constexpr (KS == KS_RING) static_assert(AttnSmem<D>::ST >= AttnSmem<D>::KV, "second K / V buffer");
  constexpr int B1 = AttnSmem<D>::KV + AttnSmem<D>::ST;  // smem offset of the second buffer
  float* my_grp = st_o<D>(grp, warp);
  float* my_glob = st_o<D>(glob, warp);
  auto rtok = [](int r) { return attn_row_tok(r, HPG); };
  auto rhead = [&](int r) { return attn_row_head(r, HPG, h); };
  // drafter r2 (block == 2): rows before the sequence's first row (the round's key-range anchor row) only give the
  // CTA its first key (cta_keys), they are not attended: the 16 block rows take one pass instead of two
  const int rbeg = (QM == QM_GQA && p.block == 2) ? max(c.z - c.x, 0) : 0;
  for (int r0 = rbeg; r0 < nrows; r0 += ATT_WARPS * TPW) {
    const int wt0 = r0 + warp * TPW;  // this warp's first token; a warp without rows still helps load K / V
    const bool has = wt0 < nrows;
    uint32_t qa[D / 16][4];
    int64_t qpos[2] = {0, 0};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = g + 8 * hh, tk = min(wt0 + rtok(r), nrows - 1);
      const __nv_bfloat16* qrow;
      if constexpr (QM == QM_GQA) {
        qrow = p.q + (int64_t(c.x + tk) * p.nh + rhead(r)) * D;
        qpos[hh] = p.pos[c.x + tk];
      } else {
        qrow = p.q + (int64_t(p.idx[c.x + tk]) * p.nh + h) * D;
      }
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk) {
        qa[kk][hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * t);
        qa[kk][2 + hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * t);
      }
    }
    if (direct) reset_smem_state<D>(my_glob);
    WarpState<D> st;
    PageFrag f;
    const int64_t cs = max(jg0 * p.G * int64_t(SPLIT), kr.first & ~int64_t(ATT_KC - 1));  // first sub-chunk
    const int ce = int(min(kr.last, (jg1 + 1) * p.G * int64_t(SPLIT) - 1));  // last one (positions < 2^31)
    if constexpr (KS == KS_PAGES) {
      fetch_pages(p, c, h, cs, kr, f);
    } else if (dbuf) {
      __syncthreads();  // the previous row pass consumed both buffers
      issue_kv_async<D, KS>(p, c, h, cs, kr, sk, sv);
      cp_async_commit();
    }
    int it = 0;  // sub-chunk index of this pass: buffer it & 1 (dbuf)
    for (int64_t jg = jg0; jg <= jg1; ++jg) {
      reset_smem_state<D>(my_grp);
      const int64_t sp0 = jg * p.G, sp1 = sp0 + p.G - 1;
      for (int64_t sp = max(sp0, split_of(kr.first)); sp <= min(sp1, split_of(kr.last)); ++sp) {
        reset_state<D>(st);
        const int cb0 = int(max(sp * SPLIT, kr.first & ~int64_t(ATT_KC - 1)));
        const int cb1 = int(min(sp * SPLIT + SPLIT - 1, kr.last));
        for (int kp0 = cb0; kp0 <= cb1; kp0 += ATT_KC) {
          const uint8_t *ck = sk, *cv = sv;
          const bool more = kp0 + ATT_KC <= ce;
          if constexpr (KS == KS_PAGES) {
            __syncthreads();  // previous chunk fully consumed
            store_pages(f, sk, sv);
            __syncthreads();
            if (more) fetch_pages(p, c, h, kp0 + ATT_KC, kr, f);  // in flight during the compute
          } else if (dbuf) {
            __syncthreads();  // sub-chunk it - 1 consumed: its buffer takes sub-chunk it + 1
            const int nb = it & 1 ? 0 : B1;  // the buffer sub-chunk it - 1 used
            if (more) issue_kv_async<D, KS>(p, c, h, kp0 + ATT_KC, kr, sk + nb, sv + nb);
            cp_async_commit();
            cp_async_wait<1>();  // sub-chunk it landed (this thread's copies)
            __syncthreads();     // (everyone's)
            if (it & 1) {
              ck = sk + B1;
              cv = sv + B1;
            }
          } else {
            __syncthreads();  // previous chunk fully consumed
            load_kv<D, QM, KS>(p, c, h, kp0, kr, sk, sv);
            __syncthreads();
          }
          ++it;
          if (has) {
            bool vis[8][2][2];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int64_t kp = kp0 + 8 * nt + 2 * t + e;
                const bool ok = kp >= kr.first && kp <= kr.last;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  bool v = ok;
                  if constexpr (QM == QM_GQA)
                    v = ok && (visible(qpos[PER_ROW ? hh : 0], kp, p.window) || kp >= bstart);
                  vis[nt][e][hh] = v;
                }
              }
            attend_chunk<D>(st, qa, ck, cv, vis, p.scale);
          }
        }
        if (has) fold_into_smem<D>(my_grp, st);
      }
      if (has && !direct) {
        // workspace: this warp's rows, slot blockIdx.z
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = g + 8 * hh, tk = wt0 + rtok(r);
          if (tk >= nrows) continue;
          const int64_t slot = ((int64_t(c.x) + tk) * p.nh + rhead(r)) * p.J + blockIdx.z;
          for (int d = 2 * t; d < D; d += 8) {
            p.part_o[slot * D + d] = my_grp[r * D + d];
            p.part_o[slot * D + d + 1] = my_grp[r * D + d + 1];
          }
          if (t == 0) {
            p.part_ml[slot * 2] = my_grp[16 * D + r];
            p.part_ml[slot * 2 + 1] = my_grp[16 * D + 16 + r];
          }
        }
      } else if (has) {
        fold_smem_smem<D>(my_glob, my_grp);
      }
    }
    if (direct && has) {
      // out = o / l, gated: bf16(out * sigmoid(gate)) (text layers)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = g + 8 * hh, tk = wt0 + rtok(r);
        if (tk >= nrows) continue;
        const int64_t tok = int64_t(c.x) + tk, head = rhead(r);
        const int64_t orow = QM == QM_GQA ? tok : int64_t(p.idx[tok]);
        const float l = my_glob[16 * D + 16 + r];
        for (int d = 2 * t; d < D; d += 8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = __fdiv_rn(my_glob[r * D + d + e], l);
            int64_t oi = (orow * p.nh + head) * D + d + e;
            if (p.gate != nullptr) {
              float gt = __bfloat162float(p.gate[oi]);
              v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
            }
            p.out[oi] = __float2bfloat16_rn(v);
          }
      }
    }
  }
  pdl_launch();
}

// decode combine: fold row (token, head)'s group partials ascending, divide, gate. grid (T, nh), block D.
// ngroups per row from the same CTA key range the attention kernel used (row_cta: CTA index of each row).
// perf round 1: the first U partials load before (in parallel with) the row_cta -> cta -> pos lookups that give n
// (slots past n are read, never folded: same bits).
// perf round 2 (early == 2): the coop kernels and this combine call launch_dependents before their PDL wait, so the
// o_proj GEMM after them is resident while qkvg_post and the attention run and streams its weights into L2 there
// (with early == 1 it started only once the attention had finished: its prefetch overlapped the combine alone).
// Safe because neither the combine nor a GEMM reads anything but weights before its own wait, every kernel waits,
// and the kernel after the GEMM starts only once the GEMM is past its wait (attention and combine complete).
template <int D>
__global__ void __launch_bounds__(D) attn_combine_kernel(AttnArgs p, const int32_t* row_cta) {
  if (p.early == 2) pdl_launch();
  pdl_wait();
  if (p.early == 1) pdl_launch();
  const int64_t tok = blockIdx.x;
  const int head = blockIdx.y, d = threadIdx.x;
  constexpr int U = 8;  // window A perf: partials loaded U at a time ahead of their (unchanged, ascending) fold
  const int64_t base = (tok * p.nh + head) * p.J;
  float ms[U], ls[U], os[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int64_t j = base + min(u, p.J - 1);
    ms[u] = p.part_ml[j * 2];
    ls[u] = p.part_ml[j * 2 + 1];
    os[u] = p.part_o[j * D + d];
  }
  const int4 c = p.cta[row_cta[tok]];
  if (p.block == 2 && tok < c.z) return;  // (drafter r2: an anchor row, not attended)
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);
  // groups past J were never computed (the engine sizes J for its longest context); never read past the slots
  const int n = min(int(group_of(kr.last, p.G) - group_of(kr.first, p.G)) + 1, p.J);
  float m = -INFINITY, l = 0.f, o = 0.f;
  for (int j0 = 0; j0 < n; j0 += U) {
    if (j0 > 0) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int64_t j = base + min(j0 + u, n - 1);
        ms[u] = p.part_ml[j * 2];
        ls[u] = p.part_ml[j * 2 + 1];
        os[u] = p.part_o[j * D + d];
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (j0 + u < n) {
        float a, b;
        fold_ml(m, l, ms[u], ls[u], a, b);
        o = __fadd_rn(__fmul_rn(o, a), __fmul_rn(os[u], b));
      }
  }
  float v = __fdiv_rn(o, l);
  int64_t oi = (tok * p.nh + head) * D + d;
  if (p.gate != nullptr) {
    float gt = __bfloat162float(p.gate[oi]);
    v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
  }
  p.out[oi] = __float2bfloat16_rn(v);
  if (!p.early) pdl_launch();
}

// ------------------------------------------------------------------ perf round 1: cooperative decode attention
// Decode CTAs that own one query row (W = 1 buckets: the 16 heads of one token = one warp's 16 MMA rows). In
// attn_kernel only warp 0 computes there and every 64-key sub-chunk waits for its own load (sliding decode ~47 us a
// layer for 2,048 keys). Here all 4 warps share each sub-chunk, every element computed by attend_chunk's operations:
//   QK^T  warp w: n-tiles 2w, 2w + 1 (keys 16 w .. 16 w + 15), each accumulator's kk chain unchanged;
//   max   each warp's row max -> smem, folded with fmaxf (exact, order-free) = attend_chunk's cmax;
//   p     warp w writes its keys' fp32 p to smem; every warp rebuilds psum in attend_chunk's order (nt, then i) and
//         packs the same bf16 P fragments;
//   P V   warp w: d-columns 32 w .. 32 w + 31 (nd 4 w .. 4 w + 3), each accumulator's kk chain unchanged;
//   state m, l identical in every warp, o split by columns; split -> group fold in registers = fold_into_smem.
// K / V stream through a COOP_ST-deep cp.async ring: bf16 ring rows straight into the swizzled K / V layout; NVFP4
// pages as raw bytes, dequantized per sub-chunk by store_pages (same values, same smem slots). The partials equal
// attn_kernel's bit for bit (window: MG_ATTN_COOP 0 vs 1, and single rows == verify rows).
constexpr int COOP_KVB = 2 * ATT_KC * 256;           // one bf16 K | V sub-chunk
constexpr int COOP_RAWB = 2 * ATT_KC * 64 + 2 * ATT_KC * 8;  // raw NVFP4 K codes | V codes | K scales | V scales
constexpr int COOP_PST = 72;                         // fp32 p row stride (floats)
constexpr int COOP_PGMAX = 64;                       // page-table entries a CTA's key group may span

template <int KS>
struct CoopSmem {
  static constexpr int ST = KS == KS_RING ? 3 : 4;  // stages
  static constexpr int KV = KS == KS_RING ? 0 : ST * COOP_RAWB;  // offset of the bf16 K | V buffer (pages)
  static constexpr int RED = KS == KS_RING ? ST * COOP_KVB : KV + COOP_KVB;
  static constexpr int PT = RED + ATT_WARPS * 16 * 4;
  static constexpr int BYTES = PT + (KS == KS_RING ? 0 : COOP_PGMAX * 4);
};
static_assert(CoopSmem<KS_RING>::BYTES == attn_coop_smem(false) && CoopSmem<KS_PAGES>::BYTES == attn_coop_smem(true),
              "smem.h attn_coop_smem");

__device__ __forceinline__ void cp_async8_z(void* smem, const void* gmem, bool ok) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(a), "l"(gmem), "r"(ok ? 8 : 0) : "memory");
}

// perf round 3: this row belongs to the other page kernel of the launch (after the PDL wait: an exiting CTA still
// orders the kernel after it behind the one before it)
// spec perf: entries [8 e, 8 e + 8) (e = entry / 8) are one request at context >= vsel: the 8-warp verify kernel
// runs them (attn_prefill_kernel<KS_PAGES, true>); the coop kernels skip them. Both sides evaluate this predicate.
__device__ __forceinline__ bool mma_owns(const AttnArgs& p, int entry) {
  const int e0 = entry & ~7;
  if (p.vsel <= 0 || e0 + 7 >= p.ncta) return false;
  const int4 a = p.cta[e0], b = p.cta[e0 + 7];
  if (p.tmask != nullptr && p.tmask[a.z] != 0) return false;  // tree rows: per-row key remap (coop / coop2 only)
  return a.z == b.z && a.w == b.w && int64_t(p.pos[a.z]) + 1 >= p.vsel;
}

__device__ __forceinline__ bool coop_skip(const AttnArgs& p, KeyRange kr) {
  if (mma_owns(p, blockIdx.x)) return true;
  return p.csel > 0 ? kr.last + 1 >= p.csel : (p.csel < 0 && kr.last + 1 < -int64_t(p.csel));
}

// ------------------------------------------------------------- decode r5: the decode combine inside the attention
// MG_ATTN_FCOMB (default 1; the launcher turns it off when the 8-warp verify kernel may take rows): a coop / coop2 CTA
// that owns a row's only key group (n == 1: every row at short global context) finishes the row from registers; with
// n > 1 each CTA writes its partial as before, counts itself on a per-(row, kv head) counter after a threadfence, and
// the last of the n CTAs folds the n partials (read back through L2, JC groups at a time staged in the K / V buffers
// it no longer needs) and writes out. Both run attn_combine_kernel's per-element operations in its order (fold_ml
// from m = -inf, l = 0, o = 0 over groups 0 .. n - 1, o / l, gate), so out equals the two-kernel path bit for bit
// (matrix: MG_ATTN_FCOMB=0 vs 1 on coop, coop2, their split, tree rows). Saves the combine launch (~2.3 us a layer at
// short context; at long context the last CTA's fold of 16 heads replaces the combine's 32 CTAs, about even).
constexpr int FCOMB_MAX = 8192;  // (row, kv head) counters
__device__ int g_comb_cnt[FCOMB_MAX];

// MULTI false: n <= JC (the launcher checks J <= JC), one staging round and each head's state transient (few
// registers: the sliding coop kernel's count stays at its main loop's); true: any n, all 16 heads' states in registers
template <int JC, bool MULTI>
__device__ __forceinline__ void fused_combine(const AttnArgs& p, int64_t tok, int h, int n, uint8_t* smem) {
  constexpr int D = 128, HPG = 16;
  const int d = threadIdx.x;  // (128 threads = D)
  float* so = reinterpret_cast<float*>(smem);        // [HPG][JC][D]
  float* sml = so + HPG * JC * D;                    // [HPG][JC][2]
  if constexpr (!MULTI) {
    const int q4 = n * D / 4;
    for (int i = d; i < HPG * q4; i += D) {
      const int hd = i / q4, r = i - hd * q4;
      const int64_t src = (tok * p.nh + attn_row_head(hd, HPG, h)) * p.J * D;
      reinterpret_cast<float4*>(so + hd * JC * D)[r] = __ldcg(reinterpret_cast<const float4*>(p.part_o + src) + r);
    }
    for (int i = d; i < HPG * n; i += D) {
      const int hd = i / n, jj = i - hd * n;
      const int64_t src = ((tok * p.nh + attn_row_head(hd, HPG, h)) * p.J + jj) * 2;
      sml[(hd * JC + jj) * 2] = __ldcg(p.part_ml + src);
      sml[(hd * JC + jj) * 2 + 1] = __ldcg(p.part_ml + src + 1);
    }
    __syncthreads();
#pragma unroll 1
    for (int hd = 0; hd < HPG; ++hd) {
      float m = -INFINITY, l = 0.f, o = 0.f;
      for (int jj = 0; jj < n; ++jj) {
        float a, b;
        fold_ml(m, l, sml[(hd * JC + jj) * 2], sml[(hd * JC + jj) * 2 + 1], a, b);
        o = __fadd_rn(__fmul_rn(o, a), __fmul_rn(so[(hd * JC + jj) * D + d], b));
      }
      float v = __fdiv_rn(o, l);
      const int64_t oi = (tok * p.nh + attn_row_head(hd, HPG, h)) * D + d;
      if (p.gate != nullptr) {
        float gt = __bfloat162float(p.gate[oi]);
        v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
      }
      p.out[oi] = __float2bfloat16_rn(v);
    }
    return;
  }
  float m[HPG], l[HPG], o[HPG];
#pragma unroll
  for (int hd = 0; hd < HPG; ++hd) m[hd] = -INFINITY, l[hd] = 0.f, o[hd] = 0.f;
  for (int j0 = 0; j0 < n; j0 += JC) {
    const int jn = min(JC, n - j0), q4 = jn * D / 4;  // float4s per head
    for (int i = d; i < HPG * q4; i += D) {
      const int hd = i / q4, r = i - hd * q4;
      const int64_t src = ((tok * p.nh + attn_row_head(hd, HPG, h)) * p.J + j0) * D;
      reinterpret_cast<float4*>(so + hd * JC * D)[r] = __ldcg(reinterpret_cast<const float4*>(p.part_o + src) + r);
    }
    for (int i = d; i < HPG * jn; i += D) {
      const int hd = i / jn, jj = i - hd * jn;
      const int64_t src = ((tok * p.nh + attn_row_head(hd, HPG, h)) * p.J + j0 + jj) * 2;
      sml[(hd * JC + jj) * 2] = __ldcg(p.part_ml + src);
      sml[(hd * JC + jj) * 2 + 1] = __ldcg(p.part_ml + src + 1);
    }
    __syncthreads();
#pragma unroll
    for (int hd = 0; hd < HPG; ++hd)
      for (int jj = 0; jj < jn; ++jj) {
        float a, b;
        fold_ml(m[hd], l[hd], sml[(hd * JC + jj) * 2], sml[(hd * JC + jj) * 2 + 1], a, b);
        o[hd] = __fadd_rn(__fmul_rn(o[hd], a), __fmul_rn(so[(hd * JC + jj) * D + d], b));
      }
    __syncthreads();
  }
#pragma unroll
  for (int hd = 0; hd < HPG; ++hd) {
    float v = __fdiv_rn(o[hd], l[hd]);
    const int64_t oi = (tok * p.nh + attn_row_head(hd, HPG, h)) * D + d;
    if (p.gate != nullptr) {
      float gt = __bfloat162float(p.gate[oi]);
      v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
    }
    p.out[oi] = __float2bfloat16_rn(v);
  }
}

// the end of a coop / coop2 CTA: its group partial (rows g, g + 8; this warp's columns), or with p.fcomb the row's
// output (above). smem: >= JC (16 D + 32) floats the kernel is done with.
template <int JC, bool MULTI>
__device__ __forceinline__ void coop_finish(const AttnArgs& p, int4 c, const KeyRange& kr, int h, const float (&go)[4][4],
                                            const float (&gm)[2], const float (&gl)[2], uint8_t* smem) {
  constexpr int D = 128, HPG = 16;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int n = min(int(group_of(kr.last, p.G) - group_of(kr.first, p.G)) + 1, p.J);
  if (p.fcomb && n == 1) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int64_t ob = (int64_t(c.x) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
      float m = -INFINITY, l = 0.f, a, b;
      fold_ml(m, l, gm[hh], gl[hh], a, b);
#pragma unroll
      for (int x = 0; x < 4; ++x)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int64_t oi = ob + 8 * (4 * warp + x) + 2 * t + e;
          float v = __fdiv_rn(__fadd_rn(__fmul_rn(0.f, a), __fmul_rn(go[x][2 * hh + e], b)), l);
          if (p.gate != nullptr) {
            float gt = __bfloat162float(p.gate[oi]);
            v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
          }
          p.out[oi] = __float2bfloat16_rn(v);
        }
    }
    return;
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = g + 8 * hh;
    const int64_t slot = (int64_t(c.x) * p.nh + attn_row_head(r, HPG, h)) * p.J + blockIdx.z;
#pragma unroll
    for (int x = 0; x < 4; ++x)
      *reinterpret_cast<float2*>(p.part_o + slot * D + 8 * (4 * warp + x) + 2 * t) =
          make_float2(go[x][2 * hh], go[x][2 * hh + 1]);
    if (warp == 0 && t == 0) {
      p.part_ml[slot * 2] = gm[hh];
      p.part_ml[slot * 2 + 1] = gl[hh];
    }
  }
  if (!p.fcomb) return;
  __shared__ int last;
  __threadfence();  // this CTA's partial is visible device-wide before it counts itself
  __syncthreads();  // (also: every warp is done with the K / V buffers fused_combine stages into)
  const int64_t ci = int64_t(c.x) * p.nkv + h;
  if (tid == 0) {
    const int prev = atomicAdd(&g_comb_cnt[ci], 1);
    last = prev == n - 1;
    if (last) g_comb_cnt[ci] = 0;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  fused_combine<JC, MULTI>(p, c.x, h, n, smem);
}

// TREE (tree spec): the instantiation that applies p.tmask (index.h tree_key); the plain one compiles without the
// remap (window A after round 4: carrying it cost every W = 1 decode step 192 -> 243 registers in coop<pages>, and
// with them the o / gate|up GEMMs' PDL co-residency, +0.7 ms a step at short context)
// decode r5: registers pinned near round 4's counts (ptxas went 181 -> 234 for the ring kernel when the unchanged
// partial stores merely moved into coop_finish; the count decides which GEMM CTAs stay co-resident under PDL)
constexpr int coop_maxreg(int ks, bool tree) { return ks == KS_RING ? 192 : tree ? 224 : 200; }
template <int KS, bool TREE = false>
__global__ void __maxnreg__(coop_maxreg(KS, TREE)) attn_coop_kernel(AttnArgs p) {
  constexpr int D = 128, HPG = 16, NST = CoopSmem<KS>::ST;
  extern __shared__ __align__(16) uint8_t smem[];
  float* red = reinterpret_cast<float*>(smem + CoopSmem<KS>::RED);
  int32_t* ptab = reinterpret_cast<int32_t*>(smem + CoopSmem<KS>::PT);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, mr = lane & 7;
  const int h = blockIdx.y;
  if (p.early == 2) pdl_launch();
  pdl_wait();
  if (p.early == 1) pdl_launch();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM_GQA, KS>(p, c);
  const int64_t jg = group_of(kr.first, p.G) + blockIdx.z;
  if (jg > group_of(kr.last, p.G) || coop_skip(p, kr)) return;
  // this CTA's sub-chunks: the consecutive 64-aligned positions [cs, ce] (positions < 2^31)
  const int first = int(kr.first), last = int(kr.last);
  const int cs = int(max(jg * p.G * int64_t(SPLIT), kr.first & ~int64_t(ATT_KC - 1)));
  const int ce = int(min(kr.last, (jg + 1) * p.G * int64_t(SPLIT) - 1));
  const int n = (ce - cs) / ATT_KC + 1;
  const int qpos = p.pos[c.x];
  const int rs = p.row_slot[c.x];
  // tree spec: keys from the anchor on come from the row's path (index.h tree_key); tm == 0 reads keys in place
  const uint64_t tm = TREE && p.tmask != nullptr ? uint64_t(p.tmask[c.x]) : 0ull;
  const int tanchor = TREE && tm ? qpos - (__popcll(tm) - 1) : 0x7fffffff;
  // ---- loads: per-thread constants first (no global reads inside the pipeline but the data itself)
  const int pg0 = cs / PAGE;
  const uint8_t *kpage = nullptr, *vpage = nullptr, *kspage = nullptr, *vspage = nullptr;
  const __nv_bfloat16* rbase = nullptr;
  int64_t rstride = 0;
  if constexpr (KS == KS_PAGES) {
    const int32_t* trow = p.tbl + tbl_row(rs, h) * p.tbl_stride;
    for (int i = tid; i <= ce / PAGE - pg0; i += ATT_WARPS * 32) ptab[i] = trow[pg0 + i];
    __syncthreads();
    kpage = p.pk; vpage = p.pv; kspage = p.pks; vspage = p.pvs;
  } else {
    rstride = int64_t(p.SW) * 2 * p.nkv * D;  // elements per ring slot
    rbase = p.ring + int64_t(rs) * p.R * rstride + int64_t(p.layer) * 2 * p.nkv * D + int64_t(h) * D;
  }
  auto issue = [&](int it) {
    const int kp0 = cs + it * ATT_KC;
    if constexpr (KS == KS_PAGES) {
      uint8_t* raw = smem + (it % NST) * COOP_RAWB;
      const int64_t slot0 = int64_t(ptab[kp0 / PAGE - pg0]) * PAGE + (kp0 % PAGE);  // a sub-chunk sits in one page
#pragma unroll
      for (int u = 0; u < 4; ++u) {  // 64 keys x 2 (K, V) x 4 chunks of 16 B
        const int i = tid + u * ATT_WARPS * 32, kv = i >> 8, key = (i >> 2) & 63, ch = i & 3;
        const int kp = kp0 + key;
        const bool ok = kp >= first && kp <= last;
        const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(p.tbl + tbl_row(rs, h) * p.tbl_stride, tree_key(kp, qpos, tm))
                                         : slot0 + key;
        const int64_t base = kv_row(sl, p.Gl, p.glayer, p.lmaj) * p.nkv + h;
        cp_async16_z(raw + kv * 4096 + key * 64 + ch * 16, (kv ? vpage : kpage) + (ok ? base * 64 + ch * 16 : 0), ok);
      }
      {  // scales: 64 keys x 2 x 8 B
        const int kv = tid >> 6, key = tid & 63, kp = kp0 + key;
        const bool ok = kp >= first && kp <= last;
        const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(p.tbl + tbl_row(rs, h) * p.tbl_stride, tree_key(kp, qpos, tm))
                                         : slot0 + key;
        const int64_t base = kv_row(sl, p.Gl, p.glayer, p.lmaj) * p.nkv + h;
        cp_async8_z(raw + 8192 + kv * 512 + key * 8, (kv ? vspage : kspage) + (ok ? base * 8 : 0), ok);
      }
    } else {
      uint8_t* sk = smem + (it % NST) * COOP_KVB;
      int slot0 = kp0 % p.R;
#pragma unroll
      for (int u = 0; u < 16; ++u) {  // 64 keys x 2 x 16 chunks of 16 B (issue_kv_async's thread mapping)
        const int i = tid + u * ATT_WARPS * 32, kv = i >> 10, key = (i >> 4) & 63, ch = i & 15;
        const int kp = kp0 + key;
        const bool ok = kp >= first && kp <= last;
        int slot = slot0 + key;
        slot = slot >= p.R ? slot - p.R : slot;
        if (TREE && ok && kp >= tanchor) slot = int(ring_slot(tree_key(kp, qpos, tm), p.R));
        const __nv_bfloat16* src = ok ? rbase + slot * rstride + int64_t(kv) * p.nkv * D + ch * 8 : p.ring;
        cp_async16_z(sk + kv * ATT_KC * 256 + swz(key, ch), src, ok);
      }
    }
  };
  // ---- the row's q fragments (rows g, g + 8 = heads 16 h + g, 16 h + g + 8 of token c.x)
  uint32_t qa[D / 16][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const __nv_bfloat16* qrow = p.q + (int64_t(c.x) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      qa[kk][hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * t);
      qa[kk][2 + hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * t);
    }
  }
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) {
    if (s < n) issue(s);
    cp_async_commit();
  }
  float sm_[2] = {-INFINITY, -INFINITY}, sl_[2] = {0.f, 0.f}, so[4][4];   // split state (o: own columns)
  float gm[2] = {-INFINITY, -INFINITY}, gl[2] = {0.f, 0.f}, go[4][4];      // group state
#pragma unroll
  for (int a = 0; a < 4; ++a) go[a][0] = go[a][1] = go[a][2] = go[a][3] = so[a][0] = so[a][1] = so[a][2] = so[a][3] = 0.f;
  for (int it = 0; it < n; ++it) {
    const int kp0 = cs + it * ATT_KC;
    cp_async_wait<NST - 2>();
    __syncthreads();  // sub-chunk it landed; every warp is past sub-chunk it - 1 (its buffers are free)
    if (it + NST - 1 < n) issue(it + NST - 1);
    cp_async_commit();
    uint8_t* sk;
    if constexpr (KS == KS_PAGES) {
      sk = smem + CoopSmem<KS>::KV;
      const uint8_t* raw = smem + (it % NST) * COOP_RAWB;
      const int key = tid >> 1, hf = tid & 1, kp = kp0 + key;
      PageFrag f;
      f.ok = kp >= first && kp <= last;
      f.kc[0] = *reinterpret_cast<const uint4*>(raw + key * 64 + hf * 32);
      f.kc[1] = *reinterpret_cast<const uint4*>(raw + key * 64 + hf * 32 + 16);
      f.vc[0] = *reinterpret_cast<const uint4*>(raw + 4096 + key * 64 + hf * 32);
      f.vc[1] = *reinterpret_cast<const uint4*>(raw + 4096 + key * 64 + hf * 32 + 16);
      f.ksc = *reinterpret_cast<const uint32_t*>(raw + 8192 + key * 8 + hf * 4);
      f.vsc = *reinterpret_cast<const uint32_t*>(raw + 8704 + key * 8 + hf * 4);
      store_pages(f, sk, sk + ATT_KC * 256);
      __syncthreads();
    } else {
      sk = smem + (it % NST) * COOP_KVB;
    }
    const uint8_t* sv = sk + ATT_KC * 256;
    if (it == 0 || kp0 % SPLIT == 0) {  // split start: reset_state
      sm_[0] = sm_[1] = -INFINITY;
      sl_[0] = sl_[1] = 0.f;
#pragma unroll
      for (int a = 0; a < 4; ++a) so[a][0] = so[a][1] = so[a][2] = so[a][3] = 0.f;
    }
    // QK^T for this warp's n-tiles 2w, 2w + 1 (attend_chunk np = w)
    float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, sk + swz(16 * warp + (mi >> 1) * 8 + mr, 2 * kk + (mi & 1)));
      mma_bf16(sc[0], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_bf16(sc[1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
    float cmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kp = kp0 + 8 * (2 * warp + a) + 2 * t + (i & 1);
        const bool vis = kp >= first && kp <= last && visible(qpos, kp, p.window);
        const float v = vis ? __fmul_rn(sc[a][i], p.scale) : -INFINITY;
        sc[a][i] = v;
        cmax[i >> 1] = fmaxf(cmax[i >> 1], v);
      }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      cmax[hh] = fmaxf(cmax[hh], __shfl_xor_sync(0xffffffffu, cmax[hh], 1));
      cmax[hh] = fmaxf(cmax[hh], __shfl_xor_sync(0xffffffffu, cmax[hh], 2));
    }
    if (t == 0) {
      red[warp * 16 + g] = cmax[0];
      red[warp * 16 + g + 8] = cmax[1];
    }
    __syncthreads();  // every warp's max is in; every warp is done reading K (p reuses its space)
    float mnew[2], alpha[2];
    bool live[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = g + 8 * hh;
      const float cm = fmaxf(fmaxf(fmaxf(red[r], red[16 + r]), red[32 + r]), red[48 + r]);
      mnew[hh] = fmaxf(sm_[hh], cm);
      live[hh] = mnew[hh] != -INFINITY;
      alpha[hh] = sm_[hh] == -INFINITY ? 0.f : expf(sm_[hh] - mnew[hh]);
    }
    float* pf = reinterpret_cast<float*>(sk);  // fp32 p [16 rows][COOP_PST]
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float2 v;
        v.x = (live[hh] && sc[a][2 * hh] != -INFINITY) ? expf(sc[a][2 * hh] - mnew[hh]) : 0.f;
        v.y = (live[hh] && sc[a][2 * hh + 1] != -INFINITY) ? expf(sc[a][2 * hh + 1] - mnew[hh]) : 0.f;
        *reinterpret_cast<float2*>(pf + (g + 8 * hh) * COOP_PST + 8 * (2 * warp + a) + 2 * t) = v;
      }
    __syncthreads();  // every key's p is in
    float psum[2] = {0.f, 0.f};
    uint32_t pa[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float2 lo = *reinterpret_cast<const float2*>(pf + g * COOP_PST + 8 * nt + 2 * t);
      const float2 hi = *reinterpret_cast<const float2*>(pf + (g + 8) * COOP_PST + 8 * nt + 2 * t);
      const float pv[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
      for (int i = 0; i < 4; ++i) psum[i >> 1] = __fadd_rn(psum[i >> 1], pv[i]);
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(pv[0], pv[1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(pv[2], pv[3]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 1));
      psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 2));
      if (live[hh]) {
        sl_[hh] = __fadd_rn(__fmul_rn(sl_[hh], alpha[hh]), psum[hh]);
        sm_[hh] = mnew[hh];
      }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (live[i >> 1]) so[a][i] = __fmul_rn(so[a][i], alpha[i >> 1]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int a = 0; a < 4; a += 2) {
        uint32_t r[4];
        ldmatrix_x4_trans(r, sv + swz(16 * kk + (mi & 1) * 8 + mr, 4 * warp + a + (mi >> 1)));
        mma_bf16(so[a], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[0], r[1]);
        mma_bf16(so[a + 1], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[2], r[3]);
      }
    if (kp0 + ATT_KC > ce || (kp0 + ATT_KC) % SPLIT == 0) {  // split end: fold_into_smem(group, split)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float a, b;
        fold_ml(gm[hh], gl[hh], sm_[hh], sl_[hh], a, b);
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            go[x][2 * hh + e] = __fadd_rn(__fmul_rn(go[x][2 * hh + e], a), __fmul_rn(so[x][2 * hh + e], b));
      }
    }
  }
  cp_async_wait<0>();
  coop_finish<8, KS == KS_PAGES>(p, c, kr, h, go, gm, gl, smem);  // (K / V stages: >= 66.5 KB for 8 groups)
  if (!p.early) pdl_launch();
}

// ------------------------------------------------------------------ perf round 2: prefill attention on 8 warps
// attn_kernel in direct mode (prefill chunks, eager rows; QM_GQA, 16 heads per KV head) ran one 4-warp CTA per SM
// (99 KB of smem: K / V + group and row states): one warp per SM sub-partition, so every MMA -> softmax -> MMA
// dependency, every barrier and the NVFP4 dequant sat in the open (~74 TFLOPS at 128k, a third of the bf16 MMA
// rate). Here a CTA has 8 warps = 8 tokens: the row state moves to a global workspace (row_ws, touched once per
// 4,096 keys, L2-resident), which leaves room for 8 group states next to the K / V sub-chunk. Each K / V sub-chunk
// now feeds 128 query rows (half the dequant and loads per row), two warps share each sub-partition, and fully
// visible sub-chunks skip the per-key mask (attend_chunk<FULL>). Every warp runs attn_kernel's sequence for its
// token: the same attend_chunk / fold_into_smem / fold_smem_smem calls in the same order (the fold helpers take
// generic pointers), so outputs equal attn_kernel's bit for bit (matrix: v2 == v1, chunked == whole, == decode).
constexpr int PF_WARPS = 8;
template <int D>
struct PfSmem {
  static constexpr int KV = 2 * ATT_KC * 256;
  static constexpr int BYTES = KV + PF_WARPS * 16 * (D + 2) * 4;
};
static_assert(PfSmem<128>::BYTES == attn_prefill_smem(), "smem.h attn_prefill_smem");

// fetch_pages / store_pages for 256 threads: thread -> (key tid / 4, quarter tid % 4 = 32 elements, 2 scale bytes)
// (positions < 2^31 as int: fewer live registers than attn_kernel's int64 key range)
struct PageFragQ {
  uint4 kc, vc;
  uint32_t sc;  // K scale bytes (low 16 bits), V (high 16)
  bool ok;
};

__device__ __forceinline__ void fetch_pages_q(const AttnArgs& p, const int32_t* trow, int h, int kp0, int first,
                                              int last, PageFragQ& f) {
  const int tid = threadIdx.x, key = tid >> 2, qt = tid & 3;
  const int kp = kp0 + key;
  f.ok = kp >= first && kp <= last;
  if (f.ok) {
    int64_t slot = page_slot(trow, kp);
    int64_t base = kv_row(slot, p.Gl, p.glayer, p.lmaj) * p.nkv + h;
    f.kc = *reinterpret_cast<const uint4*>(p.pk + base * 64 + qt * 16);
    f.vc = *reinterpret_cast<const uint4*>(p.pv + base * 64 + qt * 16);
    f.sc = uint32_t(*reinterpret_cast<const uint16_t*>(p.pks + base * 8 + qt * 2)) |
           uint32_t(*reinterpret_cast<const uint16_t*>(p.pvs + base * 8 + qt * 2)) << 16;
  }
}

__device__ __forceinline__ void store_pages_q(const PageFragQ& f, uint8_t* sk, uint8_t* sv) {
  const int tid = threadIdx.x, key = tid >> 2, qt = tid & 3;
  store_blocks<2>(&f.kc.x, f.sc & 0xffffu, f.ok, sk, key, qt * 4);
  store_blocks<2>(&f.vc.x, f.sc >> 16, f.ok, sv, key, qt * 4);
}

// grid (ncta, nkv); direct mode (out = o / l, gated). KS_PAGES: global layers; KS_RING: sliding (+ scratch).
// DEC (spec perf, "attn_verify"; KS_PAGES): decode mode for the verify rows of one request at long context, grid
// (ncta / 8, nkv, J): CTA e takes CTA entries [8 e, 8 e + 8) of the per-row table when mma_owns (one request, context
// >= vsel); its 8 warps = 8 tokens share every K / V sub-chunk of key group J0 + blockIdx.z, and each warp writes its
// group state to part_o / part_ml exactly as attn_kernel's decode mode does (attn_combine folds them). Per warp the
// same attend_chunk / fold_into_smem sequence as attn_kernel over the request's key range (sub-chunks past a row's
// position are masked: no-ops bit for bit), so a verify row's partials equal the coop kernel's for that row alone
// (verify == single; matrix: "attn_verify == verify rows").
// PF (cold prefill r3, KS_RING, MG_ATTN_RING_PF): the sliding layers' bf16 K / V came in with plain loads (load_kv:
// global -> registers -> smem between two barriers, nothing in flight while the tensor pipe ran; ~80 TFLOPS). With
// PF they stream by cp.async with no extra smem: V of sub-chunk n lands under its QK^T, K of n + 1 under its softmax
// and P V (K and V each have one buffer; the two barriers per sub-chunk hand each over). Same bytes in the same
// slots, same per-warp calls (attend_chunk = qk16 + softmax_pv16), so outputs equal PF = false bit for bit.
// PROF (MG_ATTN_PROF, with PF): phases 0 wait K + barrier, 1 V issue, 2 QK^T, 3 wait V + barrier, 4 K issue,
// 5 softmax + P V, 6 folds / prologue / epilogue
template <int KS, bool DEC = false, bool PF = false, bool PROF = false>
__global__ void __launch_bounds__(PF_WARPS * 32, 1) attn_prefill_kernel(AttnArgs p) {
  constexpr int D = 128, HPG = 16;
  static_assert(!PROF || PF, "PROF: the PF kernel");
  Prof<PROF> pr;
  pr.start();
  uint32_t nsub = 0;
  static_assert(!DEC || KS == KS_PAGES, "attn_verify: global layers");
  static_assert(!PF || (KS == KS_RING && !DEC), "PF: sliding layers, direct mode");
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sk = smem;
  uint8_t* sv = smem + ATT_KC * 256;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.y;
  float* my_grp = st_o<D>(reinterpret_cast<float*>(smem + PfSmem<D>::KV), warp);
  pdl_wait();
  int4 c;
  KeyRange kr;
  if constexpr (DEC) {
    if (!mma_owns(p, blockIdx.x * 8)) return;  // (after the PDL wait: the kernel after still waits for the one before)
    const int4 a = p.cta[blockIdx.x * 8], b = p.cta[blockIdx.x * 8 + 7];
    c = make_int4(a.x, b.y, a.z, a.w);
    int lo = p.pos[c.x], hi = lo;
    for (int r = c.x + 1; r < c.y; ++r) {  // (padding rows sit at position 0: the range spans every row's keys)
      lo = min(lo, int(p.pos[r]));
      hi = max(hi, int(p.pos[r]));
    }
    kr.first = first_key(lo, p.window);
    kr.last = hi;
  } else {
    c = p.cta[blockIdx.x];
    kr = cta_keys<D, QM_GQA, KS>(p, c);
  }
  const int first = int(kr.first), last = int(kr.last), win = p.window;
  int ps0 = 0;  // (PF: kv_src's per-CTA values, hoisted)
  int64_t rrow = 0;
  if constexpr (PF) {
    ps0 = p.pos[c.z];
    rrow = int64_t(p.row_slot[c.x]) * p.R;
  }
  const int32_t* trow = KS == KS_PAGES ? p.tbl + tbl_row(p.row_slot[c.x], h) * p.tbl_stride : nullptr;
  auto vis_k = [&](int q, int k) { return k <= q && (win <= 0 || q - k < win); };  // index.h visible()
  int jg0 = int(group_of(first, p.G)), jg1 = int(group_of(last, p.G));
  if constexpr (DEC) {
    jg0 += blockIdx.z;
    if (jg0 > jg1) return;
    jg1 = jg0;
  }
  const int nrows = c.y - c.x;
  for (int r0 = 0; r0 < nrows; r0 += PF_WARPS) {
    const int tk = min(r0 + warp, nrows - 1);  // this warp's token (a warp without one still loads K / V)
    const bool has = r0 + warp < nrows;
    const int qpos = p.pos[c.x + tk];
    uint32_t qa[D / 16][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const __nv_bfloat16* qrow = p.q + (int64_t(c.x + tk) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk) {
        qa[kk][hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * t);
        qa[kk][2 + hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * t);
      }
    }
    // PF (sliding, G = 1; cold prefill r6): the row state lives in this warp's smem state and the one-split group
    // state in registers (fold_into_reset), instead of a group state in smem folded into row_ws in global memory
    // every 512 keys (r5 profile: folds / prologue / epilogue 28% of the kernel). Same folds in the same order on
    // the same values, so the same bits.
    float* my_glob = DEC ? nullptr : PF ? my_grp : p.row_ws + ((int64_t(c.x) + tk) * p.nkv + h) * (16 * (D + 2));
    if (has && !DEC) reset_smem_state<D>(my_glob);
    WarpState<D> st;
    PageFragQ f;
    const int cs = max(jg0 * p.G * SPLIT, first & ~(ATT_KC - 1));
    const int ce = min(last, (jg1 + 1) * p.G * SPLIT - 1);
    if constexpr (KS == KS_PAGES) fetch_pages_q(p, trow, h, cs, first, last, f);
    if constexpr (PF) {  // K of the first sub-chunk (sk is free: every warp passed the last sub-chunk's 2nd barrier)
      if (r0) __syncthreads();
      issue_ring1_async<PF_WARPS * 32>(p, c.z, h, cs, first, last, 0, sk, ps0, rrow);
      cp_async_commit();
    }
    for (int jg = jg0; jg <= jg1; ++jg) {
      if (!PF) reset_smem_state<D>(my_grp);
      const int sp0 = jg * p.G, sp1 = sp0 + p.G - 1;
      for (int sp = max(sp0, first / SPLIT); sp <= min(sp1, last / SPLIT); ++sp) {
        reset_state<D>(st);
        const int cb0 = max(sp * SPLIT, first & ~(ATT_KC - 1));
        const int cb1 = min(sp * SPLIT + SPLIT - 1, last);
        for (int kp0 = cb0; kp0 <= cb1; kp0 += ATT_KC) {
          if constexpr (PF) {
            ++nsub;
            pr.lap(6);
            cp_async_wait<0>();
            __syncthreads();  // K landed; every warp is done with the previous V
            pr.lap(0);
            issue_ring1_async<PF_WARPS * 32>(p, c.z, h, kp0, first, last, 1, sv, ps0, rrow);
            cp_async_commit();
            pr.lap(1);
            float sc[8][4];
            if (has) qk16<D>(sc, qa, sk);
            pr.lap(2);
            cp_async_wait<0>();
            __syncthreads();  // V landed; every warp is done with K
            pr.lap(3);
            if (kp0 + ATT_KC <= ce) {
              issue_ring1_async<PF_WARPS * 32>(p, c.z, h, kp0 + ATT_KC, first, last, 0, sk, ps0, rrow);
              cp_async_commit();
            }
            pr.lap(4);
            if (has) {
              bool vis[8][2][2];
              const int kl = kp0 + ATT_KC - 1;
              if (kp0 >= first && kl <= last && vis_k(qpos, kl) && vis_k(qpos, kp0)) {
                softmax_pv16<D, true>(st, sc, sv, vis, p.scale);
              } else {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                  for (int e = 0; e < 2; ++e) {
                    const int kp = kp0 + 8 * nt + 2 * t + e;
                    vis[nt][e][0] = vis[nt][e][1] = kp >= first && kp <= last && vis_k(qpos, kp);
                  }
                softmax_pv16<D, false>(st, sc, sv, vis, p.scale);
              }
            }
            pr.lap(5);
            continue;
          }
          __syncthreads();  // previous sub-chunk fully consumed
          if constexpr (KS == KS_PAGES) {
            store_pages_q(f, sk, sv);
            __syncthreads();
            if (kp0 + ATT_KC <= ce) fetch_pages_q(p, trow, h, kp0 + ATT_KC, first, last, f);  // in flight
          } else {
            load_kv<D, QM_GQA, KS, PF_WARPS * 32>(p, c, h, kp0, kr, sk, sv);
            __syncthreads();
          }
          if (has) {
            bool vis[8][2][2];
            const int kl = kp0 + ATT_KC - 1;
            if (kp0 >= first && kl <= last && vis_k(qpos, kl) && vis_k(qpos, kp0)) {
              attend_chunk<D, true>(st, qa, sk, sv, vis, p.scale);
            } else {
#pragma unroll
              for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                  const int kp = kp0 + 8 * nt + 2 * t + e;
                  vis[nt][e][0] = vis[nt][e][1] = kp >= first && kp <= last && vis_k(qpos, kp);
                }
              attend_chunk<D, false>(st, qa, sk, sv, vis, p.scale);
            }
          }
        }
        if (has) {
          if constexpr (PF) {
            fold_into_reset<D>(st);              // the group state of this one split
            fold_into_smem<D>(my_glob, st);      // = fold_smem_smem(row, group)
          } else {
            fold_into_smem<D>(my_grp, st);
          }
        }
      }
      if constexpr (DEC) {
        if (has) {  // attn_kernel's decode-mode workspace write: this warp's rows, slot blockIdx.z
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int r = g + 8 * hh;
            const int64_t slot = ((int64_t(c.x) + tk) * p.nh + attn_row_head(r, HPG, h)) * p.J + blockIdx.z;
            for (int d = 2 * t; d < D; d += 8) {
              p.part_o[slot * D + d] = my_grp[r * D + d];
              p.part_o[slot * D + d + 1] = my_grp[r * D + d + 1];
            }
            if (t == 0) {
              p.part_ml[slot * 2] = my_grp[16 * D + r];
              p.part_ml[slot * 2 + 1] = my_grp[16 * D + 16 + r];
            }
          }
        }
      } else if (has && !PF) {
        fold_smem_smem<D>(my_glob, my_grp);
      }
    }
    if (has && !DEC) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = g + 8 * hh;
        const int64_t tok = int64_t(c.x) + tk, head = attn_row_head(r, HPG, h);
        out_row<D, false>(p, my_glob + r * D, my_glob[16 * D + 16 + r], (tok * p.nh + head) * D);
      }
    }
  }
  pr.lap(6);
  pr.flush(1, nsub);
  pdl_launch();
}

// ------------------------------------------------------------------- fp8 prefill attention (MG_ATTN_FP8 = 1 / 2)
// attn_prefill_kernel<KS_PAGES> with the MMAs in e4m3 (mma.m16n8k32, fp32 accumulate: twice the bf16 rate). Fixed
// power-of-two scales (kref.attn_prefill_fp8): Q8 = e4m3(q * 8), K8 = e4m3(k * 32) (QK8; else Q / K stay bf16),
// V8 = e4m3(v), P8 = e4m3(p * 256); the scores take scale / 256 and the output o / l / 256, all exact. A row's
// arithmetic never depends on the CTA's rows or key range, so chunked == whole holds bit for bit; decode == prefill
// does not (decode stays bf16). K / V are dequantized from the NVFP4 pages straight to e4m3: e2m1 -> f16 (hardware
// cvt), times the f16 scale (exact: <= 6 significant bits), one RTNE cvt (the only rounding beyond the pages'). P is
// packed from the QK^T accumulators with no shuffle (index.h f8_pv_key), V's B fragments come from ldmatrix.trans and
// two byte permutes (f8_vfrag), the P V accumulators use f8_o_col's column order (fold_into_smem<D, true>).
constexpr float F8_Q = 8.f, F8_K = 32.f, F8_P = 256.f;  // kref.Q8_SCALE / K8_SCALE / P8_SCALE (V: 1)
constexpr float F8_KF = 4.f;  // kref.K8F_SCALE (MG_ATTN_FP8X=7: QK^T accumulates in f16, kept < 65,504)
constexpr float KI8 = 10.5833330154418945f;  // kref.KI8_SCALE = fp32(127 / 12) (MG_ATTN_FP8X=8: K in s8, |k| <= 12)

// 16 e2m1 codes (2 words) x e4m3 scale byte sb (exact in f16, as blk8) -> 16 s8 of round(k x KI8), saturating
__device__ __forceinline__ uint4 blki8(const uint32_t* w, uint32_t sb) {
  const uint32_t s2 = f16x2_bcast(e4m3_to_f32(sb));
  uint32_t e[8];
  e2m1x8_to_f16x8(w[0], e);
  e2m1x8_to_f16x8(w[1], e + 4);
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = f16x2_mul(e[2 * i], s2), hi = f16x2_mul(e[2 * i + 1], s2);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    o[i] = f32_to_s8(a.x * KI8) | f32_to_s8(a.y * KI8) << 8 | f32_to_s8(b.x * KI8) << 16 | f32_to_s8(b.y * KI8) << 24;
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
template <bool QK8>
struct Pf8Smem {
  static constexpr int KB = ATT_KC * (QK8 ? 128 : 256);  // K sub-chunk: e4m3 (QK8) or bf16 rows
  static constexpr int KV = KB + ATT_KC * 128;           // + V e4m3
  static constexpr int BYTES = KV + PF_WARPS * 16 * (128 + 2) * 4;
};
static_assert(Pf8Smem<true>::BYTES == attn_prefill8_smem(true) && Pf8Smem<false>::BYTES == attn_prefill8_smem(false),
              "smem.h attn_prefill8_smem");

// one block of 16 e2m1 codes (2 words) with e4m3 scale byte sb, times mul (a power of two) -> 16 e4m3 bytes
__device__ __forceinline__ uint4 blk8(const uint32_t* w, uint32_t sb, float mul) {
  const uint32_t s2 = f16x2_bcast(e4m3_to_f32(sb) * mul);  // exact in f16
  uint32_t e0[4], e1[4];
  e2m1x8_to_f16x8(w[0], e0);
  e2m1x8_to_f16x8(w[1], e1);
  uint4 o;
  o.x = f16x2_to_e4m3x2(f16x2_mul(e0[0], s2)) | f16x2_to_e4m3x2(f16x2_mul(e0[1], s2)) << 16;
  o.y = f16x2_to_e4m3x2(f16x2_mul(e0[2], s2)) | f16x2_to_e4m3x2(f16x2_mul(e0[3], s2)) << 16;
  o.z = f16x2_to_e4m3x2(f16x2_mul(e1[0], s2)) | f16x2_to_e4m3x2(f16x2_mul(e1[1], s2)) << 16;
  o.w = f16x2_to_e4m3x2(f16x2_mul(e1[2], s2)) | f16x2_to_e4m3x2(f16x2_mul(e1[3], s2)) << 16;
  return o;
}

// NB blocks of 16 e2m1 codes (2 words each) with e4m3 scale byte b of sc, times mul -> e4m3 16-byte chunks chunk0 + b
// of key row `key` (zeros when !ok)
template <int NB>
__device__ __forceinline__ void store_blocks8(const uint32_t* w, uint32_t sc, float mul, bool ok, uint8_t* dst,
                                              int key, int chunk0) {
#pragma unroll
  for (int b = 0; b < NB; ++b)
    *reinterpret_cast<uint4*>(dst + swz8(key, chunk0 + b)) =
        ok ? blk8(w + 2 * b, (sc >> (8 * b)) & 255, mul) : make_uint4(0, 0, 0, 0);
}

template <bool QK8>
__device__ __forceinline__ void store_pages8(const PageFragQ& f, uint8_t* sk, uint8_t* sv) {
  const int tid = threadIdx.x, key = tid >> 2, qt = tid & 3;
  if constexpr (QK8) store_blocks8<2>(&f.kc.x, f.sc & 0xffffu, F8_K, f.ok, sk, key, qt * 2);
  else store_blocks<2>(&f.kc.x, f.sc & 0xffffu, f.ok, sk, key, qt * 4);
  store_blocks8<2>(&f.vc.x, f.sc >> 16, 1.f, f.ok, sv, key, qt * 2);
}

// QK^T of one 64-key sub-chunk in e4m3 (sc zeroed here, then accumulated over the 4 k32 steps)
__device__ __forceinline__ void qk8(float (&sc)[8][4], const uint32_t (&qa)[4][4], const uint8_t* sk) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
  for (int np = 0; np < 4; ++np)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, sk + swz8(f8_k_key(np, lane), f8_k_chunk(kk, lane)));
      mma_e4m3(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_e4m3(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
}

// the rest of attend_chunk8 on the raw scores sc: scale, mask, online softmax, P = e4m3(p * 256) into pa (the A
// operand of P V's 2 k32 steps, f8_pv_key order), o rescaled; pv8 then runs P V in e4m3
// SKIP (cold prefill r3): no o rescale when every live row's alpha is 1 (max unchanged: o x 1 == o, exact)
// LEAN (cold prefill r8, MG_ATTN_FP8X=9): on a fully visible sub-chunk every score is finite (|raw| <= 128 x 448^2 in
// fp32), so mnew is finite and every row live: the live selects are identities and go (~100 FSEL a sub-chunk), and
// s.m - mnew is already -inf for a row with nothing yet. Same values for finite Q / K (NaN inputs: NaN rows either way).
// FRESH (cold prefill r8, DEFER): the sub-chunk opens a split, so the state is the reset one (o +0, m -inf, l 0): run
// on m -inf / l 0, leave s untouched (its o / m / l still await the previous split's fold) and return m / l in fml
// (m 0, 1, l 2, 3); the o rescale of a reset state is +0 x alpha = +0, so the caller's reset o matches it.
template <bool FULL, bool SKIP = false, bool LEAN = false, bool FRESH = false>
__device__ __forceinline__ void softmax8(WarpState<128>& s, float (&sc)[8][4], uint32_t (&pa)[2][4],
                                         const bool (&vis)[8][2][2], float scale, float* fml = nullptr) {
  constexpr int D = 128;
  constexpr bool LF = LEAN && FULL;
  float fm0[2] = {-INFINITY, -INFINITY}, fl0[2] = {0.f, 0.f};
  float* sm = FRESH ? fm0 : s.m;
  float* sl = FRESH ? fl0 : s.l;
  float cmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = (FULL || vis[nt][i & 1][i >> 1]) ? __fmul_rn(sc[nt][i], scale) : -INFINITY;
      sc[nt][i] = v;
      cmax[i >> 1] = fmaxf(cmax[i >> 1], v);
    }
  float alpha[2], mnew[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    cmax[h] = fmaxf(cmax[h], __shfl_xor_sync(0xffffffffu, cmax[h], 1));
    cmax[h] = fmaxf(cmax[h], __shfl_xor_sync(0xffffffffu, cmax[h], 2));
    mnew[h] = fmaxf(sm[h], cmax[h]);
    live[h] = LF || mnew[h] != -INFINITY;
    // branch-free: expf(-inf) == +0 exactly (the select keeps -inf - -inf = NaN out), so these equal the guarded
    // forms "s.m == -inf ? 0 : expf(s.m - mnew)" / "live && sc != -inf ? expf(sc - mnew) : 0" bit for bit, but
    // ptxas no longer wraps every expf in its own branch (cold prefill r2: 34 serialized expf chains a sub-chunk)
    alpha[h] = expf(LF ? sm[h] - mnew[h] : sm[h] == -INFINITY ? -INFINITY : sm[h] - mnew[h]);
  }
  float psum[2] = {0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 2; ++k) pa[k][0] = pa[k][1] = pa[k][2] = pa[k][3] = 0;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    float pv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = i >> 1;
      pv[i] = expf(live[h] ? sc[nt][i] - mnew[h] : -INFINITY);
      psum[h] = __fadd_rn(psum[h], pv[i]);
    }
    const int sh = 16 * (nt & 1);
    pa[nt >> 2][(nt & 2) + 0] |= f32x2_to_e4m3x2(__fmul_rn(pv[0], F8_P), __fmul_rn(pv[1], F8_P)) << sh;
    pa[nt >> 2][(nt & 2) + 1] |= f32x2_to_e4m3x2(__fmul_rn(pv[2], F8_P), __fmul_rn(pv[3], F8_P)) << sh;
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    psum[h] = __fadd_rn(psum[h], __shfl_xor_sync(0xffffffffu, psum[h], 1));
    psum[h] = __fadd_rn(psum[h], __shfl_xor_sync(0xffffffffu, psum[h], 2));
    if (live[h]) {
      sl[h] = __fadd_rn(__fmul_rn(sl[h], alpha[h]), psum[h]);
      sm[h] = mnew[h];
    }
  }
  if constexpr (FRESH) {
    fml[0] = sm[0], fml[1] = sm[1], fml[2] = sl[0], fml[3] = sl[1];
    return;
  }
  if (SKIP && __all_sync(0xffffffffu, (!live[0] || alpha[0] == 1.f) && (!live[1] || alpha[1] == 1.f))) return;
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (live[i >> 1]) s.o[nd][i] = __fmul_rn(s.o[nd][i], alpha[i >> 1]);
}

// cold prefill r8 (FP8X 9 / 10): P V on a V sub-chunk stored transposed (kv8_fill_kernel VT, index.h f8_vt_off): one
// non-trans ldmatrix gives the registers pv8 builds with ldmatrix.trans + 4 byte permutes (host_test test_f8_vt), the
// same MMAs on the same accumulators in the same order: same bits, 64 fewer PRMT a turn
__device__ __forceinline__ void pv8t(WarpState<128>& s, const uint32_t (&pa)[2][4], const uint8_t* sv) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int kk2 = 0; kk2 < 2; ++kk2)
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      uint32_t r[4];
      ldmatrix_x4(r, sv + f8_vt_row(kk2, c, lane));
      mma_e4m3(s.o[2 * c], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], r[0], r[1]);
      mma_e4m3(s.o[2 * c + 1], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], r[2], r[3]);
    }
}

// cold prefill r9 (FP8X=13, kref fast_pv): pv8t's MMAs with f16 accumulators from 0 (GeForce's full rate: the fp32
// accumulate P V ran at half), one sub-chunk's partial; add_part folds it into the fp32 o x 2^u (softmax8f PVH's u
// keeps |part| <= 30,464 for any V8)
__device__ __forceinline__ void pv8th(uint32_t (&part)[16][2], const uint32_t (&pa)[2][4], const uint8_t* sv) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nd = 0; nd < 16; ++nd) part[nd][0] = part[nd][1] = 0u;
#pragma unroll
  for (int kk2 = 0; kk2 < 2; ++kk2)
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      uint32_t r[4];
      ldmatrix_x4(r, sv + f8_vt_row(kk2, c, lane));
      mma_e4m3_f16(part[2 * c], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], r[0], r[1]);
      mma_e4m3_f16(part[2 * c + 1], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], r[2], r[3]);
    }
}
// o += f32(part) x back (f16 C layout: reg h = row g + 8 h, cols 2t, 2t + 1, as o[nd][2 h], [2 h + 1]); the product
// is exact (a power of two), so the fma is the one rounding of the add
__device__ __forceinline__ void add_part(WarpState<128>& s, const uint32_t (&part)[16][2], const float (&back)[2]) {
#pragma unroll
  for (int nd = 0; nd < 16; ++nd)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&part[nd][h]));
      s.o[nd][2 * h] = fmaf(f.x, back[h], s.o[nd][2 * h]);
      s.o[nd][2 * h + 1] = fmaf(f.y, back[h], s.o[nd][2 * h + 1]);
    }
}

__device__ __forceinline__ void pv8(WarpState<128>& s, const uint32_t (&pa)[2][4], const uint8_t* sv) {
  constexpr int D = 128;
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int kk2 = 0; kk2 < 2; ++kk2)
#pragma unroll
    for (int c = 0; c < D / 16; ++c) {
      uint32_t r[4], e0, o0, e1, o1;
      ldmatrix_x4_trans(r, sv + swz8(f8_v_key(kk2, lane), c));
      f8_vfrag(r[0], r[1], e0, o0);
      f8_vfrag(r[2], r[3], e1, o1);
      mma_e4m3(s.o[2 * c], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], e0, e1);
      mma_e4m3(s.o[2 * c + 1], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], o0, o1);
    }
}

// cold prefill r3: a ping-pong turn's QK^T (sub-chunk i) and P V (i - 1) interleaved, k-step by k-step. qk8 runs
// each score tile's 4-deep accumulate chain back to back (2 independent MMAs between dependent ones; with one warp
// per sub-partition issuing during a turn the pipe waits on MMA latency); here each k-step issues 8 independent QK^T
// MMAs and 8 P V MMAs. Every accumulator sees the same MMAs in the same order as qk8 / pv8 (sc[nt]: kk 0..3, o[x]:
// kk2 0, 1), so the bits are unchanged.
__device__ __forceinline__ void turn8(float (&sc)[8][4], const uint32_t (&qa)[4][4], const uint8_t* sk,
                                      WarpState<128>& s, const uint32_t (&pa)[2][4], const uint8_t* sv) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t r[4];
      ldmatrix_x4(r, sk + swz8(f8_k_key(np, lane), f8_k_chunk(kk, lane)));
      mma_e4m3(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_e4m3(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
    const int kk2 = kk >> 1;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const int c = 4 * (kk & 1) + cc;
      uint32_t r[4], e0, o0, e1, o1;
      ldmatrix_x4_trans(r, sv + swz8(f8_v_key(kk2, lane), c));
      f8_vfrag(r[0], r[1], e0, o0);
      f8_vfrag(r[2], r[3], e1, o1);
      mma_e4m3(s.o[2 * c], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], e0, e1);
      mma_e4m3(s.o[2 * c + 1], pa[kk2][0], pa[kk2][1], pa[kk2][2], pa[kk2][3], o0, o1);
    }
  }
}

// ---------------------------------------------------- cold prefill r7 (MG_ATTN_FP8X=7, kref.attn_prefill_fp8 fast)
// QK^T with f16 accumulators: Q x 8, K x 4, so |raw| <= 32 |q.k| <= 32 x 43.8 x 14.1 x 1.06^2 ~ 22k < 65,504 for any
// row of this model (q = rms(q) x 3.87 and k = rms(k) have fixed L2 norms 43.8 / 11.3, x 1.25 for NVFP4 rounding);
// each k32 step rounds the running sum to f16 (relative 2^-11: ~10x below the e4m3 rounding of Q and K themselves).
__device__ __forceinline__ void qk8h(uint32_t (&sc)[8][2], const uint32_t (&qa)[4][4], const uint8_t* sk) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = 0u;
#pragma unroll
  for (int np = 0; np < 4; ++np)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, sk + swz8(f8_k_key(np, lane), f8_k_chunk(kk, lane)));
      mma_e4m3_f16(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_e4m3_f16(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
}

// the online softmax in log2 units on the raw f16 scores (kref.attn_prefill_fp8 fast): m = max(m, max(raw) c2),
// alpha = 2^(m_old - m) (1 for a row with nothing visible yet: o x 1, l x 1 + 0 unchanged, so no live selects),
// P = 2^(raw c2 - m + 8) = 256 p in one FFMA + MUFU (the P scale rides in the exponent, so l carries it too and the
// output is o / l), psum by a tree. 231 SASS instructions a sub-chunk (+64 FMUL when a max moved) vs softmax8's 663.
// (cold prefill r7b: the raw scores come in as fp32 sc, from f16 (FP8X=7) or s32 (FP8X=8, exact), with a c2 per row
// half: FP8X=8 folds each row's Q scale into it)
// (FRESH: as softmax8's, cold prefill r8 DEFER)
// PVH (cold prefill r9, FP8X=13, kref fast_pv): first the previous sub-chunk's f16 P V partial goes into o (addp;
// part / back from the turn and the last softmax), then psum (the same tree) sets u = max(0, ceil(log2(psum / 64)))
// per row, P = e4m3(ps x 2^-u) (the multiply skipped when the whole warp has u = 0) and back = 2^u for the next add.
// DR (cold prefill r10, FP8X 14 / 15): the o rescale is not done here but handed back (dra = alpha per row half,
// *need = some alpha != 1 in the warp) for the next turn to apply right before P V of this sub-chunk; when sh is
// given (FULL only) each row half's max is taken on the raw f16 pairs (HMNMX2 tree, then one fmaxf with -inf):
// f32(max_f16) == max of the f32 conversions (exact, monotonic), and NaN is skipped as fmaxf skips it.
// POLY / CR (cold prefill r12, FP8X 16 / 17, kref poly / cr): POLY (FULL only) takes the exps of the odd n-tiles
// (keys 8..15 of every 16) on the FMA pipe (ex2p) and the rest on MUFU, so the 32 exps run on two pipes. CR
// (FlashAttention-4's conditional rescale) moves m only when the max grows by more than CR_TAU: o, l and P stay
// relative to the old m (exact up to the final o / l), P <= 2^(8 + CR_TAU) = 430 < 448 keeps e4m3 finite, and the
// o rescale (and its wait on this warp's P V) runs only on the sub-chunks that move a max.
constexpr float CR_TAU = 0.75f;
template <bool FULL, bool FRESH = false, bool PVH = false, bool DR = false, bool POLY = false, bool CR = false>
__device__ __forceinline__ void softmax8f(WarpState<128>& s, float (&sc)[8][4], uint32_t (&pa)[2][4],
                                          const bool (&vis)[8][2][2], const float (&c2v)[2], float* fml = nullptr,
                                          const uint32_t (*part)[2] = nullptr, float* back = nullptr,
                                          bool addp = false, float* dra = nullptr, bool* need = nullptr,
                                          const uint32_t (*sh)[2] = nullptr) {
  static_assert(!(PVH && FRESH), "PVH: no DEFER");
  static_assert(!(PVH && DR), "DR: f32 P V only");
  static_assert(!((POLY || CR) && (FRESH || PVH || DR)), "POLY / CR: = 10's softmax");
  constexpr int D = 128;
  float fm0[2] = {-INFINITY, -INFINITY}, fl0[2] = {0.f, 0.f};
  float* sm = FRESH ? fm0 : s.m;
  float* sl = FRESH ? fl0 : s.l;
  float cmax[2] = {-INFINITY, -INFINITY};
  if (FULL && sh) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __half2 x[8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) x[nt] = *reinterpret_cast<const __half2*>(&sh[nt][h]);
#pragma unroll
      for (int w = 4; w > 0; w >>= 1)
#pragma unroll
        for (int nt = 0; nt < w; ++nt) x[nt] = __hmax2(x[nt], x[nt + w]);
      const float2 f = __half22float2(x[0]);
      cmax[h] = fmaxf(-INFINITY, fmaxf(f.x, f.y));
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (!FULL && !vis[nt][i & 1][i >> 1]) sc[nt][i] = -INFINITY;
        cmax[i >> 1] = fmaxf(cmax[i >> 1], sc[nt][i]);
      }
    }
  }
  float alpha[2], nb[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    cmax[h] = fmaxf(cmax[h], __shfl_xor_sync(0xffffffffu, cmax[h], 1));
    cmax[h] = fmaxf(cmax[h], __shfl_xor_sync(0xffffffffu, cmax[h], 2));
    float mnew = fmaxf(sm[h], cmax[h] * c2v[h]);  // (c2 > 0: max(raw) c2 == max(raw c2))
    if constexpr (CR) mnew = mnew > sm[h] + CR_TAU ? mnew : sm[h];  // (m = -inf: any live max moves it)
    const bool live = mnew != -INFINITY;
    alpha[h] = sm[h] == mnew ? 1.f : ex2a(sm[h] - mnew);  // (max held or no row yet: exactly 1, so a sub-chunk
                                                            // a row can't see is a no-op; m_old = -inf: 2^-inf = 0)
    nb[h] = live ? 8.f - mnew : -INFINITY;        // (-inf: every p of a dead row is 2^-inf = 0)
    sm[h] = mnew;
  }
  float ps[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = fmaf(sc[nt][i], c2v[i >> 1], nb[i >> 1]);
      ps[nt][i] = POLY && FULL && (nt & 1) ? ex2p(x) : ex2a(x);  // (FULL: every x finite)
    }
  float psum[2];
  auto sum_p = [&] {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float a[8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) a[nt] = ps[nt][2 * h] + ps[nt][2 * h + 1];
      psum[h] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
      psum[h] += __shfl_xor_sync(0xffffffffu, psum[h], 1);
      psum[h] += __shfl_xor_sync(0xffffffffu, psum[h], 2);
      sl[h] = fmaf(sl[h], alpha[h], psum[h]);
    }
  };
  if constexpr (PVH) {
    if (addp) add_part(s, *reinterpret_cast<const uint32_t(*)[16][2]>(part), *reinterpret_cast<float(*)[2]>(back));
    sum_p();
    float inv[2];
    int any = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float x = psum[h] * (1.f / 64.f);  // (exact: kref.PVH_LIM)
      const uint32_t b = __float_as_uint(x);
      const int u = x > 1.f ? int(b >> 23) - 127 + ((b & 0x7fffffu) != 0) : 0;  // ceil(log2 x)
      inv[h] = __uint_as_float(uint32_t(127 - u) << 23);
      back[h] = __uint_as_float(uint32_t(127 + u) << 23);
      any |= u;
    }
    if (__any_sync(0xffffffffu, any != 0))
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) ps[nt][i] *= inv[i >> 1];
  }
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // (softmax8's packing: n-tile nt -> pa[nt >> 2][(nt & 2) + row half], nt & 1 high)
      const int nt = 4 * k + 2 * (j >> 1), r = j & 1;
      pa[k][j] = f32x2_to_e4m3x2(ps[nt][2 * r], ps[nt][2 * r + 1]) |
                 f32x2_to_e4m3x2(ps[nt + 1][2 * r], ps[nt + 1][2 * r + 1]) << 16;
    }
  if constexpr (!PVH) sum_p();  // (after the packing as before PVH: same values either way)
  // no o rescale when every row's max held (alpha 1: o x 1 == o; at long context almost every sub-chunk), which also
  // keeps the softmax from waiting on this warp's P V MMAs still in the pipe
  if constexpr (FRESH) {
    fml[0] = sm[0], fml[1] = sm[1], fml[2] = sl[0], fml[3] = sl[1];
    return;
  }
  if constexpr (DR) {
    dra[0] = alpha[0], dra[1] = alpha[1];
    *need = !__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f);
    return;
  }
  if (__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f)) return;
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int i = 0; i < 4; ++i) s.o[nd][i] *= alpha[i >> 1];
}

// raw f16 (FP8X=7) / s32 (FP8X=8) score fragments -> fp32 (same element order as the fp32 accumulator)
__device__ __forceinline__ void scores_f16(float (&sc)[8][4], const uint32_t (&sh)[8][2]) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][0]));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][1]));
    sc[nt][0] = a.x, sc[nt][1] = a.y, sc[nt][2] = b.x, sc[nt][3] = b.y;
  }
}
__device__ __forceinline__ void scores_s32(float (&sc)[8][4], const int (&si)[8][4]) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) sc[nt][i] = float(si[nt][i]);  // (exact: |raw| <= 128 x 127 x 127 < 2^24)
}

// cold prefill r7b (FP8X=8): QK^T as s8 x s8 -> s32, exact. Q per row (token, head) round(q x 127 / amax), K fixed
// round(k x KI8) (kv8_fill_kernel<true, 2>)
__device__ __forceinline__ void qki8(int (&sc)[8][4], const uint32_t (&qa)[4][4], const uint8_t* sk) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0;
#pragma unroll
  for (int np = 0; np < 4; ++np)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, sk + swz8(f8_k_key(np, lane), f8_k_chunk(kk, lane)));
      mma_s8(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_s8(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
}

template <bool FULL>
__device__ __forceinline__ void softmax_pv8(WarpState<128>& s, float (&sc)[8][4], const uint8_t* sv,
                                            const bool (&vis)[8][2][2], float scale) {
  uint32_t pa[2][4];
  softmax8<FULL>(s, sc, pa, vis, scale);
  pv8(s, pa, sv);
}

// attend_chunk with fp8 P V (and fp8 QK^T when QK8): same softmax operations in the same order
template <bool FULL, bool QK8>
__device__ __forceinline__ void attend_chunk8(WarpState<128>& s, const uint32_t (&qa)[QK8 ? 4 : 8][4],
                                              const uint8_t* sk, const uint8_t* sv, const bool (&vis)[8][2][2],
                                              float scale) {
  constexpr int D = 128;
  float sc[8][4];
  if constexpr (QK8) {
    qk8(sc, qa, sk);
  } else {
    const int lane = threadIdx.x & 31, mi = lane >> 3, mr = lane & 7;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
    for (int np = 0; np < 4; ++np)
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk) {
        uint32_t r[4];
        ldmatrix_x4(r, sk + swz(16 * np + (mi >> 1) * 8 + mr, 2 * kk + (mi & 1)));
        mma_bf16(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
        mma_bf16(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
      }
  }
  softmax_pv8<FULL>(s, sc, sv, vis, scale);
}

// grid (ncta, nkv); direct mode, global layers (NVFP4 pages) only: attn_prefill_kernel<KS_PAGES>'s loop
template <bool QK8>
__global__ void __launch_bounds__(PF_WARPS * 32, 1) attn_prefill8_kernel(AttnArgs p) {
  constexpr int D = 128, HPG = 16;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sk = smem;
  uint8_t* sv = smem + Pf8Smem<QK8>::KB;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.y;
  float* my_grp = st_o<D>(reinterpret_cast<float*>(smem + Pf8Smem<QK8>::KV), warp);
  const float scale = QK8 ? p.scale * (1.f / (F8_Q * F8_K)) : p.scale;  // (exact: a power of two)
  pdl_wait();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);
  const int first = int(kr.first), last = int(kr.last);
  const int32_t* trow = p.tbl + tbl_row(p.row_slot[c.x], h) * p.tbl_stride;
  const int jg0 = int(group_of(first, p.G)), jg1 = int(group_of(last, p.G));
  const int nrows = c.y - c.x;
  for (int r0 = 0; r0 < nrows; r0 += PF_WARPS) {
    const int tk = min(r0 + warp, nrows - 1);  // this warp's token (a warp without one still loads K / V)
    const bool has = r0 + warp < nrows;
    const int qpos = p.pos[c.x + tk];
    uint32_t qa[QK8 ? 4 : 8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const __nv_bfloat16* qrow = p.q + (int64_t(c.x + tk) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
      if constexpr (QK8) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {  // A reg hh + 2 hi: d 32 kk + 16 hi + 4t .. + 3
            const uint2 w = *reinterpret_cast<const uint2*>(qrow + 32 * kk + 16 * hi + 4 * t);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
            qa[kk][hh + 2 * hi] = f32x2_to_e4m3x2(__fmul_rn(a.x, F8_Q), __fmul_rn(a.y, F8_Q)) |
                                  f32x2_to_e4m3x2(__fmul_rn(b.x, F8_Q), __fmul_rn(b.y, F8_Q)) << 16;
          }
      } else {
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
          qa[kk][hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * t);
          qa[kk][2 + hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * t);
        }
      }
    }
    float* my_glob = p.row_ws + ((int64_t(c.x) + tk) * p.nkv + h) * (16 * (D + 2));
    if (has) reset_smem_state<D>(my_glob);
    WarpState<D> st;
    PageFragQ f;
    const int cs = max(jg0 * p.G * SPLIT, first & ~(ATT_KC - 1));
    const int ce = min(last, (jg1 + 1) * p.G * SPLIT - 1);
    fetch_pages_q(p, trow, h, cs, first, last, f);
    for (int jg = jg0; jg <= jg1; ++jg) {
      reset_smem_state<D>(my_grp);
      const int sp0 = jg * p.G, sp1 = sp0 + p.G - 1;
      for (int sp = max(sp0, first / SPLIT); sp <= min(sp1, last / SPLIT); ++sp) {
        reset_state<D>(st);
        const int cb0 = max(sp * SPLIT, first & ~(ATT_KC - 1));
        const int cb1 = min(sp * SPLIT + SPLIT - 1, last);
        for (int kp0 = cb0; kp0 <= cb1; kp0 += ATT_KC) {
          __syncthreads();  // previous sub-chunk fully consumed
          store_pages8<QK8>(f, sk, sv);
          __syncthreads();
          if (kp0 + ATT_KC <= ce) fetch_pages_q(p, trow, h, kp0 + ATT_KC, first, last, f);  // in flight
          if (has) {
            bool vis[8][2][2];
            const int kl = kp0 + ATT_KC - 1;
            if (kp0 >= first && kl <= last && kl <= qpos) {  // (global: no window)
              attend_chunk8<true, QK8>(st, qa, sk, sv, vis, scale);
            } else {
#pragma unroll
              for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                  const int kp = kp0 + 8 * nt + 2 * t + e;
                  vis[nt][e][0] = vis[nt][e][1] = kp >= first && kp <= last && kp <= qpos;
                }
              attend_chunk8<false, QK8>(st, qa, sk, sv, vis, scale);
            }
          }
        }
        if (has) fold_into_smem<D, true>(my_grp, st);
      }
      if (has) fold_smem_smem<D, true>(my_glob, my_grp);
    }
    if (has) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = g + 8 * hh;
        const int64_t tok = int64_t(c.x) + tk, head = attn_row_head(r, HPG, h);
        const float l = my_glob[16 * D + 16 + r];
        for (int d = 2 * t; d < D; d += 8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = __fmul_rn(__fdiv_rn(my_glob[r * D + d + e], l), 1.f / F8_P);  // (o carries P's scale)
            int64_t oi = (tok * p.nh + head) * D + d + e;
            if (p.gate != nullptr) {
              float gt = __bfloat162float(p.gate[oi]);
              v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
            }
            p.out[oi] = __float2bfloat16_rn(v);
          }
      }
    }
  }
  pdl_launch();
}

// ------------------------------------------------------------- cold prefill: fp8 prefill attention, v2 (MG_ATTN_FP8X)
// attn_prefill8_kernel<true> spent about half its time outside the MMAs (window fp8 #2: 218 TFLOPS = 52% of the e4m3
// peak): every CTA re-dequantized every NVFP4 K / V sub-chunk (64 conversions a thread, 255 CTAs per kv head doing
// the same work) between two CTA barriers, with the tensor cores idle. Here kv8_fill_kernel dequantizes a piece of
// the context once per layer into an e4m3 scratch (the same blk8 bytes store_pages8 writes into smem), and the
// attention kernel streams it with cp.async into two smem stages: one barrier per sub-chunk, no conversions, no
// register staging. PIPE (MG_ATTN_FP8X=2): K and V stages are separate and each warp issues sub-chunk n + 1's QK^T
// MMAs before sub-chunk n's softmax (registers for two score tiles), so the softmax runs under the tensor work.
// Per warp the arithmetic is attn_prefill8_kernel<true>'s: the same qk8 / softmax_pv8 on the same smem bytes, the
// same split / group folds in the same order (the flattened loop below visits the same sub-chunks), and a key piece
// boundary sits on a key group boundary (the row state carries over in row_ws), so outputs equal it bit for bit
// (matrix: "fp8x == fp8"); chunked == whole and batched == alone hold as for attn_prefill8_kernel.
constexpr int KV8_KB = ATT_KC * 128;  // one e4m3 K or V sub-chunk
struct Pf8xSmem {
  static constexpr int ST = 4 * KV8_KB;  // K and V, two stages each
  static constexpr int BYTES = ST + PF_WARPS * 16 * (128 + 2) * 4;
  static constexpr int TRI_BYTES = ST + 12 * 128 * 16;  // r13 (FP8X=18): stages + 12 warps' parked Q fragments
};
static_assert(Pf8xSmem::BYTES == attn_prefill8x_smem(), "smem.h attn_prefill8x_smem");
static_assert(Pf8xSmem::TRI_BYTES <= Pf8xSmem::BYTES, "r13: within the 8-warp kernel's smem");

// grid (ceil(keys / 64), kv8_n, nkv), 256 threads: thread (key tid / 4, quarter tid % 4) as fetch_pages_q
// HM (cold prefill r7, MG_ATTN_FP8X 6 / 7): head-major rows in the smem layout, K at ((j nkv + h) P + kr) 128 with
// the 16-byte chunks at swz8(kr, c) (kr & 7 == kp & 7: pieces start at multiples of 4,096), so a 64-key sub-chunk of
// one head is 8 KB in exactly the bytes kv8_issue puts in smem: one bulk copy. Rows of a covered sub-chunk past the
// sequence's keys are written as zeros (the bulk copy reads them; masked keys need finite V). KQ: K as e4m3 x 32 (0),
// e4m3 x 4 (1, FP8X=7) or s8 round(k x KI8) (2, FP8X=8).
// VT (cold prefill r8, FP8X 9 / 10): V sub-chunks transposed (index.h f8_vt_off; a block = one 64-key sub-chunk of
// one head, so it transposes through 8 KB of smem and writes the sub-chunk with 16-byte stores); K unchanged.
template <bool HM = false, int KQ = 0, bool VT = false>
__global__ void __launch_bounds__(256) kv8_fill_kernel(AttnArgs p) {
  static_assert(!VT || HM, "VT: head-major scratch only");
  const int j = blockIdx.y, h = blockIdx.z, key = threadIdx.x >> 2, qt = threadIdx.x & 3;
  const int kr = blockIdx.x * ATT_KC + key;  // key index inside the piece
  int row = p.kv8_row[0], nk = p.kv8_keys[0];
#pragma unroll
  for (int i = 1; i < 4; ++i)
    if (i == j) row = p.kv8_row[i], nk = p.kv8_keys[i];
  pdl_wait();  // (pages from qkvg_post; the scratch may still be read by the previous piece's attention)
  if constexpr (HM) {
    if (kr < p.kv8_P) {
      const int64_t base = ((int64_t(j) * p.nkv + h) * p.kv8_P + kr) * 128;
      uint8_t* dk = p.kv8 + base;
      uint8_t* dv = p.kv8 + int64_t(p.kv8_n) * p.nkv * p.kv8_P * 128 + base;
      const int c0 = swz8(kr, 2 * qt) - kr * 128, c1 = swz8(kr, 2 * qt + 1) - kr * 128;
      uint4 k0 = make_uint4(0, 0, 0, 0), k1 = k0, v0 = k0, v1 = k0;
      if (p.kv8_k0 + kr < nk) {
        PageFragQ f;
        fetch_pages_q(p, p.tbl + tbl_row(p.row_slot[row], h) * p.tbl_stride, h, p.kv8_k0 + blockIdx.x * ATT_KC, 0,
                      nk - 1, f);
        if constexpr (KQ == 2) {
          k0 = blki8(&f.kc.x, f.sc & 255);
          k1 = blki8(&f.kc.z, (f.sc >> 8) & 255);
        } else {
          k0 = blk8(&f.kc.x, f.sc & 255, KQ == 1 ? F8_KF : F8_K);
          k1 = blk8(&f.kc.z, (f.sc >> 8) & 255, KQ == 1 ? F8_KF : F8_K);
        }
        v0 = blk8(&f.vc.x, (f.sc >> 16) & 255, 1.f);
        v1 = blk8(&f.vc.z, f.sc >> 24, 1.f);
      }
      *reinterpret_cast<uint4*>(dk + c0) = k0;
      *reinterpret_cast<uint4*>(dk + c1) = k1;
      if constexpr (VT) {  // (kr < kv8_P is block-uniform: P is a multiple of 64, so the barrier is safe)
        __shared__ __align__(16) uint8_t vt[KV8_KB];
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};  // (byte i = d 32 qt + i)
#pragma unroll
        for (int i = 0; i < 32; ++i) vt[f8_vt_off(key, 32 * qt + i)] = uint8_t(w[i >> 2] >> (8 * (i & 3)));
        __syncthreads();
        uint4* dst = reinterpret_cast<uint4*>(dv - key * 128);  // (the sub-chunk's first row: key = kr % 64)
        dst[threadIdx.x] = reinterpret_cast<const uint4*>(vt)[threadIdx.x];
        dst[threadIdx.x + 256] = reinterpret_cast<const uint4*>(vt)[threadIdx.x + 256];
      } else {
        *reinterpret_cast<uint4*>(dv + c0) = v0;
        *reinterpret_cast<uint4*>(dv + c1) = v1;
      }
    }
  } else if (kr < p.kv8_P && p.kv8_k0 + kr < nk) {
    PageFragQ f;
    fetch_pages_q(p, p.tbl + tbl_row(p.row_slot[row], h) * p.tbl_stride, h, p.kv8_k0 + blockIdx.x * ATT_KC, 0, nk - 1, f);
    const int64_t o = ((int64_t(j) * p.kv8_P + kr) * p.nkv + h) * 128 + qt * 32;
    uint4* dk = reinterpret_cast<uint4*>(p.kv8 + o);
    uint4* dv = reinterpret_cast<uint4*>(p.kv8 + int64_t(p.kv8_n) * p.kv8_P * p.nkv * 128 + o);
    dk[0] = blk8(&f.kc.x, f.sc & 255, F8_K);
    dk[1] = blk8(&f.kc.z, (f.sc >> 8) & 255, F8_K);
    dv[0] = blk8(&f.vc.x, (f.sc >> 16) & 255, 1.f);
    dv[1] = blk8(&f.vc.z, f.sc >> 24, 1.f);
  }
  pdl_launch();
}

// cold prefill r11 (MG_ATTN_SLIDE8): kv8_fill_kernel<true, 1, true>'s scratch (head-major, K chunks at swz8, V
// sub-chunks transposed) for a sliding layer, from the bf16 rows kv_src reads (keys >= the sequence's first row
// position from the chunk scratch k_scr / v_scr, older ones from the ring): K8 = e4m3(k x F8_KF), V8 = e4m3(v)
// (kref.attn_prefill_fp8 fast on bf16 K / V). Sequence j's rows are keys [kv8_s0[j], + kv8_P); keys outside
// [first_key(pos0, window), kv8_keys[j]) are written as zeros (the bulk copies read them; masked, so finite is
// enough). grid (kv8_P / 64, kv8_n, nkv), 256 threads: key tid / 4, d 32 (tid % 4) .. + 31.
__global__ void __launch_bounds__(256) kv8_ring_fill_kernel(AttnArgs p) {
  const int j = blockIdx.y, h = blockIdx.z, key = threadIdx.x >> 2, qt = threadIdx.x & 3;
  const int kr = blockIdx.x * ATT_KC + key;  // key index inside the piece (grid x * 64 == kv8_P)
  int row = p.kv8_row[0], nk = p.kv8_keys[0], s0 = p.kv8_s0[0];
#pragma unroll
  for (int i = 1; i < 4; ++i)
    if (i == j) row = p.kv8_row[i], nk = p.kv8_keys[i], s0 = p.kv8_s0[i];
  pdl_wait();  // (k_scr / v_scr from qkvg_post; the scratch may still be read by the previous layer's attention)
  const int pos0 = p.pos[row], kp = s0 + kr;
  const int64_t base = ((int64_t(j) * p.nkv + h) * p.kv8_P + kr) * 128;
  uint8_t* dk = p.kv8 + base;
  uint8_t* dv = p.kv8 + int64_t(p.kv8_n) * p.nkv * p.kv8_P * 128 + base;
  uint32_t kw[8] = {}, vw[8] = {};  // e4m3 bytes of d 32 qt .. + 31, 4 a word (low byte first)
  if (kp >= first_key(pos0, p.window) && kp < nk) {
    const __nv_bfloat16 *ks, *vs;
    if (kp >= pos0) {
      ks = p.k_scr + ((int64_t(row) + (kp - pos0)) * p.nkv + h) * 128;
      vs = p.v_scr + ((int64_t(row) + (kp - pos0)) * p.nkv + h) * 128;
    } else {
      ks = p.ring + ((((int64_t(p.row_slot[row]) * p.R + ring_slot(kp, p.R)) * p.SW + p.layer) * 2) * p.nkv + h) * 128;
      vs = ks + p.nkv * 128;  // (kv 1)
    }
    auto e2 = [](uint32_t w, float mul) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
      return f32x2_to_e4m3x2(__fmul_rn(f.x, mul), __fmul_rn(f.y, mul));
    };
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 a = reinterpret_cast<const uint4*>(ks + 32 * qt)[u], b = reinterpret_cast<const uint4*>(vs + 32 * qt)[u];
      kw[2 * u] = e2(a.x, F8_KF) | e2(a.y, F8_KF) << 16;
      kw[2 * u + 1] = e2(a.z, F8_KF) | e2(a.w, F8_KF) << 16;
      vw[2 * u] = e2(b.x, 1.f) | e2(b.y, 1.f) << 16;
      vw[2 * u + 1] = e2(b.z, 1.f) | e2(b.w, 1.f) << 16;
    }
  }
  *reinterpret_cast<uint4*>(dk + swz8(kr, 2 * qt) - kr * 128) = make_uint4(kw[0], kw[1], kw[2], kw[3]);
  *reinterpret_cast<uint4*>(dk + swz8(kr, 2 * qt + 1) - kr * 128) = make_uint4(kw[4], kw[5], kw[6], kw[7]);
  __shared__ __align__(16) uint8_t vt[KV8_KB];  // (kv8_fill_kernel VT's transpose)
#pragma unroll
  for (int i = 0; i < 32; ++i) vt[f8_vt_off(key, 32 * qt + i)] = uint8_t(vw[i >> 2] >> (8 * (i & 3)));
  __syncthreads();
  uint4* dst = reinterpret_cast<uint4*>(dv - key * 128);  // (the sub-chunk's first row)
  dst[threadIdx.x] = reinterpret_cast<const uint4*>(vt)[threadIdx.x];
  dst[threadIdx.x + 256] = reinterpret_cast<const uint4*>(vt)[threadIdx.x + 256];
  pdl_launch();
}

// 64 keys from kp0 of one scratch tensor (K or V) -> e4m3 smem rows (swz8); keys outside [first, last] zero-filled;
// issued by a group of NT threads (threadIdx.x % NT)
template <int NT = 256>
__device__ __forceinline__ void kv8_issue(uint8_t* dst, const uint8_t* base, int kp0, int k0, int first, int last,
                                          int stride) {
#pragma unroll
  for (int u = 0; u < 512 / NT; ++u) {
    const int i = threadIdx.x % NT + NT * u, key = i >> 3, ch = i & 7, kp = kp0 + key;
    const bool ok = kp >= first && kp <= last;
    cp_async16_z(dst + swz8(key, ch), ok ? base + int64_t(kp - k0) * stride + ch * 16 : base, ok);
  }
}

// attn_prefill8x / 8pp: e4m3 Q fragments (q x 8) of token tk, kv head h (attn_prefill8_kernel<true>'s load)
__device__ __forceinline__ void load_q8(const AttnArgs& p, int4 c, int tk, int h, uint32_t (&qa)[4][4]) {
  constexpr int D = 128, HPG = 16;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const __nv_bfloat16* qrow = p.q + (int64_t(c.x + tk) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {  // A reg hh + 2 hi: d 32 kk + 16 hi + 4t .. + 3
        const uint2 w = *reinterpret_cast<const uint2*>(qrow + 32 * kk + 16 * hi + 4 * t);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        qa[kk][hh + 2 * hi] = f32x2_to_e4m3x2(__fmul_rn(a.x, F8_Q), __fmul_rn(a.y, F8_Q)) |
                              f32x2_to_e4m3x2(__fmul_rn(b.x, F8_Q), __fmul_rn(b.y, F8_Q)) << 16;
      }
  }
}

// FP8X=8: s8 Q fragments of token tk, kv head h (load_q8's bytes, as round(q x 127 / amax) per row) and each row
// half's c2 = cb x amax / 127 (kref.attn_prefill_fp8 i8)
__device__ __forceinline__ void load_qi8(const AttnArgs& p, int4 c, int tk, int h, float cb, uint32_t (&qa)[4][4],
                                         float (&c2)[2]) {
  constexpr int D = 128, HPG = 16;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const __nv_bfloat16* qrow = p.q + (int64_t(c.x + tk) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
    float x[4][2][4], am = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const uint2 w = *reinterpret_cast<const uint2*>(qrow + 32 * kk + 16 * hi + 4 * t);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        x[kk][hi][0] = a.x, x[kk][hi][1] = a.y, x[kk][hi][2] = b.x, x[kk][hi][3] = b.y;
#pragma unroll
        for (int e = 0; e < 4; ++e) am = fmaxf(am, fabsf(x[kk][hi][e]));
      }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float sq = am > 0.f ? __fdiv_rn(127.f, am) : 1.f;
    c2[hh] = __fmul_rn(cb, am > 0.f ? __fdiv_rn(am, 127.f) : 1.f);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi)
        qa[kk][hh + 2 * hi] = f32_to_s8(__fmul_rn(x[kk][hi][0], sq)) | f32_to_s8(__fmul_rn(x[kk][hi][1], sq)) << 8 |
                              f32_to_s8(__fmul_rn(x[kk][hi][2], sq)) << 16 |
                              f32_to_s8(__fmul_rn(x[kk][hi][3], sq)) << 24;
  }
}

// the row's output from its folded state in row_ws (attn_prefill8_kernel's epilogue)
template <bool F8 = true, bool SW = false, int JB = 16>  // (F8 false: FP8X=7, l carries the P scale; SW: my_glob is an
                                                        // fp8 smem state; JB: out_row's batches, r13)
__device__ __forceinline__ void write_out8(const AttnArgs& p, int4 c, int tk, int h, const float* my_glob) {
  constexpr int D = 128, HPG = 16;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = g + 8 * hh;
    const int64_t tok = int64_t(c.x) + tk, head = attn_row_head(r, HPG, h);
    const float l = my_glob[16 * D + 16 + r];
    out_row<D, F8, SW, JB>(p, my_glob + r * D, l, (tok * p.nh + head) * D, r);
  }
}

// grid (ncta, nkv); direct mode, global layers; one launch per key piece (ops_attn.cu)
template <bool PIPE>
__global__ void __launch_bounds__(PF_WARPS * 32, 1) attn_prefill8x_kernel(AttnArgs p) {
  constexpr int D = 128, HPG = 16;
  extern __shared__ __align__(16) uint8_t smem[];
  auto sk = [&](int i) { return smem + i * KV8_KB; };  // (stage i of K / V)
  auto sv = [&](int i) { return smem + (2 + i) * KV8_KB; };
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.y;
  float* my_grp = st_o<D>(reinterpret_cast<float*>(smem + Pf8xSmem::ST), warp);
  const float scale = p.scale * (1.f / (F8_Q * F8_K));  // (exact: a power of two)
  pdl_wait();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);
  const int first = int(kr.first), last = int(kr.last), GK = p.G * SPLIT, k0 = p.kv8_k0;
  int jg0 = int(group_of(first, p.G)), jg1 = int(group_of(last, p.G));
  const bool init = jg0 * GK >= k0, fin = (jg1 + 1) * GK <= k0 + p.kv8_P;  // the row's first / last key group here
  jg0 = max(jg0, k0 / GK);
  jg1 = min(jg1, (k0 + p.kv8_P) / GK - 1);
  if (jg0 > jg1) return;
  int j = 0;
#pragma unroll
  for (int i = 1; i < 4; ++i)
    if (i < p.kv8_n && p.kv8_row[i] == c.z) j = i;
  const int stride = p.nkv * 128;
  const uint8_t* kb = p.kv8 + (int64_t(j) * p.kv8_P * p.nkv + h) * 128;
  const uint8_t* vb = kb + int64_t(p.kv8_n) * p.kv8_P * p.nkv * 128;
  const int nrows = c.y - c.x;
  for (int r0 = 0; r0 < nrows; r0 += PF_WARPS) {
    const int tk = min(r0 + warp, nrows - 1);  // this warp's token (a warp without one still loads K / V)
    const bool has = r0 + warp < nrows;
    const int qpos = p.pos[c.x + tk];
    uint32_t qa[4][4];
    load_q8(p, c, tk, h, qa);
    float* my_glob = p.row_ws + ((int64_t(c.x) + tk) * p.nkv + h) * (16 * (D + 2));
    if (has && init) reset_smem_state<D>(my_glob);
    WarpState<D> st;
    // attn_prefill8_kernel's sub-chunks, flattened: every 64-aligned kp0 in [cs, ce], splits / groups at multiples
    // of SPLIT / GK
    const int cs = max(jg0 * GK, first & ~(ATT_KC - 1));
    const int ce = min(last, (jg1 + 1) * GK - 1);
    if (r0) __syncthreads();  // (the previous token block's last sub-chunk is consumed)
    float sc[8][4];
    kv8_issue(sk(0), kb, cs, k0, first, last, stride);
    kv8_issue(sv(0), vb, cs, k0, first, last, stride);
    if constexpr (PIPE) {
      if (cs + ATT_KC <= ce) kv8_issue(sk(1), kb, cs + ATT_KC, k0, first, last, stride);
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      if (has) qk8(sc, qa, sk(0));
    } else {
      cp_async_commit();
    }
    int it = 0;
    for (int kp0 = cs; kp0 <= ce; kp0 += ATT_KC, ++it) {
      if (kp0 == cs || kp0 % GK == 0) reset_smem_state<D>(my_grp);
      if (kp0 == cs || kp0 % SPLIT == 0) reset_state<D>(st);
      const bool more = kp0 + ATT_KC <= ce;
      cp_async_wait<0>();
      __syncthreads();  // this sub-chunk's K / V landed; every warp is done with the stages refilled below
      if constexpr (PIPE) {
        if (kp0 + 2 * ATT_KC <= ce) kv8_issue(sk(it & 1), kb, kp0 + 2 * ATT_KC, k0, first, last, stride);
        if (more) kv8_issue(sv((it + 1) & 1), vb, kp0 + ATT_KC, k0, first, last, stride);
      } else if (more) {
        kv8_issue(sk((it + 1) & 1), kb, kp0 + ATT_KC, k0, first, last, stride);
        kv8_issue(sv((it + 1) & 1), vb, kp0 + ATT_KC, k0, first, last, stride);
      }
      cp_async_commit();
      if (has) {
        float sn[8][4];
        if constexpr (PIPE) {
          if (more) qk8(sn, qa, sk((it + 1) & 1));  // next sub-chunk's scores: MMAs in flight under the softmax
        } else {
          qk8(sc, qa, sk(it & 1));
        }
        bool vis[8][2][2];
        const int kl = kp0 + ATT_KC - 1;
        if (kp0 >= first && kl <= last && kl <= qpos) {  // (global: no window)
          softmax_pv8<true>(st, sc, sv(it & 1), vis, scale);
        } else {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int kp = kp0 + 8 * nt + 2 * t + e;
              vis[nt][e][0] = vis[nt][e][1] = kp >= first && kp <= last && kp <= qpos;
            }
          softmax_pv8<false>(st, sc, sv(it & 1), vis, scale);
        }
        if constexpr (PIPE) {
          if (more)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
              for (int i = 0; i < 4; ++i) sc[nt][i] = sn[nt][i];
        }
        if ((kp0 + ATT_KC) % SPLIT == 0 || !more) fold_into_smem<D, true>(my_grp, st);
        if ((kp0 + ATT_KC) % GK == 0 || !more) fold_smem_smem<D, true>(my_glob, my_grp);
      }
    }
    if (has && fin) write_out8(p, c, tk, h, my_glob);
  }
  pdl_launch();
}

// ------------------------------------------------- cold prefill r2: fp8 prefill attention, ping-pong (MG_ATTN_FP8X=3)
// v2 ran at ~255 TFLOPS = 50% of the measured e4m3 mma.sync peak (510). Per SM sub-partition the two warps (w, w + 4)
// sat in the same phase (one CTA barrier per sub-chunk), and mma.sync issues in order: a warp is stuck issuing its 64
// MMAs (~28 cycles each in the pipe) until they are queued, so its softmax can't run under its own MMAs (why v2 pipe
// lost: the next QK^T MMAs were issued first, then the softmax ran with the pipe drained), and with both warps
// softmaxing at once the tensor pipe idled for about as long as it ran. Here the CTA is two warpgroups (warps 0-3,
// 4-7: one warp of each per sub-partition) taking turns on the tensor pipe, FlashAttention-3 ping-pong on mma.sync:
// a turn is QK^T of sub-chunk i + P V of sub-chunk i - 1 (64 MMAs), and while one group has its turn the other runs
// its softmax (and folds). Turns alternate through two named barriers (bar.sync / bar.arrive, 256 threads); the CTA
// barrier per sub-chunk is gone. Warpgroup 0 loads K / V with cp.async at the start of its turn i (K i + 1, V i into
// the stages the other group finished with in its turn i - 1) and waits for them before its turn i + 1; the other
// group reads them only after group 0's turn i + 1, which follows that wait. Per warp the arithmetic is v2's: the
// same qk8 / softmax8 / pv8 / folds / resets in the same order on the same bytes, only P V of a sub-chunk moves into
// the next turn (after the next QK^T, which touches no state), so outputs equal v1 / v2 bit for bit.
// (sm_120 has TMA and setmaxnreg but no wgmma; a TMA producer warp would save ~32 cp.async issues per warp per
// sub-chunk out of ~750, not worth a warp's registers.)
// r12: a warp's group state (smem, fp8 swizzled columns) -> its partial slot, raw (attn_gfold8_kernel reads it back
// as fold_smem_smem<D, true> reads my_grp); the closing __syncwarp orders the reads before the next reset's writes
__device__ __forceinline__ void gp_store(const AttnArgs& p, int64_t row, int h, int slot, const float* st) {
  float4* dst = reinterpret_cast<float4*>(p.gpart + ((row * p.nkv + h) * p.gp_n + slot) * GP_STATE);
  const float4* src = reinterpret_cast<const float4*>(st);
  for (int x = threadIdx.x & 31; x < GP_STATE / 4; x += 32) dst[x] = src[x];
  __syncwarp();
}

__device__ __forceinline__ void nbar_sync(int id) { asm volatile("bar.sync %0, 256;" ::"r"(id) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id) { asm volatile("bar.arrive %0, 256;" ::"r"(id) : "memory"); }

// grid (ncta, nkv); direct mode, global layers; one launch per key piece (ops_attn.cu), as attn_prefill8x_kernel
// VAR (cold prefill r3; MG_ATTN_FP8X 3 / 4 / 5 = VAR 0 / 1 / 3): bit 0 interleaved turns (turn8), bit 1 the o rescale
// skip (softmax8 SKIP); all equal bit for bit
// (bit 2: MG_ATTN_PROF instance, phases 0 wait for the turn, 1 load issue, 2 turn, 3 arrive + folds, 4 softmax,
// 5 prologue / epilogue)
// cold prefill r7: bit 3 BULK (MG_ATTN_FP8X 6 and 7): K / V reach smem by bulk copies (one 8 KB cp.async.bulk each
// from kv8_fill_kernel<true>'s head-major smem-layout scratch, one elected thread, completion on two mbarriers by
// batch parity) instead of 8 cp.async + ~160 address instructions per group-0 thread per sub-chunk; same bytes in
// the same slots for every key that can be visible (others: finite scratch rows, masked to p = 0), so 6 == 3 bit for
// bit. bit 4 FAST (7, its own numerics: kref.attn_prefill_fp8 fast): QK^T in e4m3 with f16 accumulate (qk8h, 2x
// the pipe rate), softmax8f, folds in log2 units, out = o / l. bit 5 I8 (8, cold prefill r7b): as 7 but QK^T in s8
// x s8 -> s32 (qki8 / load_qi8: exact sums, same 2x rate) with a c2 per row.
// cold prefill r8 (exact): bit 6 VT, V transposed in the scratch (kv8_fill_kernel VT) and P V by pv8t (no byte
// permutes; == pv8 bit for bit); bit 7 LEAN, softmax8's live selects dropped on fully visible sub-chunks (identities
// there); bit 8 DEFER, a split's fold moves behind the next sub-chunk's softmax (which runs FRESH on the reset
// state), so it no longer waits right after the turn for this warp's P V MMAs to drain; same folds in the same order
// on the same values. MG_ATTN_FP8X 9 = 6 + VT + LEAN (== 3), 10 = 7 + VT (== 7), 11 = 9 + DEFER, 12 = 10 + DEFER.
// cold prefill r9: bit 9 PVH, P V with f16 accumulators per sub-chunk (pv8th), added into o x 2^u by the next
// softmax (or before a fold); its own numerics (kref fast_pv). MG_ATTN_FP8X 13 = 10 + PVH (VAR 600).
// cold prefill r10 (exact, == 10 == 7): bit 10 DR. The first reader of o after a turn waits for that turn's P V MMAs
// to drain; in 10 that is the softmax's o rescale, which runs on almost every sub-chunk (the max restarts every
// 512-key split and any of the warp's 16 rows moving it triggers it), so each warp's softmax phase carried the drain.
// DR hands alpha back (softmax8f DR) and the next turn applies o x alpha between its QK^T and its P V, a period
// later, when o is long settled: the same FMULs on the same values, still before P V of that sub-chunk. DR also
// takes each row half's max on the raw f16 pairs and counts key groups instead of a runtime modulo. bit 11 DRF (needs
// DR): the split fold moves into the next turn too (sub-chunk i opening a split runs its softmax FRESH, the next
// turn folds split i - 1 into the group state, resets o and takes the fresh m / l before P V i; the group fold and
// its reset follow after that turn): DEFER's operations and order, with the fold's o read off the drain.
// MG_ATTN_FP8X 14 = 10 + DR (VAR 1112), 15 = 14 + DRF (3160); --attn-prof 1116 / 3164.
// cold prefill r11: bit 12 SL (MG_ATTN_SLIDE8, VAR 4184 = 10 + SL): a sliding layer (G = 1, window) from
// kv8_ring_fill_kernel's scratch: one piece per sequence based at kv8_s0[j], the window in the masks, and the row
// state in the warp's smem state (my_grp), each split folded straight into it (the fold into a reset group state is
// the identity; as attn_prefill_kernel PF, no row_ws traffic every 512 keys). Numerics kref.attn_prefill_fp8(fast,
// window, G = 1).
// r12: bit 13 GP (MG_ATTN_KSPLIT; with 3 / 10: VAR 8192 / 8280): the piece's key groups of a CTA row block are dealt
// to p.gp_s CTAs (blockIdx.z, index.h gp_lo); each leaves every group state it closes in p.gpart (the bytes the
// group fold would read from my_grp) instead of folding it into row_ws, and attn_gfold8_kernel then folds them into
// row_ws ascending (fold_smem_smem, the same call on the same values) and writes the output on the last piece. A
// group's state never depends on the row state (my_grp restarts at every group), so outputs == unsplit bit for bit.
// cold prefill r12 (new numerics, kref attn_prefill_fp8 fast + poly / cr): bit 14 POLY (softmax8f POLY: half the exps
// of a fully visible sub-chunk as an FMA-pipe polynomial), bit 15 CR (softmax8f CR: conditional o rescale).
// MG_ATTN_FP8X 16 = 10 + POLY + CR (VAR 49240; GP 57432; --attn-prof 49244), 17 = 10 + POLY (16472).
// cold prefill r13 (exact, == 10 == 7): bit 16 TRI, three warpgroups (12 warps, 3 per sub-partition) taking turns
// in a ring (bar 1: group 0 waits, group 2 arrives; bar 2: 1 waits, 0 arrives; bar 3: 2 waits, 1 arrives). ncu
// (pp128k, variant 3: barrier 22% of warp time, the turn ~43%) and r9's phases for 10 (turn ~1.9k, the rest of the
// warp's sub-chunk ~2.1k + ~0.6k waiting) put the two-group ping-pong at period = max(2 turns, turn + softmax +
// folds), with the tensor pipe idle whenever a warp's own non-turn work outlasts the other group's turn. With three
// groups each warp has two turns' time for its softmax / folds, so turns run back to back on the pipe. The per-warp
// arithmetic is 10's (same calls, same order, same bytes); only which warps exist and the turn order change. The 12
// group states (8,320 B each) no longer fit next to the stages, so they live in p.gpart (per SM slot x warp, %smid:
// one CTA per SM by registers, checked by the launcher). CTA rows: up to 12 (model.py's 12-row global table).
// MG_ATTN_FP8X 18 = 10 + TRI (VAR 65624).
template <int VAR>
__global__ void __launch_bounds__(((VAR & 65536) ? 12 : PF_WARPS) * 32, 1) attn_prefill8pp_kernel(AttnArgs p) {
  constexpr bool ILV = VAR & 1, SKIP = (VAR & 2) != 0, PROF = (VAR & 4) != 0, BULK = (VAR & 8) != 0;
  constexpr bool F16 = (VAR & 16) != 0, I8 = (VAR & 32) != 0, FAST = F16 || I8;
  constexpr bool VT = (VAR & 64) != 0, LEAN = (VAR & 128) != 0, DEFER = (VAR & 256) != 0, PVH = (VAR & 512) != 0;
  constexpr bool DR = (VAR & 1024) != 0, DRF = (VAR & 2048) != 0, SL = (VAR & 4096) != 0, GP = (VAR & 8192) != 0;
  constexpr bool POLY = (VAR & 16384) != 0, CR = (VAR & 32768) != 0, TRI = (VAR & 65536) != 0;
  constexpr int NG = TRI ? 3 : 2, NW = 4 * NG;  // warpgroups, warps
  static_assert(!TRI || (F16 && VT && !DEFER && !PVH && !DR && !SL && !GP && !PROF && !POLY && !CR),
                "TRI (FP8X=18) = 10 on three warpgroups");
  static_assert(!(POLY || CR) || (F16 && VT && !DEFER && !PVH && !DR && !SL), "POLY / CR (FP8X 16 / 17) = 10 + ..");
  static_assert(!GP || (!SL && !DEFER && !DR && !PVH && !PROF), "GP (r12): 3 / 10's group fold only");
  static_assert(!SL || (F16 && VT && !DEFER && !PVH && !DR), "SL (MG_ATTN_SLIDE8) = 10 on a sliding layer");
  static_assert(!DR || (F16 && VT && !DEFER && !PVH), "DR (FP8X 14 / 15) = 10 + deferred rescale");
  static_assert(!DRF || DR, "DRF: with DR");
  static_assert(!PVH || (F16 && VT && !DEFER), "PVH (FP8X=13) = 10 + f16-accumulate P V");
  static_assert(!FAST || (BULK && !ILV && !SKIP && !(F16 && I8)), "FP8X 7 / 8 = BULK + F16 / I8 only");
  static_assert(!VT || (BULK && !ILV), "VT: bulk loads from kv8_fill_kernel VT's scratch, no interleaved turns");
  static_assert(!LEAN || !FAST, "LEAN: softmax8 only");
  __shared__ __align__(8) uint64_t mbar[2];  // (BULK: batch b completes on mbar[b & 1], phase parity (b >> 1) & 1)
  Prof<PROF> pr;
  pr.start();
  uint32_t nsub = 0;
  constexpr int D = 128;
  extern __shared__ __align__(16) uint8_t smem[];
  auto sk = [&](int i) { return smem + i * KV8_KB; };  // (stage i of K / V)
  auto sv = [&](int i) { return smem + (2 + i) * KV8_KB; };
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, wg = warp >> 2;
  const int h = blockIdx.y;
  float* my_grp;
  if constexpr (TRI) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (sm >= TRI_SLOTS) __trap();  // (the launcher sized p.gpart for TRI_SLOTS SMs)
    my_grp = p.gpart + (int64_t(sm) * 12 + warp) * GP_STATE;
  } else {
    my_grp = st_o<D>(reinterpret_cast<float*>(smem + Pf8xSmem::ST), warp);
  }
  const float scale = p.scale * (1.f / (F8_Q * F8_K));  // (exact: a power of two)
  const float c2 = p.scale * (1.44269504088896341f / (F8_Q * F8_KF));  // (F16: log2(e) scale / 32, kref c2)
  const float cb = __fmul_rn(p.scale, __fdiv_rn(1.44269504088896341f, KI8));  // (I8: kref cb)
  pdl_wait();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);  // (first: first_key with p.window, so SL's too)
  int j = 0;
#pragma unroll
  for (int i = 1; i < 4; ++i)
    if (i < p.kv8_n && p.kv8_row[i] == c.z) j = i;
  int s0 = 0;  // (SL: sequence j's piece base)
  if constexpr (SL) {
    s0 = p.kv8_s0[0];
#pragma unroll
    for (int i = 1; i < 4; ++i)
      if (i == j) s0 = p.kv8_s0[i];
  }
  const int first = int(kr.first), last = int(kr.last), GK = p.G * SPLIT, k0 = p.kv8_k0 + s0, win = p.window;
  int jg0 = int(group_of(first, p.G)), jg1 = int(group_of(last, p.G));
  const bool init = jg0 * GK >= k0, fin = (jg1 + 1) * GK <= k0 + p.kv8_P;  // the row's first / last key group here
  jg0 = max(jg0, k0 / GK);
  jg1 = min(jg1, (k0 + p.kv8_P) / GK - 1);
  if (jg0 > jg1) return;
  if constexpr (GP) {  // r12: this split's share of the piece's groups
    const int a = jg0, ng = jg1 - jg0 + 1, z = int(blockIdx.z);
    jg0 = a + gp_lo(z, ng, p.gp_s);
    jg1 = a + gp_lo(z + 1, ng, p.gp_s) - 1;
    if (jg0 > jg1) return;
  }
  const int stride = p.nkv * 128;
  const uint8_t* kb = BULK ? p.kv8 + (int64_t(j) * p.nkv + h) * p.kv8_P * 128  // (BULK: row kp - k0 at x 128)
                           : p.kv8 + (int64_t(j) * p.kv8_P * p.nkv + h) * 128;
  const uint8_t* vb = kb + int64_t(p.kv8_n) * p.kv8_P * p.nkv * 128;
  uint32_t nb = 0;  // (BULK: batches issued / waited so far, CTA-uniform)
  if constexpr (BULK) {
    if (threadIdx.x == 0) {
      mbar_init(&mbar[0], 1);
      mbar_init(&mbar[1], 1);
      mbar_init_fence();
    }
    __syncthreads();
  }
  // BULK: one batch = the 8 KB sub-chunks (K at kpk if kpk >= 0, V at kpv if kpv >= 0) into stages dk / dv, issued
  // by thread 0 (group 0, past its turn barrier); every thread counts it
  auto batch = [&](uint8_t* dk, int kpk, uint8_t* dv, int kpv) {
    if (threadIdx.x == 0) {
      fence_proxy_async();  // (the stages were last read by ldmatrix, ordered before this by the turn barriers)
      mbar_expect_tx(&mbar[nb & 1], uint32_t(KV8_KB) * ((kpk >= 0) + (kpv >= 0)));
      if (kpk >= 0) bulk_g2s(dk, kb + int64_t(kpk - k0) * 128, KV8_KB, &mbar[nb & 1]);
      if (kpv >= 0) bulk_g2s(dv, vb + int64_t(kpv - k0) * 128, KV8_KB, &mbar[nb & 1]);
    }
  };
  uint32_t nw = 0;  // (BULK: batches waited)
  const int nrows = c.y - c.x;
  for (int r0 = 0; r0 < nrows; r0 += NW) {
    const int tk = min(r0 + warp, nrows - 1);  // this warp's token (a warp without one still takes its turns)
    const bool has = r0 + warp < nrows;
    const int qpos = p.pos[c.x + tk];
    uint32_t qa[4][4];
    float c2v[2] = {c2, c2};
    if constexpr (I8) load_qi8(p, c, tk, h, cb, qa, c2v);
    else load_q8(p, c, tk, h, qa);
    // TRI: Q fragments parked in smem (warp-private, conflict-free uint4 per lane) and reloaded for each QK^T: 16
    // registers fewer across the softmax / folds (168-register budget); same bytes
    uint4* qs = reinterpret_cast<uint4*>(smem + Pf8xSmem::ST) + warp * 128;
    if constexpr (TRI) {
#pragma unroll
      for (int k = 0; k < 4; ++k) qs[32 * k + lane] = make_uint4(qa[k][0], qa[k][1], qa[k][2], qa[k][3]);
    }
    float* my_glob = SL ? my_grp : p.row_ws + ((int64_t(c.x) + tk) * p.nkv + h) * (16 * (D + 2));
    if (!SL && !GP && has && init) reset_smem_state<D>(my_glob);  // (SL: my_grp is reset at kp0 == cs below)
    WarpState<D> st;
    const int cs = max(jg0 * GK, first & ~(ATT_KC - 1));
    const int ce = min(last, (jg1 + 1) * GK - 1);
    const int n = (ce - cs) / ATT_KC + 1;  // sub-chunks (CTA-uniform, so both groups take n + 1 turns)
    if (r0) __syncthreads();  // (the previous token block's turns are over)
    if constexpr (BULK) {
      batch(sk(0), cs, nullptr, -1);
      ++nb;
      if (TRI ? wg == NG - 1 : wg != 0) nbar_arrive(1);  // (the last group hands group 0 the first turn)
    } else if (wg == 0) {
      kv8_issue<128>(sk(0), kb, cs, k0, first, last, stride);
      cp_async_commit();
    } else {
      nbar_arrive(1);  // group 0 takes the first turn
    }
    float sc[8][4];
    uint32_t sh[8][2];  // (F16: raw f16 scores)
    int si[8][4];       // (I8: raw s32 scores)
    uint32_t pa[2][4];
    uint32_t part[PVH ? 16 : 1][2];  // (PVH: sub-chunk i - 1's f16 P V partial, from turn i to its add)
    float back[2] = {1.f, 1.f};      // (PVH: its 2^u per row half)
    float dra[2] = {1.f, 1.f};       // (DR: softmax i - 1's alpha, applied in turn i; resc: some alpha != 1)
    bool resc = false, pfold = false, pgrp = false;  // (DRF: split / group fold of the split before i - 1 pending)
    float dfml[4];                   // (DRF: the FRESH softmax's m / l, taken in the turn after the fold)
    int kg = cs % GK;                // (DR: kp0 % GK, counted)
    nsub += n;
    pr.lap(5);
    for (int i = 0; i <= n; ++i) {
      const int kp0 = cs + i * ATT_KC;
      const bool gk0 = DR ? kg == 0 : kp0 % GK == 0;
      if constexpr (DR) kg = kg + ATT_KC == GK ? 0 : kg + ATT_KC;
      if (wg == 0) {
        if constexpr (BULK) {
          mbar_wait(&mbar[nw & 1], (nw >> 1) & 1);  // batch nw = K i and V i - 1 (issued in turn i - 1) landed
          ++nw;
        } else {
          cp_async_wait<0>();  // K i and V i - 1 (issued in turn i - 1) landed
        }
        nbar_sync(1);
        pr.lap(0);
        if constexpr (BULK) {
          if (i < n) {
            batch(sk((i + 1) & 1), i + 1 < n ? kp0 + ATT_KC : -1, sv(i & 1), kp0);
            ++nb;
          }
        } else {
          if (i < n) {
            if (i + 1 < n) kv8_issue<128>(sk((i + 1) & 1), kb, kp0 + ATT_KC, k0, first, last, stride);
            kv8_issue<128>(sv(i & 1), vb, kp0, k0, first, last, stride);
          }
          cp_async_commit();
        }
        pr.lap(1);
      } else {
        nbar_sync(TRI ? 1 + wg : 2);
        if constexpr (BULK) {  // (complete: group 0 waited for it before its turn; this gives group 1 the acquire)
          mbar_wait(&mbar[nw & 1], (nw >> 1) & 1);
          ++nw;
          if (i < n) ++nb;
        }
        pr.lap(0);
      }
      if (has) {  // the turn: QK^T of sub-chunk i, then P V of sub-chunk i - 1
        if (ILV && i > 0 && i < n) {
          turn8(sc, qa, sk(i & 1), st, pa, sv((i - 1) & 1));
        } else {
          if (i < n) {
            if constexpr (TRI) {
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const uint4 w = qs[32 * k + lane];
                qa[k][0] = w.x, qa[k][1] = w.y, qa[k][2] = w.z, qa[k][3] = w.w;
              }
            }
            if constexpr (F16) qk8h(sh, qa, sk(i & 1));
            else if constexpr (I8) qki8(si, qa, sk(i & 1));
            else qk8(sc, qa, sk(i & 1));
          }
          if (i > 0) {
            if constexpr (DR) {  // (sub-chunk i - 1's pending state ops, then its P V: o settled a period ago)
              if (DRF && pfold) {  // (CTA-uniform) fold of the split ending at i - 2, then the fresh split state
                fold_into_smem<D, true, true>(my_grp, st);
                reset_state<D>(st);  // (o +0: what the rescale of a reset o gives)
                st.m[0] = dfml[0], st.m[1] = dfml[1], st.l[0] = dfml[2], st.l[1] = dfml[3];
              } else if (resc) {  // (warp-uniform) softmax8f's o rescale, unchanged
#pragma unroll
                for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
                  for (int e = 0; e < 4; ++e) st.o[nd][e] *= dra[e >> 1];
              }
            }
            if constexpr (PVH) pv8th(*reinterpret_cast<uint32_t(*)[16][2]>(&part), pa, sv((i - 1) & 1));
            else if constexpr (VT) pv8t(st, pa, sv((i - 1) & 1));
            else pv8(st, pa, sv((i - 1) & 1));
          }
        }
      }
      pr.lap(2);
      if (wg + 1 < NG) nbar_arrive(2 + wg);  // (the next group's turn i)
      else if (i < n) nbar_arrive(1);       // (group 0's turn i + 1)
      if (DRF && pgrp) {  // (the group fold of the split folded in this turn, and its reset, as after a fold)
        if (has) fold_smem_smem<D, true, FAST>(my_glob, my_grp);
        reset_smem_state<D>(my_grp);
      }
      // DEFER: sub-chunk i opens a split (i > 0, so i - 1 closed one): its softmax runs first, FRESH, and the fold of
      // i - 1 follows it (the CTA-uniform condition, so every warp takes the same branch). DRF: the same FRESH
      // softmax, the fold in the next turn.
      const bool defer = (DEFER || DRF) && i > 0 && i < n && kp0 % SPLIT == 0;
      if (has && i > 0 && !defer) {  // sub-chunk i - 1 ends: split / group folds (v2's order: after its P V)
        const bool more = i < n;
        if constexpr (PVH) {  // (a fold reads o: the partial goes in first; else the softmax below adds it)
          if ((kp0 % SPLIT) == 0 || !more)
            add_part(st, *reinterpret_cast<const uint32_t(*)[16][2]>(&part), back);
        }
        if ((kp0 % SPLIT) == 0 || !more) {
          fold_into_smem<D, true, FAST, TRI>(my_grp, st);
          // TRI: the split state's reset right here (it follows below for i < n anyway; at i == n st is dead), so the
          // group fold that may come next holds no live o (the 168-register budget); same values
          if constexpr (TRI) reset_state<D>(st);
        }
        if constexpr (GP) {  // r12: the closed group's state (sub-chunk i - 1's group) to its slot
          if (gk0 || !more) gp_store(p, int64_t(c.x) + tk, h, (kp0 - ATT_KC) / GK - k0 / GK, my_grp);
        } else if (!SL && (gk0 || !more)) {
          if constexpr (TRI) fold_smem_smem_n<D, false, FAST>(my_glob, my_grp);  // (my_grp: plain columns)
          else fold_smem_smem<D, true, FAST>(my_glob, my_grp);
        }
      }
      pr.lap(3);
      if constexpr (DRF) {
        pfold = defer;
        pgrp = defer && gk0;
      }
      if (i < n) {
        if (!defer) {
          if (kp0 == cs || (!SL && gk0)) reset_smem_state<D>(my_grp);
          if (kp0 == cs || kp0 % SPLIT == 0) reset_state<D>(st);
        }
        float fml[4];  // (defer: the fresh split state's m / l)
        const bool addp = PVH && i > 0 && kp0 % SPLIT != 0;  // (PVH: the partial not added before a fold)
        if (has) {
          bool vis[8][2][2];
          const int kl = kp0 + ATT_KC - 1;
          if (kp0 >= first && kl <= last && kl <= qpos && (!SL || qpos - kp0 < win)) {  // (global: no window)
            if constexpr (FAST) {
              if constexpr (F16) scores_f16(sc, sh);
              else scores_s32(sc, si);
              if constexpr (DR) {
                if (defer) softmax8f<true, true>(st, sc, pa, vis, c2v, dfml), resc = false;
                else softmax8f<true, false, false, true>(st, sc, pa, vis, c2v, nullptr, nullptr, nullptr, false, dra,
                                                         &resc, sh);
              } else if (defer) {
                softmax8f<true, DEFER>(st, sc, pa, vis, c2v, fml);
              } else {
                softmax8f<true, false, PVH, false, POLY, CR>(st, sc, pa, vis, c2v, nullptr, part, back, addp);
              }
            } else {
              if (defer) softmax8<true, SKIP, LEAN, DEFER>(st, sc, pa, vis, scale, fml);
              else softmax8<true, SKIP, LEAN>(st, sc, pa, vis, scale);
            }
          } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int kp = kp0 + 8 * nt + 2 * t + e;
                vis[nt][e][0] = vis[nt][e][1] = kp >= first && kp <= last && kp <= qpos && (!SL || qpos - kp < win);
              }
            if constexpr (FAST) {
              if constexpr (F16) scores_f16(sc, sh);
              else scores_s32(sc, si);
              if constexpr (DR) {
                if (defer) softmax8f<false, true>(st, sc, pa, vis, c2v, dfml), resc = false;
                else softmax8f<false, false, false, true>(st, sc, pa, vis, c2v, nullptr, nullptr, nullptr, false, dra,
                                                          &resc);
              } else if (defer) {
                softmax8f<false, DEFER>(st, sc, pa, vis, c2v, fml);
              } else {
                softmax8f<false, false, PVH, false, POLY, CR>(st, sc, pa, vis, c2v, nullptr, part, back, addp);
              }
            } else {
              if (defer) softmax8<false, SKIP, false, DEFER>(st, sc, pa, vis, scale, fml);
              else softmax8<false, SKIP>(st, sc, pa, vis, scale);
            }
          }
        }
        if (DEFER && defer) {  // the fold of i - 1 and the resets, in the non-deferred order, then the fresh m / l
          if (has) {
            fold_into_smem<D, true, FAST>(my_grp, st);
            if (kp0 % GK == 0) fold_smem_smem<D, true, FAST>(my_glob, my_grp);
          }
          if (kp0 % GK == 0) reset_smem_state<D>(my_grp);
          reset_state<D>(st);  // (o +0: what the softmax's rescale of the reset o gives)
          if (has) st.m[0] = fml[0], st.m[1] = fml[1], st.l[0] = fml[2], st.l[1] = fml[3];
        }
      }
      pr.lap(4);
    }
    if (!GP && has && fin) write_out8<!FAST, SL, TRI ? 2 : 16>(p, c, tk, h, my_glob);  // (SL: my_glob = my_grp, swizzled columns)
  }
  pr.lap(5);
  pr.flush(0, nsub);
  pdl_launch();
}

// r12 (MG_ATTN_KSPLIT): grid (ncta, nkv), one warp per token of the CTA row block, after attn_prefill8pp_kernel GP
// on the same piece. Per row: the unsplit kernel's row-state work in its order: reset on the row's first piece
// (init), fold_smem_smem<D, true, FAST> of each group state of this piece ascending (the same values as from my_grp),
// write_out8<!FAST> on its last piece (fin). FAST: variant 10 (log2 units), else 3.
template <bool FAST>
__global__ void __launch_bounds__(PF_WARPS * 32) attn_gfold8_kernel(AttnArgs p) {
  constexpr int D = 128;
  const int warp = threadIdx.x >> 5, h = blockIdx.y;
  pdl_wait();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);
  const int GK = p.G * SPLIT, k0 = p.kv8_k0;
  int jg0 = int(group_of(kr.first, p.G)), jg1 = int(group_of(kr.last, p.G));
  const bool init = jg0 * GK >= k0, fin = (jg1 + 1) * GK <= k0 + p.kv8_P;
  jg0 = max(jg0, k0 / GK);
  jg1 = min(jg1, (k0 + p.kv8_P) / GK - 1);
  if (jg0 <= jg1) {
    for (int tk = warp; tk < c.y - c.x; tk += PF_WARPS) {
      const int64_t row = int64_t(c.x) + tk;
      float* my_glob = p.row_ws + (row * p.nkv + h) * GP_STATE;
      float* part = p.gpart + (row * p.nkv + h) * p.gp_n * GP_STATE;
      if (init) reset_smem_state<D>(my_glob);
      for (int g = jg0; g <= jg1; ++g) fold_smem_smem<D, true, FAST>(my_glob, part + (g - k0 / GK) * GP_STATE);
      if (fin) write_out8<!FAST>(p, c, tk, h, my_glob);
    }
  }
  pdl_launch();
}

// ------------------------------------------------------- perf round 2: cooperative decode attention, 2 CTAs / SM
// attn_coop_kernel<KS_PAGES> held 4 raw stages + a bf16 K | V sub-chunk (70 KB): one CTA per SM, each streaming its
// 4,096-key group latency-bound (~1.4 us per 64-key sub-chunk); at 1M one request = 512 CTAs = 3.01 waves (385 us
// a layer vs 168 us of bytes). Here K and V take turns in one 16 KB bf16 buffer (K dequantized before the QK^T
// barrier, V after the row-max barrier, into the same slots once every warp is done with K), p gets its own
// buffer and 3 raw stages stay in flight: 48 KB, so two CTAs share an SM (twice the loads in flight; 1M B = 1 is
// two rounds). Same values in the same smem layout, same per-element operations and fold order as
// attn_coop_kernel: partials equal it bit for bit (matrix: MG_ATTN_COOP=2 vs 1).
constexpr int COOP2_ST = 3;
struct Coop2Smem {
  static constexpr int KB = COOP2_ST * COOP_RAWB;      // bf16 K, then V, of the current sub-chunk
  static constexpr int PB = KB + ATT_KC * 256;         // fp32 p [16][COOP_PST]
  static constexpr int RED = PB + 16 * COOP_PST * 4;   // per-warp row max
  static constexpr int PT = RED + ATT_WARPS * 16 * 4;  // page-table slice
  static constexpr int BYTES = PT + COOP_PGMAX * 4;
};
static_assert(Coop2Smem::BYTES == attn_coop2_smem(), "smem.h attn_coop2_smem");
static_assert(5 * (16 * 128 + 32) * 4 <= Coop2Smem::RED && 8 * (16 * 128 + 32) * 4 <= CoopSmem<KS_PAGES>::RED &&
                  8 * (16 * 128 + 32) * 4 <= CoopSmem<KS_RING>::RED, "decode r5: fused_combine staging");

template <bool TREE = false>  // (attn_coop_kernel's TREE)
__global__ void __launch_bounds__(ATT_WARPS * 32, 2) attn_coop2_kernel(AttnArgs p) {
  constexpr int D = 128, HPG = 16, NST = COOP2_ST;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* kb = smem + Coop2Smem::KB;
  float* pf = reinterpret_cast<float*>(smem + Coop2Smem::PB);
  float* red = reinterpret_cast<float*>(smem + Coop2Smem::RED);
  int32_t* ptab = reinterpret_cast<int32_t*>(smem + Coop2Smem::PT);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, mr = lane & 7;
  const int h = blockIdx.y;
  if (p.early == 2) pdl_launch();
  pdl_wait();
  if (p.early == 1) pdl_launch();
  const int4 c = p.cta[blockIdx.x];
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);
  const int64_t jg = group_of(kr.first, p.G) + blockIdx.z;
  if (jg > group_of(kr.last, p.G) || coop_skip(p, kr)) return;
  const int first = int(kr.first), last = int(kr.last);
  const int cs = int(max(jg * p.G * int64_t(SPLIT), kr.first & ~int64_t(ATT_KC - 1)));
  const int ce = int(min(kr.last, (jg + 1) * p.G * int64_t(SPLIT) - 1));
  const int n = (ce - cs) / ATT_KC + 1;
  const int qpos = p.pos[c.x];
  const uint64_t tm = TREE && p.tmask != nullptr ? uint64_t(p.tmask[c.x]) : 0ull;  // tree spec: coop's remap
  const int tanchor = TREE && tm ? qpos - (__popcll(tm) - 1) : 0x7fffffff;
  const int32_t* trow_g = p.tbl + tbl_row(p.row_slot[c.x], h) * p.tbl_stride;
  const int pg0 = cs / PAGE;
  {
    const int32_t* trow = trow_g;
    for (int i = tid; i <= ce / PAGE - pg0; i += ATT_WARPS * 32) ptab[i] = trow[pg0 + i];
    __syncthreads();
  }
  auto issue = [&](int it) {  // attn_coop_kernel's raw NVFP4 copy
    const int kp0 = cs + it * ATT_KC;
    uint8_t* raw = smem + (it % NST) * COOP_RAWB;
    const int64_t slot0 = int64_t(ptab[kp0 / PAGE - pg0]) * PAGE + (kp0 % PAGE);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * ATT_WARPS * 32, kv = i >> 8, key = (i >> 2) & 63, ch = i & 3;
      const int kp = kp0 + key;
      const bool ok = kp >= first && kp <= last;
      const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(trow_g, tree_key(kp, qpos, tm)) : slot0 + key;
      const int64_t base = kv_row(sl, p.Gl, p.glayer, p.lmaj) * p.nkv + h;
      cp_async16_z(raw + kv * 4096 + key * 64 + ch * 16, (kv ? p.pv : p.pk) + (ok ? base * 64 + ch * 16 : 0), ok);
    }
    {
      const int kv = tid >> 6, key = tid & 63, kp = kp0 + key;
      const bool ok = kp >= first && kp <= last;
      const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(trow_g, tree_key(kp, qpos, tm)) : slot0 + key;
      const int64_t base = kv_row(sl, p.Gl, p.glayer, p.lmaj) * p.nkv + h;
      cp_async8_z(raw + 8192 + kv * 512 + key * 8, (kv ? p.pvs : p.pks) + (ok ? base * 8 : 0), ok);
    }
  };
  uint32_t qa[D / 16][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const __nv_bfloat16* qrow = p.q + (int64_t(c.x) * p.nh + attn_row_head(g + 8 * hh, HPG, h)) * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      qa[kk][hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * t);
      qa[kk][2 + hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * t);
    }
  }
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) {
    if (s < n) issue(s);
    cp_async_commit();
  }
  float sm_[2] = {-INFINITY, -INFINITY}, sl_[2] = {0.f, 0.f}, so[4][4];
  float gm[2] = {-INFINITY, -INFINITY}, gl[2] = {0.f, 0.f}, go[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a) go[a][0] = go[a][1] = go[a][2] = go[a][3] = so[a][0] = so[a][1] = so[a][2] = so[a][3] = 0.f;
  const int dkey = tid >> 1, dhf = tid & 1;  // this thread's dequant share (store_pages' mapping)
  for (int it = 0; it < n; ++it) {
    const int kp0 = cs + it * ATT_KC;
    cp_async_wait<NST - 2>();
    __syncthreads();  // sub-chunk it landed; every warp is past sub-chunk it - 1 (V buffer, p, red free)
    if (it + NST - 1 < n) issue(it + NST - 1);
    cp_async_commit();
    const uint8_t* raw = smem + (it % NST) * COOP_RAWB;
    const bool dok = kp0 + dkey >= first && kp0 + dkey <= last;
    {
      const uint4 cc[2] = {*reinterpret_cast<const uint4*>(raw + dkey * 64 + dhf * 32),
                           *reinterpret_cast<const uint4*>(raw + dkey * 64 + dhf * 32 + 16)};
      store_blocks<4>(&cc[0].x, *reinterpret_cast<const uint32_t*>(raw + 8192 + dkey * 8 + dhf * 4), dok, kb, dkey,
                      dhf * 8);
    }
    __syncthreads();  // K in
    if (it == 0 || kp0 % SPLIT == 0) {
      sm_[0] = sm_[1] = -INFINITY;
      sl_[0] = sl_[1] = 0.f;
#pragma unroll
      for (int a = 0; a < 4; ++a) so[a][0] = so[a][1] = so[a][2] = so[a][3] = 0.f;
    }
    float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, kb + swz(16 * warp + (mi >> 1) * 8 + mr, 2 * kk + (mi & 1)));
      mma_bf16(sc[0], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_bf16(sc[1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
    const int kl = kp0 + ATT_KC - 1;
    const bool full = kp0 >= first && kl <= last && visible(qpos, kl, p.window) && visible(qpos, kp0, p.window);
    float cmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kp = kp0 + 8 * (2 * warp + a) + 2 * t + (i & 1);
        const bool vis = full || (kp >= first && kp <= last && visible(qpos, kp, p.window));
        const float v = vis ? __fmul_rn(sc[a][i], p.scale) : -INFINITY;
        sc[a][i] = v;
        cmax[i >> 1] = fmaxf(cmax[i >> 1], v);
      }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      cmax[hh] = fmaxf(cmax[hh], __shfl_xor_sync(0xffffffffu, cmax[hh], 1));
      cmax[hh] = fmaxf(cmax[hh], __shfl_xor_sync(0xffffffffu, cmax[hh], 2));
    }
    if (t == 0) {
      red[warp * 16 + g] = cmax[0];
      red[warp * 16 + g + 8] = cmax[1];
    }
    __syncthreads();  // every warp's max is in; every warp is done reading K
    {
      const uint4 cc[2] = {*reinterpret_cast<const uint4*>(raw + 4096 + dkey * 64 + dhf * 32),
                           *reinterpret_cast<const uint4*>(raw + 4096 + dkey * 64 + dhf * 32 + 16)};
      store_blocks<4>(&cc[0].x, *reinterpret_cast<const uint32_t*>(raw + 8704 + dkey * 8 + dhf * 4), dok, kb, dkey,
                      dhf * 8);
    }
    float mnew[2], alpha[2];
    bool live[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = g + 8 * hh;
      const float cm = fmaxf(fmaxf(fmaxf(red[r], red[16 + r]), red[32 + r]), red[48 + r]);
      mnew[hh] = fmaxf(sm_[hh], cm);
      live[hh] = mnew[hh] != -INFINITY;
      alpha[hh] = sm_[hh] == -INFINITY ? 0.f : expf(sm_[hh] - mnew[hh]);
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float2 v;
        v.x = (live[hh] && sc[a][2 * hh] != -INFINITY) ? expf(sc[a][2 * hh] - mnew[hh]) : 0.f;
        v.y = (live[hh] && sc[a][2 * hh + 1] != -INFINITY) ? expf(sc[a][2 * hh + 1] - mnew[hh]) : 0.f;
        *reinterpret_cast<float2*>(pf + (g + 8 * hh) * COOP_PST + 8 * (2 * warp + a) + 2 * t) = v;
      }
    __syncthreads();  // every key's p and V are in
    float psum[2] = {0.f, 0.f};
    uint32_t pa[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float2 lo = *reinterpret_cast<const float2*>(pf + g * COOP_PST + 8 * nt + 2 * t);
      const float2 hi = *reinterpret_cast<const float2*>(pf + (g + 8) * COOP_PST + 8 * nt + 2 * t);
      const float pv[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
      for (int i = 0; i < 4; ++i) psum[i >> 1] = __fadd_rn(psum[i >> 1], pv[i]);
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(pv[0], pv[1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(pv[2], pv[3]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 1));
      psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 2));
      if (live[hh]) {
        sl_[hh] = __fadd_rn(__fmul_rn(sl_[hh], alpha[hh]), psum[hh]);
        sm_[hh] = mnew[hh];
      }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (live[i >> 1]) so[a][i] = __fmul_rn(so[a][i], alpha[i >> 1]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int a = 0; a < 4; a += 2) {
        uint32_t r[4];
        ldmatrix_x4_trans(r, kb + swz(16 * kk + (mi & 1) * 8 + mr, 4 * warp + a + (mi >> 1)));
        mma_bf16(so[a], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[0], r[1]);
        mma_bf16(so[a + 1], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[2], r[3]);
      }
    if (kp0 + ATT_KC > ce || (kp0 + ATT_KC) % SPLIT == 0) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float a, b;
        fold_ml(gm[hh], gl[hh], sm_[hh], sl_[hh], a, b);
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            go[x][2 * hh + e] = __fadd_rn(__fmul_rn(go[x][2 * hh + e], a), __fmul_rn(so[x][2 * hh + e], b));
      }
    }
  }
  cp_async_wait<0>();
  coop_finish<5, true>(p, c, kr, h, go, gm, gl, smem);  // (raw + bf16 K / V + p: 47.5 KB, 5 groups need 41.6)
  if (!p.early) pdl_launch();
}

// ------------------------------------------------- decode attn r6: persistent split-unit decode attention (coop3)
// Why coop / coop2 stall at long context: their work unit is a 4,096-key group (one CTA, 64 sub-chunks in a serial
// chain). 1M B = 1 is 512 such CTAs on 340 coop2 slots (1.5 rounds: the second half-empty), B = 4 2,048 (6.02 -> 7
// rounds), and at 128k B = 1 only 64 CTAs run, each a ~85 us latency chain while 106 SMs idle. Here the unit is the
// 512-key split (8 x finer: the split state already restarts at every split, so splits are independent; only the
// group fold is ordered). gridDim.x persistent CTAs (2 per SM) take contiguous unit ranges (index.h c3_*): the
// cp.async ring runs straight across unit, head and row boundaries (an issue cursor NST - 1 sub-chunks ahead of the
// compute cursor, its page-table entry loaded one sub-chunk early), q reloads only when the (row, head) changes.
// Per sub-chunk the body is coop2's, operation for operation (p now lives in its stage's dead K codes, swizzled
// columns: same values). Each split folds into the group state in coop2's order: in registers when the CTA holds the
// group's first split; a group that crosses CTAs is handed over through g_c3_ws (owner prefix in slot 0, later
// splits in slots 1..7) and folded, ascending, by the last CTA to arrive. Partials == coop2 == coop bit for bit
// (matrix: MG_ATTN_COOP=4 vs 1 / 2, any CTA count MG_ATTN_COOP3_P). The handoff buffer is fixed: 8 records per CTA.
constexpr int C3_MAXR = 256;            // decode rows one launch may carry (more: the launcher keeps coop / coop2)
constexpr int C3_PMAX = 384;            // persistent CTAs (2 per SM: 340 on 170 SMs)
constexpr int C3_SLOTS = 8;             // handoff records per CTA
constexpr int C3_REC = 16 * 128 + 32;   // floats per record: o [16][128], m [16], l [16] (65 L2 lines)
__device__ __align__(128) float g_c3_ws[C3_PMAX * C3_SLOTS * C3_REC];
__device__ int g_c3_cnt[C3_PMAX];       // per owner CTA (each owns at most one handed-over group); the last resets

struct Coop3Smem {
  static constexpr int KB = COOP2_ST * COOP_RAWB;      // bf16 K, then V, of the current sub-chunk
  static constexpr int RED = KB + ATT_KC * 256;        // per-warp row max
  static constexpr int BASE = RED + ATT_WARPS * 16 * 4;  // unit prefix sums per row [C3_MAXR + 1], + last flag
  static constexpr int SC = BASE + (C3_MAXR + 2) * 4;  // r13 (B2): the sub-chunk's scaled, masked scores [16][64]
  static constexpr int BYTES = SC + 16 * 64 * 4;
};
static_assert(Coop3Smem::BYTES == attn_coop3_smem(), "smem.h attn_coop3_smem");
static_assert(16 * 64 * 4 <= 2 * ATT_KC * 32, "coop3: fp32 p [16][64] fits its stage's K codes");

__device__ __forceinline__ int c3_pidx(int r, int col) { return r * 64 + (col ^ ((r & 7) << 3)); }

struct C3Row {  // a decode row's key range and split units (ns = 0: another kernel of the launch owns it)
  int first, last, s0, ns, cend, g0, qpos, x, tanchor;
  uint64_t tm;  // (spec r8: 64-row trees)
  const int32_t* trow;
  int hs;  // sparse r3: kv head h's page table is trow + h hs (0: one table for both heads)
};

template <bool TREE>
__device__ __forceinline__ C3Row c3_row(const AttnArgs& p, int e) {
  C3Row r;
  const int4 c = p.cta[e];
  const KeyRange kr = cta_keys<128, QM_GQA, KS_PAGES>(p, c);
  r.first = int(kr.first);
  r.last = int(kr.last);
  r.x = c.x;
  r.qpos = p.pos[c.x];
  const int64_t g0 = group_of(kr.first, p.G), g1 = min(group_of(kr.last, p.G), g0 + p.J - 1);  // (coop2's grid)
  r.g0 = int(g0);
  r.cend = int(min(kr.last, (g1 + 1) * p.G * int64_t(SPLIT) - 1));
  r.s0 = int((kr.first & ~int64_t(ATT_KC - 1)) / SPLIT);
  const bool skip = mma_owns(p, e) || (p.csel > 0 ? kr.last + 1 >= p.csel : (p.csel < 0 && kr.last + 1 < -int64_t(p.csel)));
  r.ns = skip ? 0 : r.cend / SPLIT - r.s0 + 1;
  r.tm = TREE && p.tmask != nullptr ? uint64_t(p.tmask[c.x]) : 0ull;
  r.tanchor = TREE && r.tm ? r.qpos - (__popcll(r.tm) - 1) : 0x7fffffff;
  const int rs = p.row_slot[c.x];
  r.trow = p.tbl + tbl_row(rs, 0) * p.tbl_stride;
  r.hs = rs < 0 ? p.tbl_stride : 0;  // (sparse r3: kv head h's table is trow + h hs)
  return r;
}

struct C3Cur {  // unit u = (row e, kv head h, split s0 + i); sub-chunk [kp0, kp0 + 64); the unit's last key ce
  int u, e, h, i, kp0, ce;
  C3Row r;
};

__device__ __forceinline__ void c3_unit(C3Cur& k) {  // coop2's cs / ce, cut at the split
  const int s = k.r.s0 + k.i;
  k.kp0 = max(s * SPLIT, k.r.first & ~(ATT_KC - 1));
  k.ce = min(k.r.cend, (s + 1) * SPLIT - 1);
}

template <bool TREE>
__device__ __forceinline__ void c3_seek(C3Cur& k, const AttnArgs& p, const int* base, int nrow, int u) {
  int a = 0, b = nrow;  // the last row with base <= u (never an empty one: base[nrow] > u)
  while (b - a > 1) {
    const int m = (a + b) >> 1;
    if (base[m] <= u) a = m;
    else b = m;
  }
  k.u = u;
  k.e = a;
  k.r = c3_row<TREE>(p, a);
  const int rel = u - base[a];
  k.h = rel / k.r.ns;
  k.i = rel - k.h * k.r.ns;
  c3_unit(k);
}

template <bool TREE>
__device__ __forceinline__ bool c3_next(C3Cur& k, const AttnArgs& p, const int* base, int hi) {
  k.kp0 += ATT_KC;
  if (k.kp0 <= k.ce) return true;
  if (++k.u >= hi) return false;
  if (++k.i == k.r.ns) {
    k.i = 0;
    if (++k.h == p.nkv) {
      k.h = 0;
      do ++k.e;
      while (base[k.e + 1] == base[k.e]);
      k.r = c3_row<TREE>(p, k.e);
    }
  }
  c3_unit(k);
  return true;
}

// a state in coop2's lane layout (rows g, g + 8; this warp's columns) <-> a handoff record / the group partial
__device__ __forceinline__ void c3_put(float* rec, const float (&o)[4][4], const float (&m)[2], const float (&l)[2]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = g + 8 * hh;
#pragma unroll
    for (int x = 0; x < 4; ++x)
      *reinterpret_cast<float2*>(rec + r * 128 + 8 * (4 * warp + x) + 2 * t) = make_float2(o[x][2 * hh], o[x][2 * hh + 1]);
    if (warp == 0 && t == 0) {
      rec[2048 + r] = m[hh];
      rec[2064 + r] = l[hh];
    }
  }
}
__device__ __forceinline__ void c3_get(const float* rec, float (&o)[4][4], float (&m)[2], float (&l)[2]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = g + 8 * hh;
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(rec + r * 128 + 8 * (4 * warp + x) + 2 * t));
      o[x][2 * hh] = v.x;
      o[x][2 * hh + 1] = v.y;
    }
    m[hh] = __ldcg(rec + 2048 + r);
    l[hh] = __ldcg(rec + 2064 + r);
  }
}
__device__ __forceinline__ void c3_part(const AttnArgs& p, int x, int h, int j, const float (&o)[4][4],
                                        const float (&m)[2], const float (&l)[2]) {  // = coop_finish's partial
  constexpr int D = 128, HPG = 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = g + 8 * hh;
    const int64_t slot = (int64_t(x) * p.nh + attn_row_head(r, HPG, h)) * p.J + j;
#pragma unroll
    for (int xx = 0; xx < 4; ++xx)
      *reinterpret_cast<float2*>(p.part_o + slot * D + 8 * (4 * warp + xx) + 2 * t) =
          make_float2(o[xx][2 * hh], o[xx][2 * hh + 1]);
    if (warp == 0 && t == 0) {
      p.part_ml[slot * 2] = m[hh];
      p.part_ml[slot * 2 + 1] = l[hh];
    }
  }
}
__device__ __forceinline__ float* c3_rec(int cta, int k) { return g_c3_ws + (int64_t(cta) * C3_SLOTS + k) * C3_REC; }
// (coop2's split -> group fold, per element)
__device__ __forceinline__ void c3_fold(float (&go)[4][4], float (&gm)[2], float (&gl)[2], const float (&so)[4][4],
                                        const float (&sm)[2], const float (&sl)[2]) {
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    float a, b;
    fold_ml(gm[hh], gl[hh], sm[hh], sl[hh], a, b);
#pragma unroll
    for (int x = 0; x < 4; ++x)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        go[x][2 * hh + e] = __fadd_rn(__fmul_rn(go[x][2 * hh + e], a), __fmul_rn(so[x][2 * hh + e], b));
  }
}

// PROF (MG_ATTN_PROF): phases 0 wait for the stage + barrier, 1 issue (+ cursor), 2 K dequant + barrier, 3 QK^T +
// row max + barrier, 4 V dequant + p + barrier, 5 psum + P V, 6 unit end (fold / handoff); g_attn_prof row 2
// r13 (B2, MG_ATTN_COOP3_B2=1 default; 0 = the r6 body above): 2 CTA barriers a sub-chunk instead of 4. Warp w
// dequantizes exactly the keys 16 w .. 16 w + 15 its QK^T reads (store_pages' dkey = tid / 2), so "K in" is a
// __syncwarp; V lands in those same rows, which only warp w read as K, so V needs no "every warp done with K"
// barrier either. The row max no longer goes through red: each warp leaves its 16 keys' scaled, masked scores in
// SC, and after the one barrier (scores + V of every warp in) every warp takes the max over all 64 (exact, any
// order) and computes p for all 64 keys itself (the same expf(s - mnew) per element the owner warp wrote to pf), in
// pf's read order, so psum / the bf16 P fragments / P V get the same values in the same order: partials == r6 ==
// coop2 bit for bit. Costs 4x the expf (32 a lane a sub-chunk, MUFU) for 2 barriers. PROF phases: 0 wait + barrier,
// 1 issue, 2 K dequant (+ syncwarp), 3 QK^T + scores, 4 V dequant + barrier, 5 max + p + psum + P V, 6 unit end.
// decode attn r14 (R14, MG_ATTN_COOP3_R14=1; wins over B2): the r6 body's softmax and P V (red, pf, 1 expf a score),
// with 2 CTA barriers a sub-chunk instead of 4 and about half the dequant instructions:
//  - each warp copies exactly the bytes its own lanes read (keys 16 w .. 16 w + 15: K / V codes 2 x 16 B a lane, the
//    16 K and 16 V scale words one a lane), so a stage is ready after the thread's cp.async wait + __syncwarp: no
//    "stage landed" CTA barrier. The next issue moves behind barrier 1, where every warp is past the stage it reuses.
//  - K never goes through smem as bf16: lane (g, t) builds its mma B fragments straight from the raw codes (key
//    16 w + 8 n + g, k-step kk: byte t of words 2 kk, 2 kk + 1 = elements 16 kk + 2 t, + 1 and + 8, + 9, one prmt +
//    2 hardware cvts, times scale kk: the values ldmatrix read from the bf16 tile). K's 16 B chunks are xor-swizzled
//    by (key >> 1) & 3 so the 8 keys of an LDS.128 hit 8 bank groups. No "K in" barrier, no K tile.
//  - the e2m1 / e4m3 -> bf16 conversions are the sm_120a cvts (F2FP.BF16.E2M1 / .E4M3), not the prmt LUT; exact.
//  - barrier 1 (row max in red; every warp done with the V tile and pf of the previous sub-chunk), then issue, V
//    dequant into the bf16 tile, p into pf, barrier 2 (p and V in), psum + P V: r6's code, so partials == r6 bit
//    for bit. PROF phases: 0 wait (own warp), 1 issue, 2 K to registers + QK^T, 3 max + barrier 1, 4 V dequant + p +
//    barrier 2, 5 psum + P V, 6 unit end.
template <bool TREE, bool PROF, bool B2 = false, bool R14 = false>
__global__ void __launch_bounds__(ATT_WARPS * 32, 2) attn_coop3_kernel(AttnArgs p) {
  static_assert(!(B2 && R14), "coop3: one body");
  constexpr int D = 128, HPG = 16, NST = COOP2_ST;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* kb = smem + Coop3Smem::KB;
  float* red = reinterpret_cast<float*>(smem + Coop3Smem::RED);
  int* base = reinterpret_cast<int*>(smem + Coop3Smem::BASE);
  int* flag = base + C3_MAXR + 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, mr = lane & 7;
  Prof<PROF> pr;
  if (p.early == 2) pdl_launch();
  pdl_wait();
  if (p.early == 1) pdl_launch();
  pr.start();
  const int nrow = p.ncta;
  for (int e = tid; e < nrow; e += ATT_WARPS * 32) base[e + 1] = p.nkv * c3_row<TREE>(p, e).ns;
  __syncthreads();
  if (warp == 0) {  // prefix sums: lane runs of per rows, then a warp scan
    const int per = (nrow + 31) >> 5;
    int sum = 0;
    for (int k = 0; k < per; ++k) {
      const int e = lane * per + k + 1;
      if (e <= nrow) sum += base[e];
    }
    int inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += v;
    }
    int run = inc - sum;
    for (int k = 0; k < per; ++k) {
      const int e = lane * per + k + 1;
      if (e <= nrow) base[e] = run += base[e];
    }
    if (lane == 0) base[0] = 0;
  }
  __syncthreads();
  const int U = base[nrow], P = int(gridDim.x);
  const int lo = c3_lo(int(blockIdx.x), U, P), hi = c3_lo(int(blockIdx.x) + 1, U, P);
  if (lo >= hi) return;
  C3Cur I, C;
  c3_seek<TREE>(I, p, base, nrow, lo);
  C = I;
  int pgI = (I.r.trow + I.h * I.r.hs)[I.kp0 / PAGE];
  bool iv = true;
  int sti = 0;
  auto step_issue = [&]() {  // coop2's raw NVFP4 copy of the issue cursor's sub-chunk, then the cursor moves on
    if (iv) {
      const int kp0 = I.kp0;
      uint8_t* raw = smem + sti * COOP_RAWB;
      const int64_t slot0 = int64_t(pgI) * PAGE + (kp0 % PAGE);
      // r12b: a 64-aligned sub-chunk stays in its page, so kv_row(slot0 + key) = kv_row(slot0) + key x (layer-major
      // 1, token-major Gl): one kv_row per sub-chunk instead of one per copy, the same addresses (tree keys as before)
      const int64_t row0 = kv_row(slot0, p.Gl, p.glayer, p.lmaj), rstep = p.lmaj ? 1 : p.Gl;
      auto rowof = [&](int key, bool ok) {
        const int kp = kp0 + key;
        return TREE && ok && kp >= I.r.tanchor
                   ? kv_row(page_slot(I.r.trow + I.h * I.r.hs, tree_key(kp, I.r.qpos, I.r.tm)), p.Gl, p.glayer, p.lmaj)
                   : row0 + key * rstep;
      };
      if constexpr (R14) {  // r14: warp w copies keys 16 w .. 16 w + 15 (the bytes its lanes read), K chunks swizzled
        {
          const int key = 16 * warp + (lane >> 1), kp = kp0 + key;
          const bool ok = kp >= I.r.first && kp <= I.r.last;
          const int64_t b = rowof(key, ok) * p.nkv + I.h;
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const int ch = 2 * (lane & 1) + cc;
            cp_async16_z(raw + key * 64 + 16 * c3k_chunk(key, ch), p.pk + (ok ? b * 64 + ch * 16 : 0), ok);
            cp_async16_z(raw + 4096 + key * 64 + 16 * ch, p.pv + (ok ? b * 64 + ch * 16 : 0), ok);
          }
        }
        {
          const int kv = lane >> 4, key = 16 * warp + (lane & 15), kp = kp0 + key;
          const bool ok = kp >= I.r.first && kp <= I.r.last;
          const int64_t b = rowof(key, ok) * p.nkv + I.h;
          cp_async8_z(raw + 8192 + kv * 512 + key * 8, (kv ? p.pvs : p.pks) + (ok ? b * 8 : 0), ok);
        }
      } else {
      (void)rowof;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = tid + u * ATT_WARPS * 32, kv = i >> 8, key = (i >> 2) & 63, ch = i & 3;
        const int kp = kp0 + key;
        const bool ok = kp >= I.r.first && kp <= I.r.last;
        const int64_t row = TREE && ok && kp >= I.r.tanchor
                                ? kv_row(page_slot(I.r.trow + I.h * I.r.hs, tree_key(kp, I.r.qpos, I.r.tm)), p.Gl, p.glayer, p.lmaj)
                                : row0 + key * rstep;
        const int64_t b = row * p.nkv + I.h;
        cp_async16_z(raw + kv * 4096 + key * 64 + ch * 16, (kv ? p.pv : p.pk) + (ok ? b * 64 + ch * 16 : 0), ok);
      }
      {
        const int kv = tid >> 6, key = tid & 63, kp = kp0 + key;
        const bool ok = kp >= I.r.first && kp <= I.r.last;
        const int64_t row = TREE && ok && kp >= I.r.tanchor
                                ? kv_row(page_slot(I.r.trow + I.h * I.r.hs, tree_key(kp, I.r.qpos, I.r.tm)), p.Gl, p.glayer, p.lmaj)
                                : row0 + key * rstep;
        const int64_t b = row * p.nkv + I.h;
        cp_async8_z(raw + 8192 + kv * 512 + key * 8, (kv ? p.pvs : p.pks) + (ok ? b * 8 : 0), ok);
      }
      }
      sti = sti + 1 == NST ? 0 : sti + 1;
      iv = c3_next<TREE>(I, p, base, hi);
      if (iv) pgI = (I.r.trow + I.h * I.r.hs)[I.kp0 / PAGE];  // (consumed at the next issue, a sub-chunk later)
    }
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) step_issue();
  uint32_t qa[D / 16][4];
  int qe = -1, qh = -1;
  auto loadq = [&]() {
    qe = C.e;
    qh = C.h;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const __nv_bfloat16* qrow = p.q + (int64_t(C.r.x) * p.nh + attn_row_head(g + 8 * hh, HPG, C.h)) * D;
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk) {
        qa[kk][hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * t);
        qa[kk][2 + hh] = *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * t);
      }
    }
  };
  loadq();
  float sm_[2] = {-INFINITY, -INFINITY}, sl_[2] = {0.f, 0.f}, so[4][4];
  float gm[2] = {-INFINITY, -INFINITY}, gl[2] = {0.f, 0.f}, go[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a) go[a][0] = go[a][1] = go[a][2] = go[a][3] = so[a][0] = so[a][1] = so[a][2] = so[a][3] = 0.f;
  const int dkey = tid >> 1, dhf = tid & 1;  // this thread's dequant share (store_pages' mapping)
  int stc = 0;
  bool fresh = true;  // the next sub-chunk starts a unit (split state reset)
  uint32_t nsub = 0;
  pr.lap(6);
  while (true) {
    const int kp0 = C.kp0, first = C.r.first, last = C.r.last, qpos = C.r.qpos;
    cp_async_wait<NST - 2>();
    if constexpr (R14) {
      __syncwarp();  // (r14: this warp's lanes copied every byte it reads of the stage)
      pr.lap(0);
    } else {
      __syncthreads();  // sub-chunk landed; every warp is past the previous one (its stage, V buffer, red free)
      pr.lap(0);
      step_issue();
      pr.lap(1);
    }
    const uint8_t* raw = smem + stc * COOP_RAWB;
    float* pf = reinterpret_cast<float*>(smem + stc * COOP_RAWB);  // (K codes: dead once K is in; reissued only
                                                                   // after the next top barrier)
    const bool dok = kp0 + dkey >= first && kp0 + dkey <= last;
    uint32_t kf[2][D / 16][2];  // r14: the QK^T B fragments (ntile, k-step)
    if constexpr (R14) {
      const uint32_t sel = c3k_sel(t);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int key = 16 * warp + 8 * n + g;
        const uint2 s8 = *reinterpret_cast<const uint2*>(raw + 8192 + key * 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint4 w = *reinterpret_cast<const uint4*>(raw + key * 64 + 16 * c3k_chunk(key, c));
#pragma unroll
          for (int hk = 0; hk < 2; ++hk) {  // k-step kk = 2 c + hk: words 4 c + 2 hk, + 1
            const int kk = 2 * c + hk;
            const uint32_t s2 = e4m3_bcast_bf16x2_hw(kk < 4 ? s8.x : s8.y, kk & 3);
            uint32_t e0, e1;
            e2m1x4_to_bf16x4_hw(__byte_perm(hk ? w.z : w.x, hk ? w.w : w.y, sel), e0, e1);
            kf[n][kk][0] = bf16x2_mul(e0, s2);
            kf[n][kk][1] = bf16x2_mul(e1, s2);
          }
        }
      }
      pr.lap(2);
    } else {
      const uint4 cc[2] = {*reinterpret_cast<const uint4*>(raw + dkey * 64 + dhf * 32),
                           *reinterpret_cast<const uint4*>(raw + dkey * 64 + dhf * 32 + 16)};
      store_blocks<4>(&cc[0].x, *reinterpret_cast<const uint32_t*>(raw + 8192 + dkey * 8 + dhf * 4), dok, kb, dkey,
                      dhf * 8);
      if constexpr (B2) __syncwarp();  // (r13: this warp's own key rows)
      else __syncthreads();            // K in
      pr.lap(2);
    }
    if (fresh) {
      fresh = false;
      sm_[0] = sm_[1] = -INFINITY;
      sl_[0] = sl_[1] = 0.f;
#pragma unroll
      for (int a = 0; a < 4; ++a) so[a][0] = so[a][1] = so[a][2] = so[a][3] = 0.f;
    }
    float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      uint32_t r[4];
      if constexpr (R14) r[0] = kf[0][kk][0], r[1] = kf[0][kk][1], r[2] = kf[1][kk][0], r[3] = kf[1][kk][1];
      else ldmatrix_x4(r, kb + swz(16 * warp + (mi >> 1) * 8 + mr, 2 * kk + (mi & 1)));
      mma_bf16(sc[0], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
      mma_bf16(sc[1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
    }
    if constexpr (R14) pr.lap(2);
    const int kl = kp0 + ATT_KC - 1;
    const bool full = kp0 >= first && kl <= last && visible(qpos, kl, p.window) && visible(qpos, kp0, p.window);
    if constexpr (B2) {  // r13: 2 barriers a sub-chunk (see above)
      float* scb = reinterpret_cast<float*>(smem + Coop3Smem::SC);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          float2 v;
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kp = kp0 + 8 * (2 * warp + a) + 2 * t + e;
            const bool vis = full || (kp >= first && kp <= last && visible(qpos, kp, p.window));
            (e ? v.y : v.x) = vis ? __fmul_rn(sc[a][2 * hh + e], p.scale) : -INFINITY;
          }
          *reinterpret_cast<float2*>(scb + c3_pidx(g + 8 * hh, 8 * (2 * warp + a) + 2 * t)) = v;
        }
      pr.lap(3);
      __syncwarp();  // (this warp's QK^T ldmatrix reads of its rows are done before V lands in them)
      {
        const uint4 cc[2] = {*reinterpret_cast<const uint4*>(raw + 4096 + dkey * 64 + dhf * 32),
                             *reinterpret_cast<const uint4*>(raw + 4096 + dkey * 64 + dhf * 32 + 16)};
        store_blocks<4>(&cc[0].x, *reinterpret_cast<const uint32_t*>(raw + 8704 + dkey * 8 + dhf * 4), dok, kb, dkey,
                        dhf * 8);
      }
      __syncthreads();  // every warp's scores and V rows are in
      pr.lap(4);
      float s8[8][4], cm[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const float2 lo2 = *reinterpret_cast<const float2*>(scb + c3_pidx(g, 8 * nt + 2 * t));
        const float2 hi2 = *reinterpret_cast<const float2*>(scb + c3_pidx(g + 8, 8 * nt + 2 * t));
        s8[nt][0] = lo2.x, s8[nt][1] = lo2.y, s8[nt][2] = hi2.x, s8[nt][3] = hi2.y;
        cm[0] = fmaxf(cm[0], fmaxf(lo2.x, lo2.y));
        cm[1] = fmaxf(cm[1], fmaxf(hi2.x, hi2.y));
      }
      float mnew[2], alpha[2];
      bool live[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        cm[hh] = fmaxf(cm[hh], __shfl_xor_sync(0xffffffffu, cm[hh], 1));
        cm[hh] = fmaxf(cm[hh], __shfl_xor_sync(0xffffffffu, cm[hh], 2));
        mnew[hh] = fmaxf(sm_[hh], cm[hh]);
        live[hh] = mnew[hh] != -INFINITY;
        alpha[hh] = sm_[hh] == -INFINITY ? 0.f : expf(sm_[hh] - mnew[hh]);
      }
      float psum[2] = {0.f, 0.f};
      uint32_t pa[4][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        float pv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          pv[i] = (live[i >> 1] && s8[nt][i] != -INFINITY) ? expf(s8[nt][i] - mnew[i >> 1]) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) psum[i >> 1] = __fadd_rn(psum[i >> 1], pv[i]);
        pa[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(pv[0], pv[1]);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(pv[2], pv[3]);
      }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 1));
        psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 2));
        if (live[hh]) {
          sl_[hh] = __fadd_rn(__fmul_rn(sl_[hh], alpha[hh]), psum[hh]);
          sm_[hh] = mnew[hh];
        }
      }
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (live[i >> 1]) so[a][i] = __fmul_rn(so[a][i], alpha[i >> 1]);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int a = 0; a < 4; a += 2) {
          uint32_t r[4];
          ldmatrix_x4_trans(r, kb + swz(16 * kk + (mi & 1) * 8 + mr, 4 * warp + a + (mi >> 1)));
          mma_bf16(so[a], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[0], r[1]);
          mma_bf16(so[a + 1], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[2], r[3]);
        }
    } else {
      float cmax[2] = {-INFINITY, -INFINITY};
  #pragma unroll
      for (int a = 0; a < 2; ++a)
  #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kp = kp0 + 8 * (2 * warp + a) + 2 * t + (i & 1);
          const bool vis = full || (kp >= first && kp <= last && visible(qpos, kp, p.window));
          const float v = vis ? __fmul_rn(sc[a][i], p.scale) : -INFINITY;
          sc[a][i] = v;
          cmax[i >> 1] = fmaxf(cmax[i >> 1], v);
        }
  #pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        cmax[hh] = fmaxf(cmax[hh], __shfl_xor_sync(0xffffffffu, cmax[hh], 1));
        cmax[hh] = fmaxf(cmax[hh], __shfl_xor_sync(0xffffffffu, cmax[hh], 2));
      }
      if (t == 0) {
        red[warp * 16 + g] = cmax[0];
        red[warp * 16 + g + 8] = cmax[1];
      }
      __syncthreads();  // every warp's max is in; every warp is done reading K (r14: and the V tile, pf, the stage)
      pr.lap(3);
      if constexpr (R14) {
        step_issue();  // (r14: into the stage every warp finished one sub-chunk ago)
        pr.lap(1);
      }
      {
        const uint4 cc[2] = {*reinterpret_cast<const uint4*>(raw + 4096 + dkey * 64 + dhf * 32),
                             *reinterpret_cast<const uint4*>(raw + 4096 + dkey * 64 + dhf * 32 + 16)};
        const uint32_t vs = *reinterpret_cast<const uint32_t*>(raw + 8704 + dkey * 8 + dhf * 4);
        if constexpr (R14) store_blocks_hw<4>(&cc[0].x, vs, dok, kb, dkey, dhf * 8);
        else store_blocks<4>(&cc[0].x, vs, dok, kb, dkey, dhf * 8);
      }
      float mnew[2], alpha[2];
      bool live[2];
  #pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = g + 8 * hh;
        const float cm = fmaxf(fmaxf(fmaxf(red[r], red[16 + r]), red[32 + r]), red[48 + r]);
        mnew[hh] = fmaxf(sm_[hh], cm);
        live[hh] = mnew[hh] != -INFINITY;
        alpha[hh] = sm_[hh] == -INFINITY ? 0.f : expf(sm_[hh] - mnew[hh]);
      }
  #pragma unroll
      for (int a = 0; a < 2; ++a)
  #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          float2 v;
          v.x = (live[hh] && sc[a][2 * hh] != -INFINITY) ? expf(sc[a][2 * hh] - mnew[hh]) : 0.f;
          v.y = (live[hh] && sc[a][2 * hh + 1] != -INFINITY) ? expf(sc[a][2 * hh + 1] - mnew[hh]) : 0.f;
          *reinterpret_cast<float2*>(pf + c3_pidx(g + 8 * hh, 8 * (2 * warp + a) + 2 * t)) = v;
        }
      __syncthreads();  // every key's p and V are in
      pr.lap(4);
      float psum[2] = {0.f, 0.f};
      uint32_t pa[4][4];
  #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const float2 lo2 = *reinterpret_cast<const float2*>(pf + c3_pidx(g, 8 * nt + 2 * t));
        const float2 hi2 = *reinterpret_cast<const float2*>(pf + c3_pidx(g + 8, 8 * nt + 2 * t));
        const float pv[4] = {lo2.x, lo2.y, hi2.x, hi2.y};
  #pragma unroll
        for (int i = 0; i < 4; ++i) psum[i >> 1] = __fadd_rn(psum[i >> 1], pv[i]);
        pa[nt >> 1][(nt & 1) * 2 + 0] = pack_bf16x2(pv[0], pv[1]);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2(pv[2], pv[3]);
      }
  #pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 1));
        psum[hh] = __fadd_rn(psum[hh], __shfl_xor_sync(0xffffffffu, psum[hh], 2));
        if (live[hh]) {
          sl_[hh] = __fadd_rn(__fmul_rn(sl_[hh], alpha[hh]), psum[hh]);
          sm_[hh] = mnew[hh];
        }
      }
  #pragma unroll
      for (int a = 0; a < 4; ++a)
  #pragma unroll
        for (int i = 0; i < 4; ++i)
          if (live[i >> 1]) so[a][i] = __fmul_rn(so[a][i], alpha[i >> 1]);
  #pragma unroll
      for (int kk = 0; kk < 4; ++kk)
  #pragma unroll
        for (int a = 0; a < 4; a += 2) {
          uint32_t r[4];
          ldmatrix_x4_trans(r, kb + swz(16 * kk + (mi & 1) * 8 + mr, 4 * warp + a + (mi >> 1)));
          mma_bf16(so[a], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[0], r[1]);
          mma_bf16(so[a + 1], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], r[2], r[3]);
        }
    }
    pr.lap(5);
    ++nsub;
    if (kp0 + ATT_KC > C.ce) {  // unit end: fold the split into its group, or hand it over
      fresh = true;
      const int s = C.r.s0 + C.i, jg = s / p.G;
      const int s0g = max(jg * p.G, C.r.s0), s1g = min(jg * p.G + p.G - 1, C.r.s0 + C.r.ns - 1);
      const int u0 = C.u - (s - s0g), u1 = C.u + (s1g - s);
      const bool own = u0 >= lo;  // this CTA holds the group's first split
      if (own) {
        if (C.u == u0) {
          gm[0] = gm[1] = -INFINITY;
          gl[0] = gl[1] = 0.f;
#pragma unroll
          for (int a = 0; a < 4; ++a) go[a][0] = go[a][1] = go[a][2] = go[a][3] = 0.f;
        }
        c3_fold(go, gm, gl, so, sm_, sl_);
      } else {
        c3_put(c3_rec(blockIdx.x, c3_piece(C.u, lo)), so, sm_, sl_);
      }
      if (own && C.u == u1) {
        c3_part(p, C.r.x, C.h, jg - C.r.g0, go, gm, gl);
      } else if (C.u == u1 || C.u == hi - 1) {
        if (own) c3_put(c3_rec(blockIdx.x, 0), go, gm, gl);
        const int owner = own ? int(blockIdx.x) : c3_cta(u0, U, P);
        __threadfence();  // this CTA's records are visible device-wide before it counts itself
        __syncthreads();
        if (tid == 0) {
          const int prev = atomicAdd(&g_c3_cnt[owner], 1);
          *flag = prev == c3_contrib(u0, u1, U, P) - 1;
          if (*flag) g_c3_cnt[owner] = 0;
        }
        __syncthreads();
        if (*flag) {  // last to arrive: the owner's prefix, then every later split, ascending
          __threadfence();
          const int olo = c3_lo(owner + 1, U, P);
          float fo[4][4], fm[2], fl[2];
          c3_get(c3_rec(owner, 0), fo, fm, fl);
          for (int u = olo; u <= u1; ++u) {
            const int c = c3_cta(u, U, P);
            float xo[4][4], xm[2], xl[2];
            c3_get(c3_rec(c, c3_piece(u, c3_lo(c, U, P))), xo, xm, xl);
            c3_fold(fo, fm, fl, xo, xm, xl);
          }
          c3_part(p, C.r.x, C.h, jg - C.r.g0, fo, fm, fl);
          __syncthreads();  // every record read: drop its lines from L2 without a write-back
          const int nl = (u1 - olo + 2) * (C3_REC / 32);
          for (int q = tid; q < nl; q += ATT_WARPS * 32) {
            const int k = q / (C3_REC / 32), ln = q - k * (C3_REC / 32);
            const float* rec = c3_rec(owner, 0);
            if (k) {
              const int u = olo + k - 1, c = c3_cta(u, U, P);
              rec = c3_rec(c, c3_piece(u, c3_lo(c, U, P)));
            }
            asm volatile("discard.global.L2 [%0], 128;" ::"l"(rec + ln * 32) : "memory");
          }
        }
      }
    }
    pr.lap(6);
    if (!c3_next<TREE>(C, p, base, hi)) break;
    if (C.e != qe || C.h != qh) loadq();
    stc = stc + 1 == NST ? 0 : stc + 1;
  }
  cp_async_wait<0>();
  pr.flush(2, nsub);
  if (!p.early) pdl_launch();
}

}  // namespace mg
