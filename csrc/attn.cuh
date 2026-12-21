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
  const int32_t* tmask;  // tree spec (coop / coop2 decode rows only): [T] ancestor mask of each row (index.h
                         // tree_key), 0 = not a tree row (keys read in place); null: none
};

constexpr int ATT_WARPS = 4, ATT_KC = 64;  // warps per CTA, keys per sub-chunk

template <int D>
struct AttnSmem {
  static constexpr int ROWB = 256;                         // bytes per key row (16 chunks, xor-swizzled)
  static constexpr int KV = 2 * ATT_KC * ROWB;             // K and V
  static constexpr int ST = ATT_WARPS * 16 * (D + 2) * 4;  // one state set (o + m + l) for every warp
};

__device__ __forceinline__ int swz(int key, int chunk) { return key * 256 + ((chunk ^ (key & 7)) << 4); }

// per-element combine (kref.attention 'Combine'), fp32
__device__ __forceinline__ void fold_ml(float& m, float& l, float ms, float ls, float& a, float& b) {
  float mn = fmaxf(m, ms);
  a = m == -INFINITY ? 0.f : expf(m - mn);
  b = ms == -INFINITY ? 0.f : expf(ms - mn);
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
    int64_t slot = page_slot(p.tbl + int64_t(p.row_slot[c.x]) * p.tbl_stride, kp);
    int64_t base = (slot * p.Gl + p.glayer) * p.nkv + h;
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
template <int D, bool F8 = false>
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
    fold_ml(mm[h], ll[h], s.m[h], s.l[h], a[h], b[h]);
  }
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float* x = so + (g + 8 * h) * D + (F8 ? f8_o_col(nd, t, e) : 8 * nd + 2 * t + e);
        *x = __fadd_rn(__fmul_rn(*x, a[h]), __fmul_rn(s.o[nd][2 * h + e], b[h]));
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

// fold smem state `src` into smem state `dst` (same lane-owned elements), then reset src
template <int D>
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
      for (int e = 0; e < 2; ++e) s.o[nd][2 * h + e] = src[(g + 8 * h) * D + 8 * nd + 2 * t + e];
  fold_into_smem<D>(dst, s);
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
template <int D, bool FULL = false>
__device__ __forceinline__ void attend_chunk(WarpState<D>& s, const uint32_t (&qa)[D / 16][4], const uint8_t* sk,
                                             const uint8_t* sv, const bool (&vis)[8][2][2], float scale) {
  const int lane = threadIdx.x & 31, t = lane & 3;
  float sc[8][4];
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
    alpha[h] = s.m[h] == -INFINITY ? 0.f : expf(s.m[h] - mnew[h]);
  }
  float psum[2] = {0.f, 0.f};
  uint32_t pa[4][4];  // P as the A operand of 4 k16 steps
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    float pv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = i >> 1;
      pv[i] = (live[h] && sc[nt][i] != -INFINITY) ? expf(sc[nt][i] - mnew[h]) : 0.f;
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
  for (int r0 = 0; r0 < nrows; r0 += ATT_WARPS * TPW) {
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

// TREE (tree spec): the instantiation that applies p.tmask (index.h tree_key); the plain one compiles without the
// remap (window A after round 4: carrying it cost every W = 1 decode step 192 -> 243 registers in coop<pages>, and
// with them the o / gate|up GEMMs' PDL co-residency, +0.7 ms a step at short context)
template <int KS, bool TREE = false>
__global__ void __launch_bounds__(ATT_WARPS * 32, 1) attn_coop_kernel(AttnArgs p) {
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
  const uint32_t tm = TREE && p.tmask != nullptr ? uint32_t(p.tmask[c.x]) : 0u;
  const int tanchor = TREE && tm ? qpos - (__popc(tm) - 1) : 0x7fffffff;
  // ---- loads: per-thread constants first (no global reads inside the pipeline but the data itself)
  const int pg0 = cs / PAGE;
  const uint8_t *kpage = nullptr, *vpage = nullptr, *kspage = nullptr, *vspage = nullptr;
  const __nv_bfloat16* rbase = nullptr;
  int64_t rstride = 0;
  if constexpr (KS == KS_PAGES) {
    const int32_t* trow = p.tbl + int64_t(rs) * p.tbl_stride;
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
        const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(p.tbl + int64_t(rs) * p.tbl_stride, tree_key(kp, qpos, tm))
                                         : slot0 + key;
        const int64_t base = (sl * p.Gl + p.glayer) * p.nkv + h;
        cp_async16_z(raw + kv * 4096 + key * 64 + ch * 16, (kv ? vpage : kpage) + (ok ? base * 64 + ch * 16 : 0), ok);
      }
      {  // scales: 64 keys x 2 x 8 B
        const int kv = tid >> 6, key = tid & 63, kp = kp0 + key;
        const bool ok = kp >= first && kp <= last;
        const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(p.tbl + int64_t(rs) * p.tbl_stride, tree_key(kp, qpos, tm))
                                         : slot0 + key;
        const int64_t base = (sl * p.Gl + p.glayer) * p.nkv + h;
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
  // the group's partial: rows g, g + 8; this warp's columns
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
    int64_t base = (slot * p.Gl + p.glayer) * p.nkv + h;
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
template <int KS, bool DEC = false>
__global__ void __launch_bounds__(PF_WARPS * 32, 1) attn_prefill_kernel(AttnArgs p) {
  constexpr int D = 128, HPG = 16;
  static_assert(!DEC || KS == KS_PAGES, "attn_verify: global layers");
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
  const int32_t* trow = KS == KS_PAGES ? p.tbl + int64_t(p.row_slot[c.x]) * p.tbl_stride : nullptr;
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
    float* my_glob = DEC ? nullptr : p.row_ws + ((int64_t(c.x) + tk) * p.nkv + h) * (16 * (D + 2));
    if (has && !DEC) reset_smem_state<D>(my_glob);
    WarpState<D> st;
    PageFragQ f;
    const int cs = max(jg0 * p.G * SPLIT, first & ~(ATT_KC - 1));
    const int ce = min(last, (jg1 + 1) * p.G * SPLIT - 1);
    if constexpr (KS == KS_PAGES) fetch_pages_q(p, trow, h, cs, first, last, f);
    for (int jg = jg0; jg <= jg1; ++jg) {
      reset_smem_state<D>(my_grp);
      const int sp0 = jg * p.G, sp1 = sp0 + p.G - 1;
      for (int sp = max(sp0, first / SPLIT); sp <= min(sp1, last / SPLIT); ++sp) {
        reset_state<D>(st);
        const int cb0 = max(sp * SPLIT, first & ~(ATT_KC - 1));
        const int cb1 = min(sp * SPLIT + SPLIT - 1, last);
        for (int kp0 = cb0; kp0 <= cb1; kp0 += ATT_KC) {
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
        if (has) fold_into_smem<D>(my_grp, st);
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
      } else if (has) {
        fold_smem_smem<D>(my_glob, my_grp);
      }
    }
    if (has && !DEC) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = g + 8 * hh;
        const int64_t tok = int64_t(c.x) + tk, head = attn_row_head(r, HPG, h);
        const float l = my_glob[16 * D + 16 + r];
        for (int d = 2 * t; d < D; d += 8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = __fdiv_rn(my_glob[r * D + d + e], l);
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
template <bool QK8>
struct Pf8Smem {
  static constexpr int KB = ATT_KC * (QK8 ? 128 : 256);  // K sub-chunk: e4m3 (QK8) or bf16 rows
  static constexpr int KV = KB + ATT_KC * 128;           // + V e4m3
  static constexpr int BYTES = KV + PF_WARPS * 16 * (128 + 2) * 4;
};
static_assert(Pf8Smem<true>::BYTES == attn_prefill8_smem(true) && Pf8Smem<false>::BYTES == attn_prefill8_smem(false),
              "smem.h attn_prefill8_smem");

// NB blocks of 16 e2m1 codes (2 words each) with e4m3 scale byte b of sc, times mul (a power of two) -> e4m3 16-byte
// chunks chunk0 + b of key row `key` (zeros when !ok)
template <int NB>
__device__ __forceinline__ void store_blocks8(const uint32_t* w, uint32_t sc, float mul, bool ok, uint8_t* dst,
                                              int key, int chunk0) {
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    uint4 o = make_uint4(0, 0, 0, 0);
    if (ok) {
      const uint32_t s2 = f16x2_bcast(e4m3_to_f32((sc >> (8 * b)) & 255) * mul);  // exact in f16
      uint32_t e0[4], e1[4];
      e2m1x8_to_f16x8(w[2 * b], e0);
      e2m1x8_to_f16x8(w[2 * b + 1], e1);
      o.x = f16x2_to_e4m3x2(f16x2_mul(e0[0], s2)) | f16x2_to_e4m3x2(f16x2_mul(e0[1], s2)) << 16;
      o.y = f16x2_to_e4m3x2(f16x2_mul(e0[2], s2)) | f16x2_to_e4m3x2(f16x2_mul(e0[3], s2)) << 16;
      o.z = f16x2_to_e4m3x2(f16x2_mul(e1[0], s2)) | f16x2_to_e4m3x2(f16x2_mul(e1[1], s2)) << 16;
      o.w = f16x2_to_e4m3x2(f16x2_mul(e1[2], s2)) | f16x2_to_e4m3x2(f16x2_mul(e1[3], s2)) << 16;
    }
    *reinterpret_cast<uint4*>(dst + swz8(key, chunk0 + b)) = o;
  }
}

template <bool QK8>
__device__ __forceinline__ void store_pages8(const PageFragQ& f, uint8_t* sk, uint8_t* sv) {
  const int tid = threadIdx.x, key = tid >> 2, qt = tid & 3;
  if constexpr (QK8) store_blocks8<2>(&f.kc.x, f.sc & 0xffffu, F8_K, f.ok, sk, key, qt * 2);
  else store_blocks<2>(&f.kc.x, f.sc & 0xffffu, f.ok, sk, key, qt * 4);
  store_blocks8<2>(&f.vc.x, f.sc >> 16, 1.f, f.ok, sv, key, qt * 2);
}

// attend_chunk with fp8 P V (and fp8 QK^T when QK8): same softmax operations in the same order
template <bool FULL, bool QK8>
__device__ __forceinline__ void attend_chunk8(WarpState<128>& s, const uint32_t (&qa)[QK8 ? 4 : 8][4],
                                              const uint8_t* sk, const uint8_t* sv, const bool (&vis)[8][2][2],
                                              float scale) {
  constexpr int D = 128;
  const int lane = threadIdx.x & 31;
  float sc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
  if constexpr (QK8) {
#pragma unroll
    for (int np = 0; np < 4; ++np)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t r[4];
        ldmatrix_x4(r, sk + swz8(f8_k_key(np, lane), f8_k_chunk(kk, lane)));
        mma_e4m3(sc[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[0], r[1]);
        mma_e4m3(sc[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], r[2], r[3]);
      }
  } else {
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
    alpha[h] = s.m[h] == -INFINITY ? 0.f : expf(s.m[h] - mnew[h]);
  }
  float psum[2] = {0.f, 0.f};
  uint32_t pa[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};  // P as the A operand of 2 k32 steps (f8_pv_key order)
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    float pv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = i >> 1;
      pv[i] = (live[h] && sc[nt][i] != -INFINITY) ? expf(sc[nt][i] - mnew[h]) : 0.f;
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
      s.l[h] = __fadd_rn(__fmul_rn(s.l[h], alpha[h]), psum[h]);
      s.m[h] = mnew[h];
    }
  }
#pragma unroll
  for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (live[i >> 1]) s.o[nd][i] = __fmul_rn(s.o[nd][i], alpha[i >> 1]);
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
  const int32_t* trow = p.tbl + int64_t(p.row_slot[c.x]) * p.tbl_stride;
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
      if (has) fold_smem_smem<D>(my_glob, my_grp);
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
  const uint32_t tm = TREE && p.tmask != nullptr ? uint32_t(p.tmask[c.x]) : 0u;  // tree spec: coop's remap
  const int tanchor = TREE && tm ? qpos - (__popc(tm) - 1) : 0x7fffffff;
  const int32_t* trow_g = p.tbl + int64_t(p.row_slot[c.x]) * p.tbl_stride;
  const int pg0 = cs / PAGE;
  {
    const int32_t* trow = p.tbl + int64_t(p.row_slot[c.x]) * p.tbl_stride;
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
      const int64_t base = (sl * p.Gl + p.glayer) * p.nkv + h;
      cp_async16_z(raw + kv * 4096 + key * 64 + ch * 16, (kv ? p.pv : p.pk) + (ok ? base * 64 + ch * 16 : 0), ok);
    }
    {
      const int kv = tid >> 6, key = tid & 63, kp = kp0 + key;
      const bool ok = kp >= first && kp <= last;
      const int64_t sl = TREE && ok && kp >= tanchor ? page_slot(trow_g, tree_key(kp, qpos, tm)) : slot0 + key;
      const int64_t base = (sl * p.Gl + p.glayer) * p.nkv + h;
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
  if (!p.early) pdl_launch();
}

}  // namespace mg
