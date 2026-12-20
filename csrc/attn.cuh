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
template <int D, int QM, int KS>
__device__ __forceinline__ void load_kv(const AttnArgs& p, int4 c, int h, int64_t kp0, KeyRange kr, uint8_t* sk,
                                        uint8_t* sv) {
  const int tid = threadIdx.x;
  if constexpr (KS == KS_PAGES) {
    static_assert(D == 128, "pages hold head_dim 128");
    // thread -> (key, half): 64 keys x 2 halves of 64 elements = 128 threads
    const int key = tid >> 1, hf = tid & 1;
    const int64_t kp = kp0 + key;
    uint4 kc[2], vc[2];
    uint32_t ksc = 0, vsc = 0;
    const bool ok = kp >= kr.first && kp <= kr.last;
    if (ok) {
      int64_t slot = page_slot(p.tbl + int64_t(p.row_slot[c.x]) * p.tbl_stride, kp);
      int64_t base = (slot * p.Gl + p.glayer) * p.nkv + h;
      const uint4* kq = reinterpret_cast<const uint4*>(p.pk + base * 64 + hf * 32);
      const uint4* vq = reinterpret_cast<const uint4*>(p.pv + base * 64 + hf * 32);
      kc[0] = kq[0]; kc[1] = kq[1]; vc[0] = vq[0]; vc[1] = vq[1];
      ksc = *reinterpret_cast<const uint32_t*>(p.pks + base * 8 + hf * 4);
      vsc = *reinterpret_cast<const uint32_t*>(p.pvs + base * 8 + hf * 4);
    }
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
      const uint4* cc = kv ? vc : kc;
      uint32_t sc = kv ? vsc : ksc;
      uint8_t* dst = kv ? sv : sk;
#pragma unroll
      for (int b = 0; b < 4; ++b) {  // 4 blocks of 16 elements = 2 chunks of 8 bf16 each
        uint32_t w0 = (&cc[b >> 1].x)[(b & 1) * 2], w1 = (&cc[b >> 1].x)[(b & 1) * 2 + 1];
        uint32_t s2 = bf16x2_bcast(e4m3_to_f32((sc >> (8 * b)) & 255));
        uint32_t e0[4], e1[4];
        e2m1x8_to_bf16x8(w0, e0);
        e2m1x8_to_bf16x8(w1, e1);
        uint4 o0, o1;
        if (ok) {
          o0 = make_uint4(bf16x2_mul(e0[0], s2), bf16x2_mul(e0[1], s2), bf16x2_mul(e0[2], s2), bf16x2_mul(e0[3], s2));
          o1 = make_uint4(bf16x2_mul(e1[0], s2), bf16x2_mul(e1[1], s2), bf16x2_mul(e1[2], s2), bf16x2_mul(e1[3], s2));
        } else {
          o0 = o1 = make_uint4(0, 0, 0, 0);
        }
        int chunk = hf * 8 + 2 * b;
        *reinterpret_cast<uint4*>(dst + swz(key, chunk)) = o0;
        *reinterpret_cast<uint4*>(dst + swz(key, chunk + 1)) = o1;
      }
    }
  } else {
    constexpr int CH = D / 8;  // 16-byte chunks per key row
    for (int i = tid; i < ATT_KC * CH * 2; i += ATT_WARPS * 32) {
      const int kv = i / (ATT_KC * CH), key = (i / CH) % ATT_KC, ch = i % CH;
      const int64_t kp = kp0 + key;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kp >= kr.first && kp <= kr.last) {
        const __nv_bfloat16* src;
        if constexpr (KS == KS_RING) {
          const int64_t ps0 = p.pos[c.z];  // the sequence's first row position in this step
          if (p.k_scr != nullptr && kp >= ps0) {
            src = (kv ? p.v_scr : p.k_scr) + ((c.z + (kp - ps0)) * p.nkv + h) * D;
          } else {
            src = p.ring + ((((int64_t(p.row_slot[c.x]) * p.R + ring_slot(kp, p.R)) * p.SW + p.layer) * 2 + kv) *
                                p.nkv + h) * D;
          }
        } else {
          src = (kv ? p.vg : p.kg) + (int64_t(p.idx[c.z + kp]) * p.nkv + h) * D;
        }
        v = *reinterpret_cast<const uint4*>(src + ch * 8);
      }
      *reinterpret_cast<uint4*>((kv ? sv : sk) + swz(key, ch)) = v;
    }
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

// fold a frag-held state (ms, ls, os) into a smem state (lane-owned elements; m / l written by lane t == 0)
template <int D>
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
        float* x = so + (g + 8 * h) * D + 8 * nd + 2 * t + e;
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

// one 64-key sub-chunk for one warp's 16 rows: online update of the split state
template <int D>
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
      float v = vis[nt][i & 1][i >> 1] ? __fmul_rn(sc[nt][i], scale) : -INFINITY;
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
    if (direct) reset_smem_state<D>(my_glob);  // decode launches carry no row-state region
    WarpState<D> st;
    for (int64_t jg = jg0; jg <= jg1; ++jg) {
      reset_smem_state<D>(my_grp);
      const int64_t sp0 = jg * p.G, sp1 = sp0 + p.G - 1;
      for (int64_t sp = max(sp0, split_of(kr.first)); sp <= min(sp1, split_of(kr.last)); ++sp) {
        reset_state<D>(st);
        const int64_t cb0 = max(sp * SPLIT, kr.first & ~int64_t(ATT_KC - 1));
        const int64_t cb1 = min(sp * SPLIT + SPLIT - 1, kr.last);
        for (int64_t kp0 = cb0; kp0 <= cb1; kp0 += ATT_KC) {
          __syncthreads();  // previous chunk fully consumed
          load_kv<D, QM, KS>(p, c, h, kp0, kr, sk, sv);
          __syncthreads();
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
            attend_chunk<D>(st, qa, sk, sv, vis, p.scale);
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
template <int D>
__global__ void __launch_bounds__(D) attn_combine_kernel(AttnArgs p, const int32_t* row_cta) {
  pdl_wait();
  const int64_t tok = blockIdx.x;
  const int head = blockIdx.y, d = threadIdx.x;
  const int4 c = p.cta[row_cta[tok]];
  const KeyRange kr = cta_keys<D, QM_GQA, KS_PAGES>(p, c);
  // groups past J were never computed (the engine sizes J for its longest context); never read past the slots
  const int n = min(int(group_of(kr.last, p.G) - group_of(kr.first, p.G)) + 1, p.J);
  float m = -INFINITY, l = 0.f, o = 0.f;
  const int64_t base = (tok * p.nh + head) * p.J;
  for (int j = 0; j < n; ++j) {
    float ms = p.part_ml[(base + j) * 2], ls = p.part_ml[(base + j) * 2 + 1], os = p.part_o[(base + j) * D + d];
    float a, b;
    fold_ml(m, l, ms, ls, a, b);
    o = __fadd_rn(__fmul_rn(o, a), __fmul_rn(os, b));
  }
  float v = __fdiv_rn(o, l);
  int64_t oi = (tok * p.nh + head) * D + d;
  if (p.gate != nullptr) {
    float gt = __bfloat162float(p.gate[oi]);
    v = __fmul_rn(v, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gt))));
  }
  p.out[oi] = __float2bfloat16_rn(v);
  pdl_launch();
}

}  // namespace mg
