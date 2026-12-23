// #2a q|k|v|gate epilogue + #12 KV write, the per-head part: used by glue.cuh's qkvg_post_kernel and by decode r5's
// fused q|k|v|gate GEMM (ops_gemm.cu w4a16_qkvg). Device functions only (no kernels): safe to include in several
// translation units.
#pragma once
#include "common.cuh"

namespace mg {

// acc fp32 [T, (nh + 2 nkv) 128 + nh 128] -> q bf16 [T, nh, 128], gate bf16 [T, nh 128]; k / v go to the sliding
// ring (bf16, slot pos % R, rows flagged in row_flags bit 0) or the global pages (NVFP4, global scale 1), and
// optionally to dense outputs (k / v fp32 [T, nkv, 128] for tests, scratch bf16 [T, nkv, 128] for prefill).
struct QkvgArgs {
  const float* acc;
  int T, nh, nkv;
  float qk_scale, eps;
  const float* inv;          // RoPE inverse frequencies fp32 [64] (host table); null: NoPE (global layers)
  const int32_t* pos;        // [T]
  const int32_t* row_slot;   // [T] sequence slot (ring / page-table row)
  const int32_t* row_flags;  // [T] bit 0: write the ring row here (decode / verify rows only; prefill rows go
                             // through scratch_to_ring after attention); null: all. Bits 8-13 (tree spec): the
                             // row's K / V go to position pos + this (index.h tree_key), its RoPE stays at pos
  __nv_bfloat16* q;
  __nv_bfloat16* gate;
  // sliding
  __nv_bfloat16* ring;       // [S, R, SW, 2, nkv, 128]
  int R, SW, layer;
  // global
  uint8_t *pk, *pks, *pv, *pvs;  // pool [slots, G, nkv, 64] / [slots, G, nkv, 8]
  const int32_t* tbl;        // page tables int32 [S, tbl_stride]
  int tbl_stride, G, glayer;
  int lmaj;                  // decode attn r7: layer-major pool (index.h kv_row)
  // dense outputs (optional)
  float *k_out, *v_out;
  __nv_bfloat16 *k_scr, *v_scr;
  uint8_t *kq_out, *kqs_out, *vq_out, *vqs_out;  // dense NVFP4 rows [T, nkv, 64] / [T, nkv, 8]
  int early;  // launch_dependents right after the PDL wait
};

// RoPE angles of this lane's two rotate-half pairs at position pos (sliding layers; inv null: none)
__device__ __forceinline__ void qkvg_rope(const QkvgArgs& p, int32_t pos, int lane, float (&cs)[2], float (&sn)[2]) {
  if (p.inv != nullptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      float ang = __fmul_rn(float(pos), p.inv[lane + 32 * u]);
      sincos_rope(ang, &sn[u], &cs[u]);
    }
  }
}

// One warp: head hh (q, k or v) of row `row` from its 128 fp32 accumulators a[hh 128 ..] (row base a). CG: the
// accumulators were written by other CTAs of this kernel (decode r5's fused GEMM epilogue): read through L2.
template <bool CG>
__device__ __forceinline__ void qkvg_head(const QkvgArgs& p, int64_t row, int hh, int lane, const float* a,
                                          int32_t wpos, const float (&cs)[2], const float (&sn)[2]) {
  constexpr int HD = 128;
  const int nq = p.nh, nk = p.nkv;
  float e[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) e[u] = CG ? __ldcg(a + hh * HD + lane + 32 * u) : a[hh * HD + lane + 32 * u];
  const bool is_v = hh >= nq + nk;
  if (!is_v) {
    float ss = __fmul_rn(e[0], e[0]);
#pragma unroll
    for (int u = 1; u < 4; ++u) ss = __fadd_rn(ss, __fmul_rn(e[u], e[u]));
    float r = rms_r(tree32(ss), float(HD), p.eps);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      e[u] = __fmul_rn(e[u], r);
      if (hh < nq) e[u] = __fmul_rn(e[u], p.qk_scale);
    }
    if (p.inv != nullptr) {  // NEOX rotate-half: (e0, e2) and (e1, e3) are the pairs (i, i + 64)
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        float x1 = e[u], x2 = e[u + 2];
        e[u] = __fadd_rn(__fmul_rn(x1, cs[u]), -__fmul_rn(x2, sn[u]));
        e[u + 2] = __fadd_rn(__fmul_rn(x2, cs[u]), __fmul_rn(x1, sn[u]));
      }
    }
  }
  if (hh < nq) {
#pragma unroll
    for (int u = 0; u < 4; ++u) p.q[(row * nq + hh) * HD + lane + 32 * u] = __float2bfloat16_rn(e[u]);
    return;
  }
  const int kv = is_v ? 1 : 0, h = hh - nq - kv * nk;
  if (p.k_out != nullptr) {
    float* d = (kv ? p.v_out : p.k_out) + (row * nk + h) * HD;
#pragma unroll
    for (int u = 0; u < 4; ++u) d[lane + 32 * u] = e[u];
  }
  if (p.k_scr != nullptr) {
    __nv_bfloat16* d = (kv ? p.v_scr : p.k_scr) + (row * nk + h) * HD;
#pragma unroll
    for (int u = 0; u < 4; ++u) d[lane + 32 * u] = __float2bfloat16_rn(e[u]);
  }
  if (p.ring != nullptr && (p.row_flags == nullptr || (p.row_flags[row] & 1))) {
    int64_t rs = ring_slot(wpos, p.R);
    __nv_bfloat16* d = p.ring + ((((int64_t(p.row_slot[row]) * p.R + rs) * p.SW + p.layer) * 2 + kv) * nk + h) * HD;
#pragma unroll
    for (int u = 0; u < 4; ++u) d[lane + 32 * u] = __float2bfloat16_rn(e[u]);
  }
  if (p.pk != nullptr || p.kq_out != nullptr) {
    // NVFP4, global scale 1.0, blocks of 16 along head_dim: element lane + 32 u is in block 2 u + lane / 16
    uint8_t* dc = nullptr;
    uint8_t* ds = nullptr;
    uint8_t* oc = nullptr;
    uint8_t* os = nullptr;
    if (p.pk != nullptr) {
      int64_t slot = page_slot(p.tbl + int64_t(p.row_slot[row]) * p.tbl_stride, wpos);
      int64_t base = kv_row(slot, p.G, p.glayer, p.lmaj) * nk + h;
      dc = (kv ? p.pv : p.pk) + base * 64;
      ds = (kv ? p.pvs : p.pks) + base * 8;
    }
    if (p.kq_out != nullptr) {
      oc = (kv ? p.vq_out : p.kq_out) + (row * nk + h) * 64;
      os = (kv ? p.vqs_out : p.kqs_out) + (row * nk + h) * 8;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint8_t sc;
      uint32_t c = quant16_lane(e[u], 1.0f, &sc);
      uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
      int el = lane + 32 * u;
      if ((lane & 1) == 0) {
        if (dc) dc[el / 2] = uint8_t(c | (hi << 4));
        if (oc) oc[el / 2] = uint8_t(c | (hi << 4));
      }
      if ((lane & 15) == 0) {
        if (ds) ds[el / 16] = sc;
        if (os) os[el / 16] = sc;
      }
    }
  }
}

__device__ __forceinline__ int32_t qkvg_wpos(const QkvgArgs& p, int64_t row, int32_t pos) {  // K / V write position
  return pos + (p.row_flags != nullptr ? (p.row_flags[row] >> 8) & 63 : 0);
}

}  // namespace mg
