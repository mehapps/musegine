// #5 glue (embedding + norm, pre-norm, pre-norm + act-quant, post-norm + edit + residual, edit partials, the down
// GEMM's act-quant) and #12 KV writes / copies, plus the #2a q|k|v|gate epilogue. One CTA of 256 threads per row:
// thread j holds elements j + 256 i (the R256 lane layout), so every row reduction is kref.rowsum's order.
#pragma once
#include "common.cuh"

namespace mg {

template <int EPT>
struct RowRegs {
  float v[EPT];
};

template <int EPT>
__device__ __forceinline__ float lane_sumsq(const float (&v)[EPT]) {
  float s = __fmul_rn(v[0], v[0]);
#pragma unroll
  for (int i = 1; i < EPT; ++i) s = __fadd_rn(s, __fmul_rn(v[i], v[i]));
  return s;
}

// x [T, H] -> h = (x r) gain, the three outputs of the pre-norm family (kref.prenorm / prenorm_quant)
struct NormOut {
  __nv_bfloat16* h;   // prenorm: bf16 [T, H]
  uint8_t* codes;     // prenorm_quant: u8 [T, H/2]
  uint8_t* scales;    // e4m3 [T, H/16]
  float* gs;          // fp32 [T]
  float* hf;          // MODE 3: fp32 [T, H]
};

template <int EPT, int MODE>  // MODE 1: bf16 h, 2: NVFP4 act-quant, 3: fp32 h; g[i] = gain[j + 256 i]
__device__ __forceinline__ void norm_out_g(const float (&x)[EPT], const float (&g)[EPT], float eps, int64_t row,
                                           const NormOut& o, float* sm) {
  constexpr int H = 256 * EPT;
  const int j = threadIdx.x;
  float r = rms_r(tree256(lane_sumsq(x), sm), float(H), eps);
  float h[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) h[i] = __fmul_rn(__fmul_rn(x[i], r), g[i]);
  if constexpr (MODE == 1) {
#pragma unroll
    for (int i = 0; i < EPT; ++i) o.h[row * H + j + 256 * i] = __float2bfloat16_rn(h[i]);
  } else if constexpr (MODE == 3) {
#pragma unroll
    for (int i = 0; i < EPT; ++i) o.hf[row * H + j + 256 * i] = h[i];
  } else {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) a = fmaxf(a, fabsf(h[i]));
    a = warp_max(a);
    if ((j & 31) == 0) sm[j >> 5] = a;
    __syncthreads();
    a = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
    __syncthreads();
    const float gs = act_scale(a);
    if (j == 0) o.gs[row] = gs;
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
      uint8_t sc;
      uint32_t c = quant16_lane(h[i], gs, &sc);
      uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
      int64_t e = int64_t(256) * i + j;
      if ((j & 1) == 0) o.codes[row * (H / 2) + e / 2] = uint8_t(c | (hi << 4));
      if ((j & 15) == 0) o.scales[row * (H / 16) + e / 16] = sc;
    }
  }
}

template <int EPT, int MODE>
__device__ __forceinline__ void norm_out(const float (&x)[EPT], const float* __restrict__ gain, float eps, int64_t row,
                                         const NormOut& o, float* sm) {
  float g[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) g[i] = gain[threadIdx.x + 256 * i];
  norm_out_g<EPT, MODE>(x, g, eps, row, o, sm);
}

// ------------------------------------------------------------------------------------------- #5 embedding + norm
// ids int32 [T] (device); table codes u8 [V, H/2], scales e4m3 [V, H/16]; -> x fp32 [T, H] (kref.embed_rows).
// ids < 0 rows are left untouched (media rows, written by the ViT path).
template <int EPT>
__global__ void __launch_bounds__(256) embed_rows_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ codes,
                                                         const uint8_t* __restrict__ scales, float ws2, float eps,
                                                         float* __restrict__ x) {
  constexpr int H = 256 * EPT;
  __shared__ float sm[264];
  pdl_wait();
  const int64_t row = blockIdx.x;
  const int id = ids[row];
  if (id < 0) return;
  const int j = threadIdx.x;
  const uint8_t* c = codes + int64_t(id) * (H / 2);
  const uint8_t* s = scales + int64_t(id) * (H / 16);
  float e[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    int k = j + 256 * i;
    uint32_t code = (c[k / 2] >> (4 * (k & 1))) & 15;
    e[i] = __fmul_rn(__fmul_rn(e2m1_dev(code), e4m3_to_f32(s[k / 16])), ws2);
  }
  float r = rms_r(tree256(lane_sumsq(e), sm), float(H), eps);
  pdl_launch();
#pragma unroll
  for (int i = 0; i < EPT; ++i) x[row * H + j + 256 * i] = __fmul_rn(e[i], r);
}

// ------------------------------------------------------------------------------- #5 pre-norm / pre-norm + quant
template <int EPT, int MODE>
__global__ void __launch_bounds__(256) prenorm_kernel(const float* __restrict__ x, const float* __restrict__ gain, float eps,
                                                      NormOut o) {
  constexpr int H = 256 * EPT;
  __shared__ float sm[264];
  pdl_wait();
  const int64_t row = blockIdx.x;
  float v[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = x[row * H + threadIdx.x + 256 * i];
  pdl_launch();
  norm_out<EPT, MODE>(v, gain, eps, row, o, sm);
}

// --------------------------------------------------------------------- #5 post-norm + edit + residual (+ next norm)
// x fp32 [T, H] (in place), y fp32 [T, H]; edit: v fp32 [H] (null: none), s; cparts fp32 [T, H/128] or null (then
// the partials are computed here from y in kref.edit_partials' order, bit-identical); gain fp32 [H]; z_out optional.
// NEXT: 0 none, 1 the next pre-norm (bf16), 2 the next pre-norm + act-quant, with gain2 / eps2.
struct PostArgs {
  float* x;
  const float* y;
  const float* v;
  const float* cparts;
  float s;
  const float* gain;
  float eps;
  float* z;
  const float* gain2;
  float eps2;
  NormOut next;
  int early;  // (v2) launch_dependents right after the PDL wait
};

template <int EPT, int NEXT>
__global__ void __launch_bounds__(256) post_edit_residual_kernel(PostArgs p) {
  constexpr int H = 256 * EPT, NP = H / PART;
  __shared__ float sm[264];
  __shared__ float parts[NP];
  const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
  const int64_t row = blockIdx.x;
  pdl_wait();
  const float* yr = p.y + row * H;
  float y[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) y[i] = yr[j + 256 * i];
  if (p.v != nullptr) {
    if (p.cparts != nullptr) {
      for (int q = j; q < NP; q += 256) parts[q] = p.cparts[row * NP + q];
    } else {
      for (int q = warp; q < NP; q += 8) {
        float4 yy = *reinterpret_cast<const float4*>(yr + q * PART + 4 * lane);
        float4 vv = *reinterpret_cast<const float4*>(p.v + q * PART + 4 * lane);
        float a = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(yy.x, vv.x), __fmul_rn(yy.y, vv.y)), __fmul_rn(yy.z, vv.z)),
                            __fmul_rn(yy.w, vv.w));
        a = tree32(a);
        if (lane == 0) parts[q] = a;
      }
    }
    __syncthreads();
    float c = parts[0];
    for (int q = 1; q < NP; ++q) c = __fadd_rn(c, parts[q]);
    const float t = __fmul_rn(p.s, c);
#pragma unroll
    for (int i = 0; i < EPT; ++i) y[i] = __fsub_rn(y[i], __fmul_rn(t, p.v[j + 256 * i]));
  }
  float r = rms_r(tree256(lane_sumsq(y), sm), float(H), p.eps);
  float xn[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    int64_t k = row * H + j + 256 * i;
    float z = __fmul_rn(__fmul_rn(y[i], r), p.gain[j + 256 * i]);
    xn[i] = __fadd_rn(p.x[k], z);
    p.x[k] = xn[i];
    if (p.z != nullptr) p.z[k] = z;
  }
  pdl_launch();
  if constexpr (NEXT != 0) norm_out<EPT, NEXT>(xn, p.gain2, p.eps2, row, p.next, sm);
}

// perf round 1: the same arithmetic with its loads batched. The old kernel's loads sat between stores through
// pointers the compiler can't disambiguate (x / z / gain / v), so each of its ~26 per-thread x loads (and the edit
// partials' 7) paid a full L2 round trip in sequence (~18 us at T = 1). Here the per-layer constants (gain, v, the
// next norm's gain) load before the PDL wait, every row load is issued before the first store, y goes to shared
// memory once for the edit partials, and the next kernel is released right after the wait (its weights stream
// during this one). Same per-element operations in the same order: bit-identical (window: glue v1 == v2 check).
template <int EPT, int NEXT>
__global__ void __launch_bounds__(256) post_edit_residual_v2_kernel(PostArgs p) {
  constexpr int H = 256 * EPT, NP = H / PART, QW = (NP + 7) / 8;
  __shared__ float sm[264];
  __shared__ float parts[NP];
  __shared__ __align__(16) float ys[H];
  const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
  const int64_t row = blockIdx.x;
  const bool edit = p.v != nullptr, own_parts = edit && p.cparts == nullptr;
  float g[EPT], vr[EPT], g2[EPT];
  float4 vt[QW];
#pragma unroll
  for (int i = 0; i < EPT; ++i) g[i] = __ldg(p.gain + j + 256 * i);
  if (edit) {
#pragma unroll
    for (int i = 0; i < EPT; ++i) vr[i] = __ldg(p.v + j + 256 * i);
    if (own_parts) {
#pragma unroll
      for (int k = 0; k < QW; ++k) {
        const int q = warp + 8 * k;
        vt[k] = q < NP ? __ldg(reinterpret_cast<const float4*>(p.v + q * PART + 4 * lane)) : make_float4(0, 0, 0, 0);
      }
    }
  }
  if constexpr (NEXT != 0) {
#pragma unroll
    for (int i = 0; i < EPT; ++i) g2[i] = __ldg(p.gain2 + j + 256 * i);
  }
  pdl_wait();
  if (p.early) pdl_launch();
  const float* yr = p.y + row * H;
  float* xr = p.x + row * H;
  float y[EPT], xo[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) y[i] = yr[j + 256 * i];
#pragma unroll
  for (int i = 0; i < EPT; ++i) xo[i] = xr[j + 256 * i];
  if (edit) {
    if (!own_parts) {
      for (int q = j; q < NP; q += 256) parts[q] = p.cparts[row * NP + q];
    } else {
#pragma unroll
      for (int i = 0; i < EPT; ++i) ys[j + 256 * i] = y[i];
      __syncthreads();
#pragma unroll
      for (int k = 0; k < QW; ++k) {
        const int q = warp + 8 * k;
        if (q < NP) {
          const float4 yy = *reinterpret_cast<const float4*>(ys + q * PART + 4 * lane), vv = vt[k];
          float a = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(yy.x, vv.x), __fmul_rn(yy.y, vv.y)), __fmul_rn(yy.z, vv.z)),
                              __fmul_rn(yy.w, vv.w));
          a = tree32(a);
          if (lane == 0) parts[q] = a;
        }
      }
    }
    __syncthreads();
    float c = parts[0];
#pragma unroll
    for (int q = 1; q < NP; ++q) c = __fadd_rn(c, parts[q]);
    const float t = __fmul_rn(p.s, c);
#pragma unroll
    for (int i = 0; i < EPT; ++i) y[i] = __fsub_rn(y[i], __fmul_rn(t, vr[i]));
  }
  float r = rms_r(tree256(lane_sumsq(y), sm), float(H), p.eps);
  float xn[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) xn[i] = __fadd_rn(xo[i], __fmul_rn(__fmul_rn(y[i], r), g[i]));
#pragma unroll
  for (int i = 0; i < EPT; ++i) xr[j + 256 * i] = xn[i];
  if (p.z != nullptr) {
#pragma unroll
    for (int i = 0; i < EPT; ++i) p.z[row * H + j + 256 * i] = __fmul_rn(__fmul_rn(y[i], r), g[i]);
  }
  if (!p.early) pdl_launch();
  if constexpr (NEXT != 0) norm_out_g<EPT, NEXT>(xn, g2, p.eps2, row, p.next, sm);
}

// --------------------------------------------------------------------------------- edit partials (kref, standalone)
// y fp32 [T, H], v [H] -> parts [T, H/128]; grid (T, H/128), one warp per tile.
__global__ void __launch_bounds__(32) edit_partials_kernel(const float* __restrict__ y, const float* __restrict__ v, int H,
                                                           float* __restrict__ parts) {
  pdl_wait();
  const int lane = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int q = blockIdx.y;
  float4 yy = *reinterpret_cast<const float4*>(y + row * H + q * PART + 4 * lane);
  float4 vv = *reinterpret_cast<const float4*>(v + q * PART + 4 * lane);
  float a = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(yy.x, vv.x), __fmul_rn(yy.y, vv.y)), __fmul_rn(yy.z, vv.z)),
                      __fmul_rn(yy.w, vv.w));
  a = tree32(a);
  if (lane == 0) parts[row * (H / PART) + q] = a;
}

// ------------------------------------------------------------------------------- #1b down-GEMM act-quant
// m bf16 [T, F], amax [T, F/128] -> codes [T, F/2], scales [T, F/16], gs [T] (kref.down_act_quant)
// perf round 1: grid (T, Y); every CTA of a row redoes the (exact, order-free) amax max and quantizes blocks
// y * 256 + j, + 256 Y, ... (v1: Y = 1, release at the end). Bit-identical for any Y.
__global__ void __launch_bounds__(256) down_act_quant_kernel(const __nv_bfloat16* __restrict__ m, const float* __restrict__ amax,
                                                             int F, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                             float* __restrict__ gs_out, int early) {
  __shared__ float sm[8];
  pdl_wait();
  if (early) pdl_launch();
  const int64_t row = blockIdx.x;
  const int j = threadIdx.x;
  float a = 0.f;
  for (int q = j; q < F / PART; q += 256) a = fmaxf(a, amax[row * (F / PART) + q]);
  a = warp_max(a);
  if ((j & 31) == 0) sm[j >> 5] = a;
  __syncthreads();
  a = sm[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) a = fmaxf(a, sm[w]);
  const float gs = act_scale(a);
  if (j == 0 && blockIdx.y == 0) gs_out[row] = gs;
  for (int b = blockIdx.y * 256 + j; b < F / 16; b += 256 * gridDim.y) {
    const uint4* src = reinterpret_cast<const uint4*>(m + row * F + b * 16);
    uint4 u0 = src[0], u1 = src[1];
    const __nv_bfloat16* hv0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
    const __nv_bfloat16* hv1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
    float xv[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xv[i] = __bfloat162float(hv0[i]);
      xv[8 + i] = __bfloat162float(hv1[i]);
    }
    uint32_t c[2];
    uint8_t sc = quant16_thread(xv, gs, c);
    *reinterpret_cast<uint2*>(codes + row * (F / 2) + b * 8) = make_uint2(c[0], c[1]);
    scales[row * (F / 16) + b] = sc;
  }
  if (!early) pdl_launch();
}

// ------------------------------------------------------------------- #2a q|k|v|gate epilogue + #12 KV write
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
  // dense outputs (optional)
  float *k_out, *v_out;
  __nv_bfloat16 *k_scr, *v_scr;
  uint8_t *kq_out, *kqs_out, *vq_out, *vqs_out;  // dense NVFP4 rows [T, nkv, 64] / [T, nkv, 8]
  int early;  // launch_dependents right after the PDL wait
};

// perf round 1: grid (T, Y): CTA y takes heads 8 y + warp (+ 8 Y ...) and gate elements y 256 + j (+ 256 Y ...),
// gate loads batched 4 deep (v1: Y = 1). Per-element work unchanged: bit-identical for any Y.
__global__ void __launch_bounds__(256) qkvg_post_kernel(QkvgArgs p) {
  constexpr int HD = 128;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int64_t row = blockIdx.x;
  const int nq = p.nh, nk = p.nkv, W = (p.nh + 2 * p.nkv) * HD + p.nh * HD;
  pdl_wait();
  if (p.early) pdl_launch();
  const float* a = p.acc + row * W;
  const int32_t pos = p.pos[row];
  const int32_t wpos = pos + (p.row_flags != nullptr ? (p.row_flags[row] >> 8) & 63 : 0);  // K / V write position
  float cs[2], sn[2];
  if (p.inv != nullptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      float ang = __fmul_rn(float(pos), p.inv[lane + 32 * u]);
      sincos_rope(ang, &sn[u], &cs[u]);
    }
  }
  for (int hh = blockIdx.y * 8 + warp; hh < nq + 2 * nk; hh += 8 * gridDim.y) {
    float e[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) e[u] = a[hh * HD + lane + 32 * u];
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
      continue;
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
        int64_t base = (slot * p.G + p.glayer) * nk + h;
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
  // gate: bf16 cast of the last nh * 128 columns
  const float* ga = a + (nq + 2 * nk) * HD;
  const int gstep = 256 * gridDim.y;
  for (int i0 = blockIdx.y * 256 + threadIdx.x; i0 < nq * HD; i0 += 4 * gstep) {
    float gv[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) gv[u] = i0 + u * gstep < nq * HD ? ga[i0 + u * gstep] : 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u)
      if (i0 + u * gstep < nq * HD) p.gate[row * nq * HD + i0 + u * gstep] = __float2bfloat16_rn(gv[u]);
  }
  if (!p.early) pdl_launch();
}

// prefill sliding rows -> ring, AFTER the chunk's attention (kref.kv_ring_write; ARCHITECTURE §5): a chunk row i
// lands on position ps0 + i - R, which earlier rows of the same chunk may still need, so prefill rows never write the
// ring in qkvg_post (row_flags bit 0 clear) and are copied from scratch here instead (bit 1: the last min(T, R) rows).
// k_scr / v_scr bf16 [T, nkv, 128]; one CTA per row.
__global__ void scratch_to_ring_kernel(const __nv_bfloat16* __restrict__ k_scr, const __nv_bfloat16* __restrict__ v_scr,
                                       const int32_t* __restrict__ pos, const int32_t* __restrict__ row_slot,
                                       const int32_t* __restrict__ row_flags, int nkv, __nv_bfloat16* __restrict__ ring,
                                       int R, int SW, int layer) {
  pdl_wait();
  const int64_t row = blockIdx.x;
  if (row_flags[row] & 2) {
    const int64_t base = ((int64_t(row_slot[row]) * R + ring_slot(pos[row], R)) * SW + layer) * 2 * nkv * 128;
    const int n = nkv * 128 / 8;  // 16-byte chunks per k (or v) row
    for (int i = threadIdx.x; i < 2 * n; i += blockDim.x) {
      const int kv = i / n, c = i % n;
      const uint4* src = reinterpret_cast<const uint4*>((kv ? v_scr : k_scr) + row * nkv * 128) + c;
      reinterpret_cast<uint4*>(ring + base + int64_t(kv) * nkv * 128)[c] = *src;
    }
  }
  pdl_launch();
}

// --------------------------------------------------------------------------------- #12 standalone KV quant / copies
// k / v fp32 [T, nkv, 128] -> NVFP4 rows (kref.kv_page_write); one warp per (row, head, k|v)
__global__ void __launch_bounds__(32) kv_quant_rows_kernel(const float* __restrict__ k, const float* __restrict__ v, int nkv,
                                                           uint8_t* kc, uint8_t* ks, uint8_t* vc, uint8_t* vs) {
  pdl_wait();
  const int lane = threadIdx.x;
  const int64_t rh = blockIdx.x;  // row * nkv + head
  const int kvi = blockIdx.y;
  const float* src = (kvi ? v : k) + rh * 128;
  uint8_t* oc = (kvi ? vc : kc) + rh * 64;
  uint8_t* os = (kvi ? vs : ks) + rh * 8;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    uint8_t sc;
    uint32_t c = quant16_lane(src[lane + 32 * u], 1.0f, &sc);
    uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
    int el = lane + 32 * u;
    if ((lane & 1) == 0) oc[el / 2] = uint8_t(c | (hi << 4));
    if ((lane & 15) == 0) os[el / 16] = sc;
  }
}

// copy `rows` ring rows (row_bytes each) between a ring [R, row] and a dense window [rows, row]:
// dir 0 (snapshot): win[i] = ring[(P - rows + i) % R]; dir 1 (restore): the inverse (kref.snapshot_copy / restore)
__global__ void ring_window_copy_kernel(uint8_t* ring, uint8_t* win, int64_t P, int rows, int R, int64_t row_bytes,
                                        int dir) {
  pdl_wait();
  const int64_t i = blockIdx.x;
  int64_t slot = ring_slot(P - rows + i, R);
  const uint4* src = reinterpret_cast<const uint4*>(dir == 0 ? ring + slot * row_bytes : win + i * row_bytes);
  uint4* dst = reinterpret_cast<uint4*>(dir == 0 ? win + i * row_bytes : ring + slot * row_bytes);
  for (int64_t b = threadIdx.x; b < row_bytes / 16; b += blockDim.x) dst[b] = src[b];
  pdl_launch();
}

}  // namespace mg
