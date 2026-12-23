// #11 DFlash-2 drafter pieces (kref drafter_conv, drafter_qk, drafter_embed, drafter_head / selector_top,
// codebook_scores). The drafter's linears are the #2 / #7 W4A16 GEMMs at T = 16 rows per anchor, its attention is
// attn_kernel's drafter mode (4 q heads per kv head, block visibility), its RMSNorms are prenorm with gain w.
#pragma once
#include "common.cuh"
#include "select.cuh"

namespace mg {

// out_i = c_i0 y_i + c_i1 y_(i-1) (y_(i-1) = 0 on each block's first row), c_ij[ch] = base[j, ch] + delta[i, j, ch/16]
__global__ void drafter_conv_kernel(const float* __restrict__ y, const float* __restrict__ delta, int64_t ds0,
                                    int64_t ds1, int64_t ds2, const float* __restrict__ base, int64_t bs0, int64_t bs1,
                                    int n, int H, int group, int rows, float* __restrict__ out) {
  pdl_wait();
  const int64_t total = int64_t(n) * H;
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < total; e += int64_t(gridDim.x) * blockDim.x) {
    const int64_t i = e / H;
    const int ch = int(e % H);
    const float c0 = __fadd_rn(base[ch * bs1], delta[i * ds0 + (ch / group) * ds2]);
    const float c1 = __fadd_rn(base[bs0 + ch * bs1], delta[i * ds0 + ds1 + (ch / group) * ds2]);
    const float prev = (i % rows) ? y[e - H] : 0.0f;
    out[e] = __fadd_rn(__fmul_rn(c0, y[e]), __fmul_rn(c1, prev));
  }
  pdl_launch();
}

// per-head RMSNorm with gain w (or none) + NEOX RoPE over 128 dims (kref.drafter_qk), one warp per (row, head):
// x fp32 [T, heads, 128] (row stride xs floats) -> bf16 out (row stride os) and / or fp32 out; optional ring write
// (ring [S, R, L, 2, heads, 128], slot pos % R, rows of row_slot, k|v index kv).
struct HeadArgs {
  const float* x;
  int64_t xs;
  int T, heads;
  const float* w;
  float eps;
  const float* inv;
  const int32_t* pos;
  __nv_bfloat16* out;
  int64_t os;
  float* out_f;
  __nv_bfloat16* ring;
  int R, L, layer, kv;
  const int32_t* row_slot;
};

// one (row, head) item of head_norm_rope in warp lanes (element lane + 32 u): RMSNorm with gain w (or none), then
// NEOX RoPE at position ps (inv null: none). Shared with drafter r2's drafter_qkv_post (same arithmetic).
__device__ __forceinline__ void hnr_item(const float* x, const float* w, float eps, const float* inv, int32_t ps,
                                         int lane, float (&e)[4]) {
#pragma unroll
  for (int u = 0; u < 4; ++u) e[u] = x[lane + 32 * u];
  if (w != nullptr) {
    float ss = __fmul_rn(e[0], e[0]);
#pragma unroll
    for (int u = 1; u < 4; ++u) ss = __fadd_rn(ss, __fmul_rn(e[u], e[u]));
    const float r = rms_r(tree32(ss), 128.f, eps);
#pragma unroll
    for (int u = 0; u < 4; ++u) e[u] = __fmul_rn(__fmul_rn(e[u], r), w[lane + 32 * u]);
  }
  if (inv != nullptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      float sn, cs;
      sincos_rope(__fmul_rn(float(ps), inv[lane + 32 * u]), &sn, &cs);
      const float x1 = e[u], x2 = e[u + 2];
      e[u] = __fadd_rn(__fmul_rn(x1, cs), -__fmul_rn(x2, sn));
      e[u + 2] = __fadd_rn(__fmul_rn(x2, cs), __fmul_rn(x1, sn));
    }
  }
}

__global__ void __launch_bounds__(256) head_norm_rope_kernel(HeadArgs p) {
  const int lane = threadIdx.x & 31;
  const int64_t item = blockIdx.x * 8 + (threadIdx.x >> 5);
  pdl_wait();
  if (item < int64_t(p.T) * p.heads) {
    const int64_t row = item / p.heads;
    const int hh = int(item % p.heads);
    float e[4];
    hnr_item(p.x + row * p.xs + hh * 128, p.w, p.eps, p.inv, p.inv != nullptr ? p.pos[row] : 0, lane, e);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int d = lane + 32 * u;
      if (p.out != nullptr) p.out[row * p.os + hh * 128 + d] = __float2bfloat16_rn(e[u]);
      if (p.out_f != nullptr) p.out_f[(row * p.heads + hh) * 128 + d] = e[u];
      if (p.ring != nullptr) {
        const int64_t rs = ring_slot(p.pos[row], p.R);
        p.ring[((((int64_t(p.row_slot[row]) * p.R + rs) * p.L + p.layer) * 2 + p.kv) * p.heads + hh) * 128 + d] =
            __float2bfloat16_rn(e[u]);
      }
    }
  }
  pdl_launch();
}

// the target's embedding rows as stored, e2m1 * scale * ws2, no norm (kref.drafter_embed); one CTA per row
__global__ void __launch_bounds__(256) drafter_embed_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ codes,
                                                            const uint8_t* __restrict__ scales, int H, float ws2,
                                                            float* __restrict__ x) {
  pdl_wait();
  const int64_t row = blockIdx.x;
  const int id = ids[row];
  for (int k = threadIdx.x; k < H; k += blockDim.x) {
    uint32_t code = (codes[int64_t(id) * (H / 2) + k / 2] >> (4 * (k & 1))) & 15;
    x[row * H + k] = __fmul_rn(__fmul_rn(e2m1_dev(code), e4m3_to_f32(scales[int64_t(id) * (H / 16) + k / 16])), ws2);
  }
  pdl_launch();
}

// top-k (k <= 32) per row, descending, ties by lowest id (kref.selector_top); one CTA of 1024 threads per row
__global__ void __launch_bounds__(SMP_THREADS) topk_rows_kernel(const float* __restrict__ logits, int V, int k,
                                                                float* __restrict__ vals, int64_t* __restrict__ ids) {
  __shared__ uint32_t hist[256];
  __shared__ int sel[2];
  __shared__ ArgBest sma[33];
  __shared__ int cand_n;
  __shared__ float cand_v[32];
  __shared__ int cand_i[32];
  pdl_wait();
  const int row = blockIdx.x;
  const float* x = logits + int64_t(row) * V;
  int above;
  auto key = [&](int i) { return okey(x[i]); };
  const uint32_t kth = radix_kth(V, k, key, hist, sel, &above);
  if (threadIdx.x == 0) cand_n = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < V; i += SMP_THREADS)
    if (okey(x[i]) > kth) {
      int s = atomicAdd(&cand_n, 1);
      cand_v[s] = x[i];
      cand_i[s] = i;
    }
  __syncthreads();
  int prev = -1;
  for (int n = cand_n; n < k; ++n) {  // the lowest ids at the k-th value
    ArgBest m{0.f, 0x7fffffff};
    for (int i = threadIdx.x; i < V; i += SMP_THREADS)
      if (i > prev && i < m.i && okey(x[i]) == kth) m.i = i;
    prev = block_argmax(m, sma).i;
    if (threadIdx.x == 0) {
      cand_v[n] = x[prev];
      cand_i[n] = prev;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int a = 1; a < k; ++a) {
      float v = cand_v[a];
      int id = cand_i[a], b = a - 1;
      while (b >= 0 && (cand_v[b] < v || (cand_v[b] == v && cand_i[b] > id))) {
        cand_v[b + 1] = cand_v[b];
        cand_i[b + 1] = cand_i[b];
        --b;
      }
      cand_v[b + 1] = v;
      cand_i[b + 1] = id;
    }
    for (int a = 0; a < k; ++a) {
      vals[int64_t(row) * k + a] = cand_v[a];
      ids[int64_t(row) * k + a] = cand_i[a];
    }
  }
  pdl_launch();
}

// S [B, 16, 16] = u[:, None, :] + (pred * g) @ cand^T, rows gathered from the codebooks by id (kref.codebook_scores)
__global__ void __launch_bounds__(256) codebook_scores_kernel(const float* __restrict__ u, const float* __restrict__ g,
                                                              const __nv_bfloat16* __restrict__ pred_cb,
                                                              const __nv_bfloat16* __restrict__ succ_cb,
                                                              const int64_t* __restrict__ pred_ids,
                                                              const int64_t* __restrict__ cand_ids, int R,
                                                              float* __restrict__ S) {
  pdl_wait();
  const int64_t b = blockIdx.x;
  const int a = threadIdx.x / 16, c = threadIdx.x % 16;
  const __nv_bfloat16* pr = pred_cb + pred_ids[b * 16 + a] * R;
  const __nv_bfloat16* cr = succ_cb + cand_ids[b * 16 + c] * R;
  const float* gb = g + b * R;
  float acc = 0.f;
  for (int k = 0; k < R; ++k)
    acc = __fmaf_rn(__fmul_rn(__bfloat162float(pr[k]), gb[k]), __bfloat162float(cr[k]), acc);
  S[(b * 16 + a) * 16 + c] = __fadd_rn(u[b * 16 + c], acc);
  pdl_launch();
}

// drafter MLP (W4A16 gate|up, rows [gate | up]): m = bf16(silu(g) u), silu = g / (1 + expf(-g)) (kref.swiglu_epilogue's
// m without the amax partials; dflash2 keeps it fp32, the bf16 rounding is the W4A16 down GEMM's input)
__global__ void swiglu_bf16_kernel(const float* __restrict__ gu, int T, int F, __nv_bfloat16* __restrict__ m) {
  pdl_wait();
  pdl_launch();  // (drafter r2: early, the down GEMM's weight prologue overlaps this; its reads of m wait anyway)
  const int64_t total = int64_t(T) * F;
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < total; e += int64_t(gridDim.x) * blockDim.x) {
    const int64_t t = e / F, c = e % F;
    const float g = gu[t * 2 * F + c], u = gu[t * 2 * F + F + c];
    m[e] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u));
  }
}


// ======================================================================================== drafter r2 (ARCHITECTURE §8)
// Same outputs bit for bit as the ops / torch ops they replace (tests/gpu_kernels.py 'drafter r2' checks new == old
// on the device); MG_DRAFTER_R2=0 (or the per-piece MG_DR2_*) keeps the old path.

// --- two-stage top-k (k <= 16, topk_rows with a scratch): the k best of each 2-D (row, chunk) under the total order
// (okey desc, id asc), then per row the k best of its C lists, then topk_rows_kernel's final insertion sort (float
// desc, id asc). topk_rows_kernel selects every key above the k-th and the lowest ids at it: the same set under the
// same order, so the same output (ids unique; the sort's comparator is a total order on finite values).
constexpr int TK_THREADS = 256, TK_EPT = 16;

struct TkBest {
  uint32_t k;
  int i;
};
__device__ __forceinline__ bool tk_above(uint32_t ka, int ia, uint32_t kb, int ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// k rounds of a block-wide best over each thread's live (key, id) registers; thread 0 writes round r's winner to
// ok[r] / oi[r] (an exhausted block yields key 0, id INT_MAX: below every real entry)
template <int EPT>
__device__ __forceinline__ void tk_select(const uint32_t (&key)[EPT], const int (&id)[EPT], uint32_t live, int k,
                                          TkBest* sm, uint32_t* ok, int* oi) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  auto mine = [&]() {
    TkBest b{0u, INT_MAX};
#pragma unroll
    for (int u = 0; u < EPT; ++u)
      if (((live >> u) & 1u) && tk_above(key[u], id[u], b.k, b.i)) b = TkBest{key[u], id[u]};
    return b;
  };
  TkBest my = mine();
  for (int r = 0; r < k; ++r) {
    TkBest b = my;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint32_t kk = __shfl_xor_sync(0xffffffffu, b.k, o);
      const int ii = __shfl_xor_sync(0xffffffffu, b.i, o);
      if (tk_above(kk, ii, b.k, b.i)) b = TkBest{kk, ii};
    }
    if (lane == 0) sm[warp] = b;
    __syncthreads();
    if (warp == 0) {
      b = lane < TK_THREADS / 32 ? sm[lane] : TkBest{0u, INT_MAX};
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const uint32_t kk = __shfl_xor_sync(0xffffffffu, b.k, o);
        const int ii = __shfl_xor_sync(0xffffffffu, b.i, o);
        if (tk_above(kk, ii, b.k, b.i)) b = TkBest{kk, ii};
      }
      if (lane == 0) sm[TK_THREADS / 32] = b;
    }
    __syncthreads();
    b = sm[TK_THREADS / 32];
    if (threadIdx.x == 0) {
      ok[r] = b.k;
      oi[r] = b.i;
    }
    if (b.i != INT_MAX && b.i == my.i && b.k == my.k) {  // (ids are unique: the owner drops it)
#pragma unroll
      for (int u = 0; u < EPT; ++u)
        if (((live >> u) & 1u) && id[u] == b.i) live &= ~(1u << u);
      my = mine();
    }
    __syncthreads();  // (sm reused next round)
  }
}

// stage 1: grid (C, B); chunk c of row b = logits [c cs, min(V, c cs + cs)), thread t holds elements t + 256 u.
// part (u32) [B, C, 2, k]: keys, then ids
__global__ void __launch_bounds__(TK_THREADS) topk_part_kernel(const float* __restrict__ logits, int V, int k, int C,
                                                               int cs, uint32_t* __restrict__ part) {
  __shared__ TkBest sm[TK_THREADS / 32 + 1];
  pdl_wait();
  const int c = blockIdx.x, row = blockIdx.y;
  const int lo = c * cs, hi = min(V, lo + cs);
  const float* x = logits + int64_t(row) * V;
  uint32_t key[TK_EPT];
  int id[TK_EPT];
  uint32_t live = 0;
#pragma unroll
  for (int u = 0; u < TK_EPT; ++u) {
    const int i = lo + int(threadIdx.x) + TK_THREADS * u;
    id[u] = i;
    key[u] = i < hi ? okey(x[i]) : 0u;
    if (i < hi) live |= 1u << u;
  }
  pdl_launch();
  uint32_t* out = part + (int64_t(row) * C + c) * 2 * k;
  tk_select<TK_EPT>(key, id, live, k, sm, out, reinterpret_cast<int*>(out + k));
}

// stage 2: grid (B); the C k-lists of a row (C k <= 256 TK_EPT), its k best, then topk_rows_kernel's sort and stores
__global__ void __launch_bounds__(TK_THREADS) topk_merge_kernel(const uint32_t* __restrict__ part, int k, int C,
                                                                float* __restrict__ vals, int64_t* __restrict__ ids) {
  __shared__ TkBest sm[TK_THREADS / 32 + 1];
  __shared__ uint32_t wk[32];
  __shared__ int wi[32];
  pdl_wait();
  const int row = blockIdx.x, n = C * k;
  const uint32_t* pr = part + int64_t(row) * C * 2 * k;
  uint32_t key[TK_EPT];
  int id[TK_EPT];
  uint32_t live = 0;
#pragma unroll
  for (int u = 0; u < TK_EPT; ++u) {
    const int e = int(threadIdx.x) + TK_THREADS * u, c = e / max(k, 1), r = e - c * k;
    const bool ok = e < n;
    key[u] = ok ? pr[int64_t(c) * 2 * k + r] : 0u;
    id[u] = ok ? int(pr[int64_t(c) * 2 * k + k + r]) : INT_MAX;
    if (ok && id[u] != INT_MAX) live |= 1u << u;
  }
  pdl_launch();
  tk_select<TK_EPT>(key, id, live, k, sm, wk, wi);
  if (threadIdx.x == 0) {  // (topk_rows_kernel's sort, verbatim, in shared memory)
    float* cand_v = reinterpret_cast<float*>(wk);
    int* cand_i = wi;
    for (int a = 0; a < k; ++a) cand_v[a] = okey_inv(wk[a]);
    for (int a = 1; a < k; ++a) {
      float v = cand_v[a];
      int idd = cand_i[a], b = a - 1;
      while (b >= 0 && (cand_v[b] < v || (cand_v[b] == v && cand_i[b] > idd))) {
        cand_v[b + 1] = cand_v[b];
        cand_i[b + 1] = cand_i[b];
        --b;
      }
      cand_v[b + 1] = v;
      cand_i[b + 1] = idd;
    }
    for (int a = 0; a < k; ++a) {
      vals[int64_t(row) * k + a] = cand_v[a];
      ids[int64_t(row) * k + a] = cand_i[a];
    }
  }
}

// --- the walk (model.Cuda._walk_run's torch ops; dflash2.RingDrafter._walk) for A requests, one warp per request,
// lane c (and c + 16) = candidate c. Bit for bit the ops it replaces (torch 2.15 CUDA, the same CUDA 13.2 libdevice):
//   nz[j, c] = logf(-logf(u)), u = gumbel_u(gumbel_key(seed, step + j), cand[j, c]) (kref._fmix integer math);
//   row = S[j, prev]; conf = amax(softmax(row)): torch's persistent softmax at 16 elements (max then sum by xor
//   shuffles 8, 4, 2, 1 inside 16 lanes, std::exp, e / sum; NaN if sum == 0), amax NaN-propagating;
//   pick = argmax(T > 0 ? row / T - nz[j] : row) under ATen's GreaterOrNan (NaN first, lowest index on ties);
//   ids[j] = cand[j, pick]; Z (tree spec, optional) = T > 0 ? S / T - nz[j, c] : S for every predecessor row.
__device__ __forceinline__ bool gt_or_nan(float a, float b, int ia, int ib) {
  if (isnan(a)) return isnan(b) ? ia < ib : true;
  return a == b ? ia < ib : a > b;
}

__global__ void __launch_bounds__(32) drafter_walk_kernel(const float* __restrict__ S, const int64_t* __restrict__ cand,
                                                          const int64_t* __restrict__ seed,
                                                          const int64_t* __restrict__ step,
                                                          const float* __restrict__ temp, int64_t* __restrict__ ids,
                                                          float* __restrict__ conf, float* __restrict__ Z) {
  constexpr int NR = 15, K = 16;
  const int a = blockIdx.x, lane = threadIdx.x, c = lane & 15;
  pdl_wait();
  const float t = temp[a];
  const bool hot = t > 0.f;
  const uint64_t sd = uint64_t(seed[a]), st = uint64_t(step[a]);
  const float* Sa = S + int64_t(a) * NR * K * K;
  const int64_t* ca = cand + int64_t(a) * NR * K;
  float nz[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float u = gumbel_u(gumbel_key(sd, st + uint64_t(j)), uint32_t(ca[j * K + c]));
    nz[j] = logf(-logf(u));
  }
  if (Z != nullptr) {
    float* Za = Z + int64_t(a) * NR * K * K;
#pragma unroll
    for (int j = 0; j < NR; ++j)
      for (int pr = lane >> 4; pr < K; pr += 2) {
        const int e = (j * K + pr) * K + c;
        const float sv = Sa[e];
        Za[e] = hot ? __fsub_rn(__fdiv_rn(sv, t), nz[j]) : sv;
      }
  }
  int prev = 0;
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float x = Sa[(j * K + prev) * K + c];
    float m = x;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      const float b = __shfl_xor_sync(0xffffffffu, m, o, 16);
      m = m < b ? b : m;
    }
    const float e = expf(__fsub_rn(x, m));
    float s = __fadd_rn(0.0f, e);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o, 16));
    float d = s == 0.f ? __int_as_float(0x7fc00000) : __fdiv_rn(e, s);  // (quiet_NaN)
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      const float b = __shfl_xor_sync(0xffffffffu, d, o, 16);
      d = (isnan(d) || d > b) ? d : b;
    }
    float bv = hot ? __fsub_rn(__fdiv_rn(x, t), nz[j]) : x;
    int bi = c;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 16);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 16);
      if (gt_or_nan(ov, bv, oi, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    prev = bi;
    if (lane == 0) {
      conf[a * NR + j] = d;
      ids[a * NR + j] = ca[j * K + bi];
    }
  }
  pdl_launch();
}

// --- fused residual add + RMSNorm (kref.drafter_residual_norm; the old path: copy_ / add_ + prenorm mode 1 + a bf16
// -> fp32 copy): res = first ? x : x + res (fp32, written back), h = bf16((res r) gain) as prenorm_kernel<EPT, 1>
// (norm_out_g: lane partials in R256 order, tree256, rms_r), hf = float(h) when given. One CTA of 256 per row.
template <int EPT>
__global__ void __launch_bounds__(256) drafter_resnorm_kernel(const float* __restrict__ x, float* res,
                                                              const float* __restrict__ gain, float eps, int first,
                                                              __nv_bfloat16* __restrict__ h, float* __restrict__ hf) {
  constexpr int H = 256 * EPT;
  __shared__ float sm[264];
  pdl_wait();
  const int64_t row = blockIdx.x;
  const int j = threadIdx.x;
  float v[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const int64_t e = row * H + j + 256 * i;
    v[i] = first ? x[e] : __fadd_rn(res[e], x[e]);
  }
  pdl_launch();
#pragma unroll
  for (int i = 0; i < EPT; ++i) res[row * H + j + 256 * i] = v[i];
  float ss = __fmul_rn(v[0], v[0]);
#pragma unroll
  for (int i = 1; i < EPT; ++i) ss = __fadd_rn(ss, __fmul_rn(v[i], v[i]));
  const float r = rms_r(tree256(ss, sm), float(H), eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const int64_t e = row * H + j + 256 * i;
    const __nv_bfloat16 b = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v[i], r), gain[j + 256 * i]));
    h[e] = b;
    if (hf != nullptr) hf[e] = __bfloat162float(b);
  }
}

// --- q|k|v epilogue of a round in one launch (the old path: head_norm_rope x 3 into q / k / v rows, then three copies
// into the attention's 17-row groups): qkv fp32 [n, (nq + 2 nkv) 128]; heads [0, nq) q_norm + RoPE, [nq, nq + nkv)
// k_norm + RoPE, the rest plain casts; row r (16-row groups) -> attention row r + r / 16 + 1 of qa / ka / va.
struct QkvPostArgs {
  const float* qkv;
  int n, nq, nkv;
  const float *qn, *kn;
  float eps;
  const float* inv;
  const int32_t* pos;
  __nv_bfloat16 *qa, *ka, *va;
};

__global__ void __launch_bounds__(256) drafter_qkv_post_kernel(QkvPostArgs p) {
  const int lane = threadIdx.x & 31, nh = p.nq + 2 * p.nkv;
  const int64_t item = blockIdx.x * 8 + (threadIdx.x >> 5);
  pdl_wait();
  if (item < int64_t(p.n) * nh) {
    const int64_t row = item / nh, orow = row + row / 16 + 1;
    const int hh = int(item % nh);
    const bool isq = hh < p.nq, isk = !isq && hh < p.nq + p.nkv;
    float e[4];
    hnr_item(p.qkv + row * int64_t(nh) * 128 + hh * 128, isq ? p.qn : isk ? p.kn : nullptr, p.eps,
             isq || isk ? p.inv : nullptr, p.pos[row], lane, e);
    __nv_bfloat16* o = isq ? p.qa + (orow * p.nq + hh) * 128
                           : (isk ? p.ka + (orow * p.nkv + hh - p.nq) * 128 : p.va + (orow * p.nkv + hh - p.nq - p.nkv) * 128);
#pragma unroll
    for (int u = 0; u < 4; ++u) o[lane + 32 * u] = __float2bfloat16_rn(e[u]);
  }
  pdl_launch();
}

// drafter_conv with a bf16 output too (drafter r2: the old path's fp32 -> bf16 copy of the conv input of a GEMM)
__global__ void drafter_conv2_kernel(const float* __restrict__ y, const float* __restrict__ delta, int64_t ds0,
                                     int64_t ds1, int64_t ds2, const float* __restrict__ base, int64_t bs0, int64_t bs1,
                                     int n, int H, int group, int rows, float* __restrict__ out,
                                     __nv_bfloat16* __restrict__ out_bf) {
  pdl_wait();
  pdl_launch();  // (early: the next GEMM's CTAs load their first weight k-steps / L2 prefetch while this runs)
  const int64_t total = int64_t(n) * H;
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < total; e += int64_t(gridDim.x) * blockDim.x) {
    const int64_t i = e / H;
    const int ch = int(e % H);
    const float c0 = __fadd_rn(base[ch * bs1], delta[i * ds0 + (ch / group) * ds2]);
    const float c1 = __fadd_rn(base[bs0 + ch * bs1], delta[i * ds0 + ds1 + (ch / group) * ds2]);
    const float prev = (i % rows) ? y[e - H] : 0.0f;
    const float v = __fadd_rn(__fmul_rn(c0, y[e]), __fmul_rn(c1, prev));
    if (out != nullptr) out[e] = v;
    if (out_bf != nullptr) out_bf[e] = __float2bfloat16_rn(v);
  }
}

// codebook_scores with the predecessor ids built in (drafter r2; the old path's two copies): pred of row b (15-row
// groups per request) = x0[b / 15] for its group's first row, else the previous row's candidates
__global__ void __launch_bounds__(256) codebook_scores2_kernel(const float* __restrict__ u, const float* __restrict__ g,
                                                               const __nv_bfloat16* __restrict__ pred_cb,
                                                               const __nv_bfloat16* __restrict__ succ_cb,
                                                               const int64_t* __restrict__ x0,
                                                               const int64_t* __restrict__ cand_ids, int R,
                                                               float* __restrict__ S) {
  pdl_wait();
  const int64_t b = blockIdx.x;
  const int a = threadIdx.x / 16, c = threadIdx.x % 16;
  const int64_t pid = b % 15 == 0 ? x0[b / 15] : cand_ids[(b - 1) * 16 + a];
  const __nv_bfloat16* pr = pred_cb + pid * R;
  const __nv_bfloat16* cr = succ_cb + cand_ids[b * 16 + c] * R;
  const float* gb = g + b * R;
  float acc = 0.f;
  for (int k = 0; k < R; ++k)
    acc = __fmaf_rn(__fmul_rn(__bfloat162float(pr[k]), gb[k]), __bfloat162float(cr[k]), acc);
  S[(b * 16 + a) * 16 + c] = __fadd_rn(u[b * 16 + c], acc);
  pdl_launch();
}

}  // namespace mg
