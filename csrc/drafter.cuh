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

__global__ void __launch_bounds__(256) head_norm_rope_kernel(HeadArgs p) {
  const int lane = threadIdx.x & 31;
  const int64_t item = blockIdx.x * 8 + (threadIdx.x >> 5);
  pdl_wait();
  if (item < int64_t(p.T) * p.heads) {
    const int64_t row = item / p.heads;
    const int hh = int(item % p.heads);
    const float* x = p.x + row * p.xs + hh * 128;
    float e[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) e[u] = x[lane + 32 * u];
    if (p.w != nullptr) {
      float ss = __fmul_rn(e[0], e[0]);
#pragma unroll
      for (int u = 1; u < 4; ++u) ss = __fadd_rn(ss, __fmul_rn(e[u], e[u]));
      const float r = rms_r(tree32(ss), 128.f, p.eps);
#pragma unroll
      for (int u = 0; u < 4; ++u) e[u] = __fmul_rn(__fmul_rn(e[u], r), p.w[lane + 32 * u]);
    }
    if (p.inv != nullptr) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        float sn, cs;
        sincos_rope(__fmul_rn(float(p.pos[row]), p.inv[lane + 32 * u]), &sn, &cs);
        const float x1 = e[u], x2 = e[u + 2];
        e[u] = __fadd_rn(__fmul_rn(x1, cs), -__fmul_rn(x2, sn));
        e[u + 2] = __fadd_rn(__fmul_rn(x2, cs), __fmul_rn(x1, sn));
      }
    }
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
  const int64_t total = int64_t(T) * F;
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < total; e += int64_t(gridDim.x) * blockDim.x) {
    const int64_t t = e / F, c = e % F;
    const float g = gu[t * 2 * F + c], u = gu[t * 2 * F + F + c];
    m[e] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u));
  }
  pdl_launch();
}

}  // namespace mg
