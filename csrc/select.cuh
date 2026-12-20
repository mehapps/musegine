// Block-wide selection helpers shared by the sampler (#9) and the drafter's top-16 (#11): order-preserving float
// keys, first-index argmax, fixed-order sums, radix k-th largest with integer histograms (deterministic).
#pragma once
#include "common.cuh"

namespace mg {

constexpr int SMP_THREADS = 1024;

__device__ __forceinline__ uint32_t okey(float y) {
  uint32_t b = __float_as_uint(y);
  return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ float okey_inv(uint32_t k) {
  return __uint_as_float(k ^ ((k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu));
}

struct ArgBest {
  float v;
  int i;
};
__device__ __forceinline__ ArgBest better(ArgBest a, ArgBest b) {
  return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

__device__ __forceinline__ ArgBest block_argmax(ArgBest b, ArgBest* sm) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ArgBest c{__shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.i, o)};
    b = better(b, c);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = b;
  __syncthreads();
  if (warp == 0) {
    b = sm[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ArgBest c{__shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.i, o)};
      b = better(b, c);
    }
    if (lane == 0) sm[32] = b;
  }
  __syncthreads();
  b = sm[32];
  __syncthreads();
  return b;
}

__device__ __forceinline__ float block_max(float v, float* sm) {
  v = warp_max(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = warp_max(sm[lane]);
    if (lane == 0) sm[32] = v;
  }
  __syncthreads();
  v = sm[32];
  __syncthreads();
  return v;
}

// fixed-order fp32 block sum (per-thread partials -> warp tree -> warp 0 tree)
__device__ __forceinline__ float block_sum(float v, float* sm) {
  v = tree32(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = tree32(sm[lane]);
    if (lane == 0) sm[32] = v;
  }
  __syncthreads();
  v = sm[32];
  __syncthreads();
  return v;
}

// k-th largest key (1-based k) among all V keys of key_of(i); returns the key and the count of keys above it
template <class F>
__device__ __forceinline__ uint32_t radix_kth(int V, int k, F key_of, uint32_t* hist, int* sel, int* n_above) {
  uint32_t prefix = 0, mask = 0;
  int kk = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
      uint32_t key = key_of(i);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int c = 0, b = 255;
      for (; b > 0; --b) {
        if (c + int(hist[b]) >= kk) break;
        c += hist[b];
      }
      sel[0] = b;
      sel[1] = kk - c;
    }
    __syncthreads();
    prefix |= uint32_t(sel[0]) << shift;
    mask |= 255u << shift;
    kk = sel[1];
    __syncthreads();
  }
  *n_above = k - kk;
  return prefix;
}

}  // namespace mg
