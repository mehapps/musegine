// #9 device sampler: one CTA (1024 threads) per logits row; per-row parameters from device buffers, so one CUDA
// graph replays for every step. process_logits -> sample_threshold -> sample_pick (+ logprobs), kref order.
// Selection is radix-based on an order-preserving key of y = x / temp with integer counts, and the top-p mass is
// summed in 2^-40 fixed point, so every result is deterministic (no float atomics). Greedy and the processing are
// bit-exact; the top-p cut is within fp32 rounding of kref's sequential cumsum (phase 2 cuda).
#pragma once
#include "select.cuh"

namespace mg {

constexpr int LP_MAX = 20;

struct SampArgs {
  float* logits;            // [rows, V] processed in place
  int rows, V;
  // per-row sampling parameters
  const float *temp, *top_p, *min_p, *rep, *freq, *pres;
  const int32_t* top_k;
  const int64_t *seed, *step;
  // per-row optional inputs (device pointer arrays, entries may be 0)
  const float* const* bias;        // dense fp32 [V]
  const int32_t* const* counts;    // int32 [V]: times generated
  const uint8_t* const* seen;      // u8 [V]: seen in the prompt
  const int32_t* const* bits;      // grammar bitmask int32 [ceil(V / 32)]
  const int32_t* ban;              // [rows, nban] token ids, -1 = none
  int nban;
  const int32_t* lp_k;             // [rows] logprobs top-k (-1: no logprobs), or null
  // outputs
  int32_t* token;                  // [rows]
  float* thr;                      // [rows] kept-set threshold on y (-inf: all kept)
  float* lp_tok;                   // [rows]
  int32_t* lp_ids;                 // [rows, LP_MAX]
  float* lp_val;                   // [rows, LP_MAX]
};

__global__ void __launch_bounds__(SMP_THREADS) sampler_kernel(SampArgs p) {
  __shared__ uint32_t hist[256];
  __shared__ unsigned long long mass[256];
  __shared__ int sel[2];
  __shared__ float smf[33];
  __shared__ ArgBest sma[33];
  __shared__ int cand_n;
  __shared__ float cand_v[LP_MAX * 4];
  __shared__ int cand_i[LP_MAX * 4];
  pdl_wait();
  const int row = blockIdx.x, V = p.V;
  float* x = p.logits + int64_t(row) * V;
  const float temp = p.temp[row], top_p = p.top_p[row], min_p = p.min_p[row];
  const float rep = p.rep[row], freq = p.freq[row], pres = p.pres[row];
  const int top_k = p.top_k[row];
  const float* bias = p.bias ? p.bias[row] : nullptr;
  const int32_t* counts = p.counts ? p.counts[row] : nullptr;
  const uint8_t* seen = p.seen ? p.seen[row] : nullptr;
  const int32_t* bits = p.bits ? p.bits[row] : nullptr;
  const bool pen = counts != nullptr && (rep != 1.0f || freq != 0.f || pres != 0.f);
  // ---- process (kref.process_logits), in place; track max / first argmax of x
  ArgBest best{-INFINITY, 0x7fffffff};
  for (int i = threadIdx.x; i < V; i += SMP_THREADS) {
    float v = x[i];
    if (bias) v = __fadd_rn(v, bias[i]);
    if (pen) {
      int cnt = counts[i];
      bool sn = (seen && seen[i]) || cnt > 0;
      if (rep != 1.0f && sn) v = v > 0.f ? __fdiv_rn(v, rep) : __fmul_rn(v, rep);
      v = __fsub_rn(v, __fadd_rn(__fmul_rn(freq, float(cnt)), __fmul_rn(pres, cnt > 0 ? 1.f : 0.f)));
    }
    if (bits && !((bits[i >> 5] >> (i & 31)) & 1)) v = -INFINITY;
    x[i] = v;
  }
  __syncthreads();
  for (int b = 0; b < p.nban; ++b) {  // bans after the loop: a banned id is -inf whatever else applied
    int id = p.ban[int64_t(row) * p.nban + b];
    if (threadIdx.x == 0 && id >= 0 && id < V) x[id] = -INFINITY;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < V; i += SMP_THREADS) best = better(best, ArgBest{x[i], i});
  best = block_argmax(best, sma);
  const float xmax = best.v;
  const bool greedy = !(temp > 0.f);
  const float tt = greedy ? 1.0f : temp;
  float thr = -INFINITY;
  int token = best.i;
  if (!greedy) {
    const float ymax = __fdiv_rn(xmax, tt);
    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (k < V || top_p < 1.0f) {
      int above;
      auto ykey = [&](int i) { return okey(__fdiv_rn(x[i], tt)); };
      uint32_t kk_key = radix_kth(V, k, ykey, hist, sel, &above);
      thr = okey_inv(kk_key);
      if (top_p < 1.0f) {
        // masses e = expf(y - ymax) in 2^-40 fixed point over the top-k prefix (ties at the k-th capped)
        const float ek = expf(__fsub_rn(thr, ymax));
        const unsigned long long Ek = __float2ull_rn(ek * 1099511627776.0f);
        const unsigned long long tie_mass = Ek * (unsigned long long)(k - above);
        unsigned long long z = 0;
        for (int i = threadIdx.x; i < V; i += SMP_THREADS) {
          float y = __fdiv_rn(x[i], tt);
          if (okey(y) > kk_key) z += __float2ull_rn(expf(__fsub_rn(y, ymax)) * 1099511627776.0f);
        }
        if (threadIdx.x == 0) mass[0] = 0;
        __syncthreads();
        atomicAdd(&mass[0], z);
        __syncthreads();
        const double Z = double(mass[0] + tie_mass);
        __syncthreads();
        const double tgt = double(top_p) * Z;
        // descend: find the key at which the inclusive mass (descending order) first reaches tgt
        uint32_t prefix = 0, mask = 0;
        double above_m = 0.0;
        bool done = false;
        for (int shift = 24; shift >= 0 && !done; shift -= 8) {
          for (int b = threadIdx.x; b < 256; b += SMP_THREADS) mass[b] = 0;
          __syncthreads();
          for (int i = threadIdx.x; i < V; i += SMP_THREADS) {
            float y = __fdiv_rn(x[i], tt);
            uint32_t key = okey(y);
            if (key > kk_key && (key & mask) == prefix)
              atomicAdd(&mass[(key >> shift) & 255], __float2ull_rn(expf(__fsub_rn(y, ymax)) * 1099511627776.0f));
          }
          __syncthreads();
          if (threadIdx.x == 0) {
            if ((kk_key & mask) == prefix) mass[(kk_key >> shift) & 255] += tie_mass;
            double c = above_m;
            int b = 255;
            for (; b >= 0; --b) {
              if (mass[b] == 0) continue;
              if (c + double(mass[b]) >= tgt) break;
              c += double(mass[b]);
            }
            sel[0] = b;           // -1: the prefix mass never reaches tgt (top_p ~ 1): keep the whole prefix
            *reinterpret_cast<double*>(&mass[255]) = c;  // stash (bins are rebuilt next level)
          }
          __syncthreads();
          if (sel[0] < 0) {
            done = true;
          } else {
            above_m = *reinterpret_cast<double*>(&mass[255]);
            prefix |= uint32_t(sel[0]) << shift;
            mask |= 255u << shift;
          }
          __syncthreads();
        }
        if (!done) thr = fmaxf(thr, okey_inv(prefix));
      }
    }
    if (min_p > 0.f) thr = fmaxf(thr, __fadd_rn(ymax, logf(min_p)));
    // ---- pick (kref.sample_pick): Gumbel over the kept set, first index of the max
    const uint32_t key = gumbel_key(uint64_t(p.seed[row]), uint64_t(p.step[row]));
    ArgBest b{-INFINITY, 0x7fffffff};
    for (int i = threadIdx.x; i < V; i += SMP_THREADS) {
      float y = __fdiv_rn(x[i], tt);
      if (y >= thr) {
        float u = gumbel_u(key, uint32_t(i));
        b = better(b, ArgBest{__fsub_rn(y, logf(-logf(u))), i});
      }
    }
    token = block_argmax(b, sma).i;
  }
  if (threadIdx.x == 0) {
    p.token[row] = token;
    if (p.thr) p.thr[row] = thr;
  }
  // ---- logprobs of the processed row (before temperature): (x - max) - logf(sum expf(x - max))
  const int lk = p.lp_k ? p.lp_k[row] : -1;
  if (lk >= 0) {
    float s = 0.f;
    for (int i = threadIdx.x; i < V; i += SMP_THREADS) s = __fadd_rn(s, expf(__fsub_rn(x[i], xmax)));
    const float lse = logf(block_sum(s, smf));
    if (threadIdx.x == 0) p.lp_tok[row] = __fsub_rn(__fsub_rn(x[token], xmax), lse);
    const int kq = min(lk, LP_MAX);
    if (kq > 0) {
      int above;
      auto xkey = [&](int i) { return okey(x[i]); };
      uint32_t kth = radix_kth(V, kq, xkey, hist, sel, &above);
      if (threadIdx.x == 0) cand_n = 0;
      __syncthreads();
      // candidates: every key above the k-th, then the lowest ids at the k-th (ties by lowest id)
      for (int i = threadIdx.x; i < V; i += SMP_THREADS) {
        if (okey(x[i]) > kth) {
          int slot = atomicAdd(&cand_n, 1);
          cand_v[slot] = x[i];
          cand_i[slot] = i;
        }
      }
      __syncthreads();
      // the kq - above lowest ids at the k-th value: one block min per tie needed (usually one)
      int prev = -1;
      for (int n = cand_n; n < kq; ++n) {
        ArgBest m{0.f, 0x7fffffff};
        for (int i = threadIdx.x; i < V; i += SMP_THREADS)
          if (i > prev && i < m.i && okey(x[i]) == kth) m.i = i;
        m.v = 0.f;
        prev = block_argmax(m, sma).i;  // equal values: the lowest id wins
        if (threadIdx.x == 0) {
          cand_v[n] = x[prev];
          cand_i[n] = prev;
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        const int n = kq;
        // insertion sort: value desc, id asc
        for (int a = 1; a < n; ++a) {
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
        for (int a = 0; a < kq; ++a) {
          p.lp_ids[int64_t(row) * LP_MAX + a] = cand_i[a];
          p.lp_val[int64_t(row) * LP_MAX + a] = __fsub_rn(__fsub_rn(cand_v[a], xmax), lse);
        }
      }
    }
  }
  pdl_launch();
}

}  // namespace mg
