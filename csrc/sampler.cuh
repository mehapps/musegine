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


// ================================================================================== spec r6: multi-CTA sampler (v2)
// sampler_kernel's token / thr bit for bit, without logprobs, on SAMP2_C CTAs per row: every quantity it reduces is
// order-free (first-index argmax / Gumbel max under a total order, integer radix counts, 2^-40 fixed-point masses in
// u64), and every serial decision (radix bin, top-p descent bin with its double running sum) is made by one thread
// from the same complete histogram, in the same order, by every CTA that needs it (CTA 0 also stores the state for
// the next pass). Passes: 0 process (in place) + chunk argmax + radix level 0 | 1-3 radix levels | 4 radix level 3
// selection + top-p mass level 0 and total | 5-7 mass levels | 8 pick (threshold + chunk Gumbel max) | final merge.
// mode bits (host: DevSampler.run knows every row's parameters): 1 some row samples (temp > 0), 2 some row needs the
// radix threshold (top_k < V or top_p < 1), 4 some row has top_p < 1. ws: >= rows samp2_row_bytes(), zeroed per call.
constexpr int SAMP2_C = 64, SAMP2_T = 256;
struct Samp2Row {                         // one row's workspace (u64-aligned)
  ArgBest best[SAMP2_C], gbest[SAMP2_C];  // chunk argmax of x / of the Gumbel scores
  uint32_t khist[4][256];                 // radix counts per level (atomics)
  unsigned long long mhist[4][256];       // top-p masses per level (atomics)
  unsigned long long zsum;                // mass above the k-th key (atomics)
  uint32_t rprefix[5], rmask[5];          // radix state before level L (rprefix[4] = the k-th key)
  int rkk[5];
  uint32_t mprefix[5], mmask[5];          // top-p descent state before level L
  int mdone[5];
  double mabove[5];
};
constexpr int64_t samp2_row_bytes() { return int64_t((sizeof(Samp2Row) + 15) / 16 * 16); }

static_assert(sizeof(Samp2Row) % 8 == 0, "u64 aligned");

__device__ __forceinline__ int samp2_k(int top_k, int V) { return (top_k > 0 && top_k < V) ? top_k : V; }

// block-wide best of SAMP2_T threads under better() (block_argmax assumes 32 warps), every thread gets it
__device__ __forceinline__ ArgBest samp2_block_best(ArgBest b, ArgBest* sm) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ArgBest c{__shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.i, o)};
    b = better(b, c);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    ArgBest m = sm[0];
    for (int w = 1; w < SAMP2_T / 32; ++w) m = better(m, sm[w]);
    sm[32] = m;
  }
  __syncthreads();
  b = sm[32];
  __syncthreads();
  return b;
}

// merged argmax of the row's chunk partials
__device__ __forceinline__ ArgBest samp2_merge(const ArgBest* part, int nc, ArgBest* sm) {
  ArgBest b{-INFINITY, 0x7fffffff};
  for (int c = threadIdx.x; c < nc; c += SAMP2_T) b = better(b, part[c]);
  return samp2_block_best(b, sm);
}

__device__ __forceinline__ float samp2_x(const SampArgs& p, int row, int i, float v, bool pen, float rep, float freq,
                                         float pres, const float* bias, const int32_t* counts, const uint8_t* seen,
                                         const int32_t* bits) {
  if (bias) v = __fadd_rn(v, bias[i]);
  if (pen) {
    int cnt = counts[i];
    bool sn = (seen && seen[i]) || cnt > 0;
    if (rep != 1.0f && sn) v = v > 0.f ? __fdiv_rn(v, rep) : __fmul_rn(v, rep);
    v = __fsub_rn(v, __fadd_rn(__fmul_rn(freq, float(cnt)), __fmul_rn(pres, cnt > 0 ? 1.f : 0.f)));
  }
  if (bits && !((bits[i >> 5] >> (i & 31)) & 1)) v = -INFINITY;
  return v;
}

template <int PASS>
__global__ void __launch_bounds__(SAMP2_T) sampler2_kernel(SampArgs p, uint8_t* __restrict__ ws, int cs) {
  __shared__ uint32_t hist[256];
  __shared__ unsigned long long mass[256];
  __shared__ ArgBest sma[33];
  __shared__ uint32_t s_pre, s_mask, s_key;
  __shared__ int s_kk, s_go;
  __shared__ float s_thr;
  pdl_wait();
  pdl_launch();
  const int c = blockIdx.x, row = blockIdx.y, V = p.V;
  const int lo = c * cs, hi = min(V, lo + cs);
  Samp2Row* R = reinterpret_cast<Samp2Row*>(ws + int64_t(row) * samp2_row_bytes());
  float* x = p.logits + int64_t(row) * V;
  const float temp = p.temp[row], top_p = p.top_p[row];
  const bool greedy = !(temp > 0.f);
  const float tt = greedy ? 1.0f : temp;
  const int k = samp2_k(p.top_k[row], V);
  const bool radix = !greedy && (k < V || top_p < 1.0f), topp = radix && top_p < 1.0f;
  if constexpr (PASS == 0) {  // ---- process in place, bans, chunk argmax, radix level 0
    const float rep = p.rep[row], freq = p.freq[row], pres = p.pres[row];
    const float* bias = p.bias ? p.bias[row] : nullptr;
    const int32_t* counts = p.counts ? p.counts[row] : nullptr;
    const uint8_t* seen = p.seen ? p.seen[row] : nullptr;
    const int32_t* bits = p.bits ? p.bits[row] : nullptr;
    const bool pen = counts != nullptr && (rep != 1.0f || freq != 0.f || pres != 0.f);
    for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T)
      x[i] = samp2_x(p, row, i, x[i], pen, rep, freq, pres, bias, counts, seen, bits);
    __syncthreads();
    if (threadIdx.x == 0)
      for (int b = 0; b < p.nban; ++b) {
        int id = p.ban[int64_t(row) * p.nban + b];
        if (id >= lo && id < hi) x[id] = -INFINITY;
      }
    __syncthreads();
    ArgBest best{-INFINITY, 0x7fffffff};
    for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T) best = better(best, ArgBest{x[i], i});
    best = samp2_block_best(best, sma);
    if (threadIdx.x == 0) R->best[c] = best;
    if (!radix) return;
    for (int b = threadIdx.x; b < 256; b += SAMP2_T) hist[b] = 0;
    __syncthreads();
    for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T) atomicAdd(&hist[okey(__fdiv_rn(x[i], tt)) >> 24], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += SAMP2_T)
      if (hist[b]) atomicAdd(&R->khist[0][b], hist[b]);
    return;
  } else if constexpr (PASS >= 1 && PASS <= 4) {  // ---- radix: select level PASS - 1, count level PASS
    if (!radix) return;
    constexpr int L = PASS - 1, shift = 24 - 8 * L;
    if (threadIdx.x == 0) {  // (radix_kth's selection, verbatim)
      const uint32_t pre = L ? R->rprefix[L] : 0u, msk = L ? R->rmask[L] : 0u;
      const int kk = L ? R->rkk[L] : k;
      int cc = 0, b = 255;
      for (; b > 0; --b) {
        if (cc + int(R->khist[L][b]) >= kk) break;
        cc += R->khist[L][b];
      }
      s_pre = pre | (uint32_t(b) << shift);
      s_mask = msk | (255u << shift);
      s_kk = kk - cc;
      if (c == 0) {
        R->rprefix[L + 1] = s_pre;
        R->rmask[L + 1] = s_mask;
        R->rkk[L + 1] = s_kk;
      }
    }
    __syncthreads();
    const uint32_t pre = s_pre, msk = s_mask;
    if constexpr (PASS < 4) {
      for (int b = threadIdx.x; b < 256; b += SAMP2_T) hist[b] = 0;
      __syncthreads();
      for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T) {
        const uint32_t key = okey(__fdiv_rn(x[i], tt));
        if ((key & msk) == pre) atomicAdd(&hist[(key >> (shift - 8)) & 255], 1u);
      }
      __syncthreads();
      for (int b = threadIdx.x; b < 256; b += SAMP2_T)
        if (hist[b]) atomicAdd(&R->khist[L + 1][b], hist[b]);
    } else {  // the k-th key is pre; top-p: mass level 0 + the total above it
      if (!topp) return;
      const float ymax = __fdiv_rn(samp2_merge(R->best, gridDim.x, sma).v, tt);
      for (int b = threadIdx.x; b < 256; b += SAMP2_T) mass[b] = 0;
      __syncthreads();
      unsigned long long z = 0;
      for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T) {
        const float y = __fdiv_rn(x[i], tt);
        const uint32_t key = okey(y);
        if (key > pre) {
          const unsigned long long e = __float2ull_rn(expf(__fsub_rn(y, ymax)) * 1099511627776.0f);
          z += e;
          atomicAdd(&mass[key >> 24], e);
        }
      }
      atomicAdd(&R->zsum, z);
      __syncthreads();
      for (int b = threadIdx.x; b < 256; b += SAMP2_T)
        if (mass[b]) atomicAdd(&R->mhist[0][b], mass[b]);
    }
    return;
  } else {  // ---- PASS 5-7: select mass level PASS - 5, mass level PASS - 4; PASS 8: last selection + Gumbel
    if (greedy) return;
    constexpr int ML = PASS - 5;  // the level selected here (8: level 3)
    const ArgBest best = samp2_merge(R->best, gridDim.x, sma);
    const float ymax = __fdiv_rn(best.v, tt);
    if (threadIdx.x == 0) {
      float thr = -INFINITY;
      int go = 0;
      uint32_t pre = 0, msk = 0;
      if (radix) {
        const uint32_t kk_key = R->rprefix[4];
        const int above = k - R->rkk[4];
        thr = okey_inv(kk_key);
        if (topp) {  // (sampler_kernel's descent at level ML, from the stored state before it)
          const unsigned long long Ek = __float2ull_rn(expf(__fsub_rn(thr, ymax)) * 1099511627776.0f);
          const unsigned long long tie_mass = Ek * (unsigned long long)(k - above);
          const double Z = double(R->zsum + tie_mass);
          const double tgt = double(top_p) * Z;
          pre = ML ? R->mprefix[ML] : 0u;
          msk = ML ? R->mmask[ML] : 0u;
          int done = ML ? R->mdone[ML] : 0;
          double cm = ML ? R->mabove[ML] : 0.0;
          if (!done) {
            const int shift = 24 - 8 * ML;
            const int tb = (kk_key & msk) == pre ? int((kk_key >> shift) & 255) : -1;
            int b = 255;
            for (; b >= 0; --b) {
              const unsigned long long mb = R->mhist[ML][b] + (b == tb ? tie_mass : 0ull);
              if (mb == 0) continue;
              if (cm + double(mb) >= tgt) break;
              cm += double(mb);
            }
            if (b < 0) {
              done = 1;
            } else {
              pre |= uint32_t(b) << shift;
              msk |= 255u << shift;
            }
          }
          if (c == 0 && ML < 3) {
            R->mprefix[ML + 1] = pre;
            R->mmask[ML + 1] = msk;
            R->mdone[ML + 1] = done;
            R->mabove[ML + 1] = cm;
          }
          go = !done && ML < 3;
          if (PASS == 8 && !done) thr = fmaxf(thr, okey_inv(pre));
        }
      }
      if (PASS == 8 && p.min_p[row] > 0.f) thr = fmaxf(thr, __fadd_rn(ymax, logf(p.min_p[row])));
      s_thr = thr;
      s_go = go;
      s_pre = pre;
      s_mask = msk;
      s_key = radix ? R->rprefix[4] : 0u;
    }
    __syncthreads();
    if constexpr (PASS < 8) {
      if (!s_go) return;
      constexpr int shift = 16 - 8 * ML;  // (level ML + 1)
      const uint32_t pre = s_pre, msk = s_mask, kk_key = s_key;
      for (int b = threadIdx.x; b < 256; b += SAMP2_T) mass[b] = 0;
      __syncthreads();
      for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T) {
        const float y = __fdiv_rn(x[i], tt);
        const uint32_t key = okey(y);
        if (key > kk_key && (key & msk) == pre)
          atomicAdd(&mass[(key >> shift) & 255], __float2ull_rn(expf(__fsub_rn(y, ymax)) * 1099511627776.0f));
      }
      __syncthreads();
      for (int b = threadIdx.x; b < 256; b += SAMP2_T)
        if (mass[b]) atomicAdd(&R->mhist[ML + 1][b], mass[b]);
    } else {
      const float thr = s_thr;
      const uint32_t key = gumbel_key(uint64_t(p.seed[row]), uint64_t(p.step[row]));
      ArgBest b{-INFINITY, 0x7fffffff};
      for (int i = lo + threadIdx.x; i < hi; i += SAMP2_T) {
        const float y = __fdiv_rn(x[i], tt);
        if (y >= thr) b = better(b, ArgBest{__fsub_rn(y, logf(-logf(gumbel_u(key, uint32_t(i))))), i});
      }
      b = samp2_block_best(b, sma);
      if (threadIdx.x == 0) {
        R->gbest[c] = b;
        if (c == 0) R->mabove[4] = double(thr);  // (the final merge's thr output)
      }
    }
  }
}

// final: one CTA per row: token = the merged argmax (greedy) or the merged Gumbel max; thr
__global__ void __launch_bounds__(SAMP2_T) sampler2_final_kernel(SampArgs p, const uint8_t* __restrict__ ws, int nc) {
  __shared__ ArgBest sma[33];
  pdl_wait();
  const int row = blockIdx.x;
  const Samp2Row* R = reinterpret_cast<const Samp2Row*>(ws + int64_t(row) * samp2_row_bytes());
  const bool greedy = !(p.temp[row] > 0.f);
  const ArgBest b = samp2_merge(greedy ? R->best : R->gbest, nc, sma);
  if (threadIdx.x == 0) {
    p.token[row] = b.i;
    if (p.thr) p.thr[row] = greedy ? -INFINITY : float(R->mabove[4]);
  }
  pdl_launch();
}

// logprobs after the v2 passes (sampler_kernel's logprob section verbatim on 1,024 threads: its log-sum-exp is an
// ordered fp32 sum of per-thread partials, so it keeps that kernel's thread layout): one CTA per row, token / xmax
// from the passes
__global__ void __launch_bounds__(SMP_THREADS) sampler2_lp_kernel(SampArgs p, const uint8_t* __restrict__ ws, int nc) {
  __shared__ uint32_t hist[256];
  __shared__ int sel[2];
  __shared__ float smf[33];
  __shared__ ArgBest sma[33];
  __shared__ int cand_n;
  __shared__ float cand_v[LP_MAX * 4];
  __shared__ int cand_i[LP_MAX * 4];
  pdl_wait();
  const int row = blockIdx.x, V = p.V;
  const float* x = p.logits + int64_t(row) * V;
  const Samp2Row* R = reinterpret_cast<const Samp2Row*>(ws + int64_t(row) * samp2_row_bytes());
  ArgBest best{-INFINITY, 0x7fffffff};
  for (int c = threadIdx.x; c < nc; c += SMP_THREADS) best = better(best, R->best[c]);
  const float xmax = block_argmax(best, sma).v;
  const int token = p.token[row];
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
