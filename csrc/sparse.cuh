// Sparse global attention at long context (ARCHITECTURE §6 "sparse global attention"; host plan: sparse.py).
// The global layers are NoPE, so attending to a subset of whole pages is the unchanged dense kernel over a virtual
// page table with shifted positions. These kernels keep the per-page key summaries (kv_summary_kernel) and write
// each selection unit's virtual table (pool -> score x 2 -> pick). Every result is bit-exact against tests/kref.py
// sparse_*: the selection is discrete, so the torch path and the kernels must keep the same pages.
#pragma once
#include "common.cuh"

namespace mg {

// unit descriptor, int32 [SD] (sparse.py SD_*): first query row, rows (0 = not sparse: skipped), real table row,
// sink pages, candidates, kept K, first recent page, last page + 1, virtual table row, score offset, first score tile,
// first pooled-query slot, rows a pooled query (sparse r2: ceil(rows / it) <= SP_SUBMAX queries in consecutive
// slots), score kind (0 Quest bound, 1 box centre). A descriptor block is [n + 1][SD]: row n column 0 = its tiles.
// sparse r3: per kv head (1: each kv head's K pages by its own 16 q heads; scores [2][nc] at SD_SOFF, tables in rows
// SD_OUT and SD_OUT + 1).
constexpr int SD = 15;
constexpr int SD_ROW0 = 0, SD_NROWS = 1, SD_TROW = 2, SD_NS = 3, SD_NC = 4, SD_K = 5, SD_RS = 6, SD_RE = 7,
              SD_OUT = 8, SD_SOFF = 9, SD_T0 = 10, SD_QV = 11, SD_SUB = 12, SD_SCORE = 13, SD_HEADS = 14;
constexpr int SP_SUBMAX = 8;
constexpr int SP_PT = 32;        // candidate pages per score tile (8 warps, 4 candidates each)
constexpr int SP_NCMAX = 8192;   // candidates a pick CTA holds (1M context = 4,096 pages; a 2M pool = 8,192)
constexpr int SP_HD = 128, SP_NH = 32;

struct SparseArgs {
  const __nv_bfloat16* q;  // [T, 32, 128] this layer's queries
  const int32_t* desc;     // [nu + 1, SD]
  int nu;
  int32_t* tbl;            // page tables (real rows read, virtual rows written)
  int tbl_stride;
  const __nv_bfloat16* km;  // summaries [pages, Gl, nkv, 2, 128] (0 = min, 1 = max)
  int Gl, gl, nkv;
  float* qv;               // pooled queries [slots, 32, 128]
  unsigned* hmax;          // per (slot, head) max bound, as an order-preserving key
  float* sc;               // per candidate score
  int inrow;               // every unit is one row: the score kernel reads it from q (no pool launch)
};

// order-preserving u32 key of a non-NaN float (larger float -> larger key; every key of a float is > 0)
__device__ __forceinline__ unsigned sp_key(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float sp_unkey(unsigned k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// kref.sparse_summary for the pages a step wrote: ids int32 [M][2] = (page, valid slots from the page start); page 0
// (the zero page) or 0 slots: nothing. grid (M, Gl, nkv), 128 threads = dims.
__global__ void __launch_bounds__(128) kv_summary_kernel(const uint8_t* pk, const uint8_t* pks, const int32_t* ids,
                                                         __nv_bfloat16* km, int Gl, int nkv, int lmaj) {
  pdl_wait();
  const int e = blockIdx.x, gl = blockIdx.y, h = blockIdx.z, t = threadIdx.x;
  const int page = ids[2 * e], nv = ids[2 * e + 1];
  if (page > 0 && nv > 0) {
    float lo = __int_as_float(0x7f800000), hi = -lo;
    for (int s = 0; s < nv; ++s) {
      const int64_t row = kv_row(int64_t(page) * PAGE + s, Gl, gl, lmaj) * nkv + h;
      const uint32_t c = pk[row * 64 + (t >> 1)];
      const float v = e2m1_dev((t & 1) ? c >> 4 : c & 15u) * e4m3_to_f32(pks[row * 8 + (t >> 4)]);
      lo = fminf(lo, v);
      hi = fmaxf(hi, v);
    }
    __nv_bfloat16* o = km + ((int64_t(page) * Gl + gl) * nkv + h) * 2 * SP_HD;
    o[t] = __float2bfloat16_rn(lo + 0.f);  // (+0: -0 -> +0; exact in bf16)
    o[SP_HD + t] = __float2bfloat16_rn(hi + 0.f);
  }
  pdl_launch();
}

// kref.sparse_pool: grid (nu, 32 heads, SP_SUBMAX sub-queries), 128 threads = dims.
__global__ void __launch_bounds__(128) sparse_pool_kernel(SparseArgs p) {
  pdl_wait();
  const int32_t* d = p.desc + blockIdx.x * SD;
  const int n = d[SD_NROWS], h = blockIdx.y, sq = blockIdx.z, t = threadIdx.x, sub = max(d[SD_SUB], 1);
  if (n > 0 && sq * sub < n) {
    const int a = sq * sub, m = min(n, a + sub) - a;
    const __nv_bfloat16* q = p.q + (int64_t(d[SD_ROW0] + a) * SP_NH + h) * SP_HD + t;
    float acc = 0.f;
#pragma unroll 8
    for (int r = 0; r < m; ++r) acc = __fadd_rn(acc, __bfloat162float(q[int64_t(r) * SP_NH * SP_HD]));
    p.qv[(int64_t(d[SD_QV] + sq) * SP_NH + h) * SP_HD + t] = __fdiv_rn(acc, float(m));
  }
  pdl_launch();
}

// kref.sparse_scores (PASS2 = false: each (sub-query, head)'s max over the candidates into hmax) then (true) s = max
// over sub-queries and heads of (score - that max) per candidate into sc. Persistent CTAs over the block's score
// tiles: a tile = SP_PT candidates of one unit, a warp per candidate at a time (lane = q head), each sub-query staged
// once a tile. 256 threads. hmax starts at 0 (below every key): the pick kernel resets the unit's entries after use.
template <bool PASS2>
__global__ void __launch_bounds__(256) sparse_score_kernel(SparseArgs p) {
  __shared__ float qT[SP_HD][SP_NH];                   // the current pooled query, [d][head]
  __shared__ __align__(16) __nv_bfloat16 sm[8][2 * 2 * SP_HD];  // each warp's page summary [kv][min / max][d]
  __shared__ float red[8][SP_NH];
  __shared__ float hm[SP_NH];
  pdl_wait();
  const int total = p.desc[p.nu * SD], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float ninf = -__int_as_float(0x7f800000);
  int cur = -1;
  for (int t = blockIdx.x; t < total; t += gridDim.x) {
    int lo = 0, hi = p.nu - 1;  // the unit holding tile t: the last whose first tile <= t (model.py _tile_starts)
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (p.desc[mid * SD + SD_T0] <= t) lo = mid;
      else hi = mid - 1;
    }
    const int32_t* d = p.desc + lo * SD;
    const int nc = d[SD_NC], sub = max(d[SD_SUB], 1), nsq = (d[SD_NROWS] + sub - 1) / sub, centre = d[SD_SCORE];
    const int32_t* trow = p.tbl + int64_t(d[SD_TROW]) * p.tbl_stride + d[SD_NS];
    const int j0 = (t - d[SD_T0]) * SP_PT + warp, j1 = min(nc, j0 - warp + SP_PT);
    float best[SP_PT / 8];
#pragma unroll
    for (int i = 0; i < SP_PT / 8; ++i) best[i] = ninf;
    for (int sq = 0; sq < nsq; ++sq) {  // (block-uniform)
      const int qi = d[SD_QV] + sq;
      if (qi != cur) {
        __syncthreads();
        if (p.inrow) {  // (a one-row unit: its pooled query is the row itself, (0 + x) / 1)
          for (int i = threadIdx.x; i < SP_NH * SP_HD; i += 256)
            qT[i % SP_HD][i / SP_HD] = __fadd_rn(0.f, __bfloat162float(p.q[int64_t(d[SD_ROW0]) * SP_NH * SP_HD + i]));
        } else {
          for (int i = threadIdx.x; i < SP_NH * SP_HD; i += 256)
            qT[i % SP_HD][i / SP_HD] = p.qv[int64_t(qi) * SP_NH * SP_HD + i];
        }
        if (PASS2 && threadIdx.x < SP_NH) hm[threadIdx.x] = sp_unkey(p.hmax[qi * SP_NH + threadIdx.x]);
        __syncthreads();
        cur = qi;
      }
      float m = ninf;
#pragma unroll
      for (int i = 0; i < SP_PT / 8; ++i) {
        const int j = j0 + 8 * i;
        if (j >= j1) break;  // (warp-uniform)
        const int64_t page = trow[j];  // (32 lanes x 32 B = the page's 1 KB summary of this layer: 2 kv x min / max)
        const uint4* src = reinterpret_cast<const uint4*>(p.km + (page * p.Gl + p.gl) * 512);
        uint4* dst = reinterpret_cast<uint4*>(sm[warp]);
        __syncwarp();
        dst[2 * lane] = src[2 * lane];
        dst[2 * lane + 1] = src[2 * lane + 1];
        __syncwarp();
        const __nv_bfloat16* s = sm[warp] + (lane / (SP_NH / p.nkv)) * 2 * SP_HD;
        float acc = 0.f;
        if (centre) {
          for (int k = 0; k < SP_HD; ++k)
            acc = __fadd_rn(acc, __fmul_rn(qT[k][lane], __fmul_rn(__fadd_rn(__bfloat162float(s[k]),
                                                                            __bfloat162float(s[SP_HD + k])), 0.5f)));
        } else {
          for (int k = 0; k < SP_HD; ++k) {
            const float qd = qT[k][lane];
            acc = __fadd_rn(acc, fmaxf(__fmul_rn(qd, __bfloat162float(s[k])), __fmul_rn(qd, __bfloat162float(s[SP_HD + k]))));
          }
        }
        if constexpr (PASS2) best[i] = fmaxf(best[i], acc - hm[lane]);  // (one fp32 subtraction, as kref)
        else m = fmaxf(m, acc);
      }
      if constexpr (!PASS2) {
        red[warp][lane] = m;
        __syncthreads();
        if (warp == 0) {
#pragma unroll
          for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w][lane]);
          atomicMax(&p.hmax[qi * SP_NH + lane], sp_key(m));  // (a tile's first candidate always exists)
        }
        __syncthreads();
      }
    }
    if constexpr (PASS2) {
      const bool heads = d[SD_HEADS] != 0;  // (block-uniform)
#pragma unroll
      for (int i = 0; i < SP_PT / 8; ++i) {
        float v = best[i];
#pragma unroll
        for (int o = 8; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));  // (max over a kv head's 16)
        const float w = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
        if (j0 + 8 * i < j1) {
          if (heads && (lane & 15) == 0) p.sc[d[SD_SOFF] + (lane >> 4) * nc + j0 + 8 * i] = v;
          else if (!heads && lane == 0) p.sc[d[SD_SOFF] + j0 + 8 * i] = w;
        }
      }
    }
  }
  pdl_launch();
}

// exclusive scan of v over the 1024 threads (+ the total)
__device__ __forceinline__ int sp_scan(int v, int* ws, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) ws[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = ws[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += y;
    }
    ws[lane] = w;  // inclusive warp totals
  }
  __syncthreads();
  total = ws[31];
  return x - v + (warp ? ws[warp - 1] : 0);
}

// kref.sparse_pick + sparse.vtable: the unit's K largest scores (ties to the lower index) by a 32-step radix select
// of the K-th key, then sinks, the kept candidates ascending, the recent pages into virtual table row SD_OUT.
// grid (nu, 2 kv heads: the second only for per-head units), 1024 threads (thread i owns candidates [i E, i E + E):
// index order = thread order).
__global__ void __launch_bounds__(1024) sparse_pick_kernel(SparseArgs p) {
  __shared__ unsigned key[SP_NCMAX];
  __shared__ int ws[32];
  pdl_wait();
  const int32_t* d = p.desc + blockIdx.x * SD;
  const int kv = blockIdx.y;
  if (d[SD_NROWS] > 0 && (kv == 0 || d[SD_HEADS])) {  // (block-uniform)
    const int nc = d[SD_NC], K = d[SD_K], ns = d[SD_NS], rs = d[SD_RS], re = d[SD_RE], tid = threadIdx.x;
    const int32_t* src = p.tbl + int64_t(d[SD_TROW]) * p.tbl_stride;
    int32_t* dst = p.tbl + int64_t(d[SD_OUT] + kv) * p.tbl_stride;
    for (int i = tid; i < nc; i += 1024) key[i] = sp_key(p.sc[d[SD_SOFF] + kv * nc + i]);
    __syncthreads();
    unsigned tau = 0;  // K == nc: every key (> 0) is kept
    if (K < nc) {
      for (int b = 31; b >= 0; --b) {
        const unsigned c = tau | (1u << b);
        int n = 0;
        for (int i = tid; i < nc; i += 1024) n += key[i] >= c;
        int tot;
        sp_scan(n, ws, tot);
        if (tot >= K) tau = c;
      }
    }
    const int E = (nc + 1023) / 1024, i0 = tid * E, i1 = min(nc, i0 + E);
    int ngt = 0, neq = 0;
    for (int i = i0; i < i1; ++i) {
      ngt += key[i] > tau;
      neq += key[i] == tau;
    }
    int G, Q;
    const int pgt = sp_scan(ngt, ws, G);
    int peq = sp_scan(neq, ws, Q);
    const int need = K - G;
    int at = ns + pgt + min(peq, need);
    for (int i = i0; i < i1; ++i) {
      const bool eq = key[i] == tau;
      if (key[i] > tau || (eq && peq < need)) dst[at++] = src[ns + i];
      peq += eq;
    }
    for (int i = tid; i < ns; i += 1024) dst[i] = src[i];
    for (int i = tid; i < re - rs; i += 1024) dst[ns + K + i] = src[rs + i];
    const int sub = max(d[SD_SUB], 1), nsq = (d[SD_NROWS] + sub - 1) / sub;  // (the next layer's score pass 1
    if (kv == 0 && tid < nsq * SP_NH) p.hmax[d[SD_QV] * SP_NH + tid] = 0u;  // starts from 0 again)
  }
  pdl_launch();
}

}  // namespace mg
