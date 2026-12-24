// Decode megakernel (ARCHITECTURE §6 "decode megakernel", MG_MEGA=1): one persistent CTA per SM runs a plain decode
// step's 52 layers + lm_head from a host-built instruction table (mega_plan.h), with global counters for the
// dependencies instead of kernel boundaries. Warp 8 of every CTA streams that CTA's GEMV weight tiles, in table
// order and regardless of the dependencies, through a shared-memory ring (bulk copies + mbarriers), so DRAM keeps
// moving the next GEMVs' weights while the CTA's warps 0..7 wait for, or run, attention and glue.
//
// Bits: the GEMV consumers run w4a4_decode / w4a16_decode_main's per-element chain (the same mma.sync calls on the same
// fragments, k-steps ascending; only the bytes come from shared memory) and gemm.cuh's epilogue; the SwiGLU amax
// partial (an exact, order-free max) is folded with an integer atomicMax instead of the CTA reduction. Every other
// instruction runs the existing kernel's own source: glue.cuh / attn.cuh / drafter.cuh are included below with
// __global__ turned into an inlined __device__ function and blockIdx / gridDim / blockDim / __syncthreads redirected to
// the instruction's virtual block (named barrier 1 over its threads). post_edit_residual_v2 alone is restated
// (mega_post) because its 28 KB of static shared memory per instantiation would not fit twice next to the ring; its
// operations and order are the kernel's. So decode == prefill, batched == alone and spec == plain hold as before.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cmath>
#include <cstring>

#include "index.h"
#include "mega_plan.h"
#include "smem.h"

namespace mg {
// the virtual block of the instruction a CTA runs (set by thread 0 before the body, read through the macros below)
__shared__ uint3 g_mega_vb, g_mega_vg, g_mega_vd;
__device__ __forceinline__ uint3 mega_vbi() { return g_mega_vb; }
__device__ __forceinline__ dim3 mega_vgd() { return dim3(g_mega_vg.x, g_mega_vg.y, g_mega_vg.z); }
__device__ __forceinline__ dim3 mega_vbd() { return dim3(g_mega_vd.x, 1, 1); }
// (barrier.sync, not bar.sync = barrier.sync.aligned: thread 0 may still be spinning / issuing when the rest of its
// warp reaches a barrier, and an aligned barrier needs the whole warp converged)
__device__ __forceinline__ void mega_vsync() { asm volatile("barrier.sync 1, %0;" ::"r"(g_mega_vd.x) : "memory"); }
}  // namespace mg

#pragma push_macro("__global__")
#pragma push_macro("__launch_bounds__")
#pragma push_macro("__maxnreg__")
#pragma push_macro("__syncthreads")
#undef __global__
#define __global__ __device__ __forceinline__
#undef __launch_bounds__
#define __launch_bounds__(...)
#undef __maxnreg__
#define __maxnreg__(...)
#define __syncthreads() ::mg::mega_vsync()
#define blockIdx (::mg::mega_vbi())
#define gridDim (::mg::mega_vgd())
#define blockDim (::mg::mega_vbd())
#include "glue.cuh"
#include "gemm.cuh"
#include "attn.cuh"
#include "drafter.cuh"
#undef blockIdx
#undef gridDim
#undef blockDim
#pragma pop_macro("__syncthreads")
#pragma pop_macro("__maxnreg__")
#pragma pop_macro("__launch_bounds__")
#pragma pop_macro("__global__")

namespace mg {

// ---------------------------------------------------------------------------------------------------- records
struct MegaGemv {
  const uint8_t* w;   // repacked codes / scales (index.h tile order)
  const uint8_t* ws;
  const void* a;      // W4A4: activation codes [1, K/2]; W4A16: x bf16 [1, K]
  const uint8_t* as;  // W4A4: activation scales [1, K/16]
  const float* gs;    // W4A4: activation global scale [1]
  void* out;          // fp32 [1, N] or (SwiGLU) bf16 m [1, N/2]
  float* amax;        // SwiGLU: [1, N/256], zeroed before the step (atomicMax of non-negative floats)
  int N, K, epi;
  float ws2, softcap;
};
struct MegaAttn {
  AttnArgs a;
  const int32_t* row_cta;  // the combine's row -> CTA entry
};
struct MegaDaq {
  const __nv_bfloat16* m;
  const float* amax;
  uint8_t* codes;
  uint8_t* scales;
  float* gs;
  int F;
};
struct alignas(16) MegaRec {
  int kind, next, pad1, pad2;  // next: MK_POST's NEXT (1 bf16 h, 2 act-quant)
  union {
    MegaGemv g;
    QkvgArgs q;
    MegaAttn at;
    PostArgs po;
    MegaDaq dq;
    HeadArgs hd;
  };
};
static_assert(sizeof(MegaRec) <= MEGA_REC, "mega record");

// the attention bodies' AttnArgs also travel in the kernel parameters (__grid_constant__): there, as in the
// attention kernels themselves, its fields are constant-bank operands; a copy in shared or global memory would have
// to be held in registers through the whole body (the stores in between may alias it), ~40 more than 255 allow
constexpr int MEGA_PATTN = 56;
struct MegaParams {
  const int32_t* tab;  // [n][MF_NF]
  const uint8_t* rec;  // [n][MEGA_REC]
  int* cnt;            // [n] task completions, zeroed before the step
  int n;
  int l2ahead;         // MG_MEGA_L2: chunks past the issue cursor to prefetch into L2 (0: none)
  volatile int* trace; // MG_MEGA_TRACE: host-mapped [CTA][4] = (instruction, phase, aux, -), or null
  long long hang;      // watchdog: SM clocks a wait may take before it traps (MG_MEGA_HANG_S; sanitizers run slow)
  long long* prof;     // MG_MEGA_PROF: device int64 [CTA][MEGA_NPROF] phase totals of thread 0 (mega_prof), or null
  const int16_t* tasks; // [CTA][1 + MEGA_TMAX]: count, then the instructions this CTA has work in, ascending
  AttnArgs attn[MEGA_PATTN];  // MK_ATTN_RING / MK_ATTN_C3 records, slot MF_PSLOT
};
static_assert(sizeof(MegaParams) <= 32000, "mega: kernel parameters");

// dynamic shared memory: [ring: MEGA_SLOTS chunks | glue region (mega_post's sm / parts / ys, a GEMV's x)]. An
// exclusive (attention) body owns all of it: the ring is drained then, and the CTA runs one task at a time.
constexpr int MEGA_SLOTS = 15;
constexpr int MEGA_GLUE_OFF = MEGA_SLOTS * MEGA_CH_BYTES;
constexpr int MEGA_GLUE_FLOATS = 264 + 64 + 6656;
constexpr int mega_max(int a, int b) { return a > b ? a : b; }
constexpr int MEGA_DYN =
    mega_max(mega_max(MEGA_GLUE_OFF + MEGA_GLUE_FLOATS * 4, CoopSmem<KS_RING>::BYTES), Coop3Smem::BYTES);
static_assert(MEGA_DYN <= SMEM_LIMIT - 1024, "mega: dynamic smem + ~0.8 KB static");
static_assert(2 * 6656 <= MEGA_GLUE_FLOATS * 4 && 19968 / 2 + 19968 / 16 <= MEGA_GLUE_FLOATS * 4, "mega: x staging");
static_assert(MEGA_SLOTS >= MEGA_TASK_WARPS, "mega: a chunk per warp in flight");

__device__ __forceinline__ void mega_tsync() { asm volatile("barrier.sync 2, 256;" ::: "memory"); }
// a wait that outlives any real one (P.hang: ~8 s of SM clocks by default) is a protocol fault: trap (a CUDA error in the window) rather
// than hang the GPU until the window's timeout
// MG_MEGA_TRACE: thread 0 of each CTA leaves (instruction, phase, aux) in host-mapped memory, which the host can read
// after a fault (mega.py Mega.trace_report). Phases: 1 waiting for dep instruction aux, 2 running (aux = kind),
// 3 done, 4 waiting for ring chunk aux, 5 waiting for the GEMV warps, 9 watchdog (aux = what it waited on).
enum MegaPhase : int { MP_DEPS = 1, MP_RUN = 2, MP_DONE = 3, MP_CHUNK = 4, MP_WARPS = 5, MP_HANG = 9 };
__device__ __forceinline__ void mega_trace(volatile int* tr, int i, int phase, int aux) {
  if (tr == nullptr) return;
  volatile int* t = tr + 4 * blockIdx.x;
  t[0] = i;
  t[2] = aux;
  t[1] = phase;
  __threadfence_system();
}
// (tr: the trace, or null; i / aux: what is being waited on, recorded before the trap)
__device__ __forceinline__ void mega_hang_check(long long t0, long long hang, volatile int* tr, int i, int aux) {
  if (clock64() - t0 > hang) {
    if (tr != nullptr) {
      volatile int* t = tr + 4 * blockIdx.x;
      t[3] = t[1];  // (the phase it was in)
      mega_trace(tr, i, MP_HANG, aux);
    }
    __trap();
  }
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// an exclusive (attention) instruction's virtual block v touches the dynamic shared memory: the issuer must have
// stopped before it. attn_coop_kernel returns before any shared-memory access when its group is past the row's keys,
// so those blocks need no pause; attn_coop3_kernel writes its unit prefix sums first, so every block does.
__device__ __forceinline__ bool mega_live(int kind, const MegaRec& r, int v, int gx, int gy) {
  if (kind != MK_ATTN_RING) return true;
  int x, y, z;
  mega_vblock(v, gx, gy, &x, &y, &z);
  const AttnArgs& p = r.at.a;
  const KeyRange kr = cta_keys<128, QM_GQA, KS_RING>(p, p.cta[x]);
  return group_of(kr.first, p.G) + z <= group_of(kr.last, p.G);  // (vsel = csel = 0 in mega records: no coop_skip)
}

// ------------------------------------------------------------------------ post_edit_residual_v2, restated
// glue.cuh post_edit_residual_v2_kernel's operations in its order with the shared arrays passed in (sm 264, parts,
// ys H floats). x is read after the dependency wait (the kernel's xpre read the same values before its PDL wait).
template <int EPT, int NEXT>
__device__ __forceinline__ void mega_post(const PostArgs& p, int64_t row, float* sm, float* parts, float* ys) {
  // (registers: the kernel keeps gain / v / x / the next gain in registers ahead of its PDL wait; here each is read
  // where it is used, so the body stays far below the attention bodies' count. Same values, same operations.)
  constexpr int H = 256 * EPT, NP = H / PART, QW = (NP + 7) / 8;
  const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
  const bool edit = p.v != nullptr, own_parts = edit && p.cparts == nullptr;
  float* xr = p.x + row * H;
  const float* yr = p.y + row * H;
  float y[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) y[i] = yr[j + 256 * i];
  if (edit) {
    if (!own_parts) {
      for (int q = j; q < NP; q += 256) parts[q] = p.cparts[row * NP + q];
    } else {
#pragma unroll
      for (int i = 0; i < EPT; ++i) ys[j + 256 * i] = y[i];
      mega_vsync();
#pragma unroll
      for (int k = 0; k < QW; ++k) {
        const int q = warp + 8 * k;
        if (q < NP) {
          const float4 yy = *reinterpret_cast<const float4*>(ys + q * PART + 4 * lane);
          const float4 vv = __ldg(reinterpret_cast<const float4*>(p.v + q * PART + 4 * lane));
          float a = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(yy.x, vv.x), __fmul_rn(yy.y, vv.y)), __fmul_rn(yy.z, vv.z)),
                              __fmul_rn(yy.w, vv.w));
          a = tree32(a);
          if (lane == 0) parts[q] = a;
        }
      }
    }
    mega_vsync();
    float c = parts[0];
#pragma unroll
    for (int q = 1; q < NP; ++q) c = __fadd_rn(c, parts[q]);
    const float t = __fmul_rn(p.s, c);
#pragma unroll
    for (int i = 0; i < EPT; ++i) y[i] = __fsub_rn(y[i], __fmul_rn(t, __ldg(p.v + j + 256 * i)));
  }
  const float r = rms_r(tree256(lane_sumsq(y), sm), float(H), p.eps);
  if (p.z != nullptr) {
#pragma unroll
    for (int i = 0; i < EPT; ++i) p.z[row * H + j + 256 * i] = __fmul_rn(__fmul_rn(y[i], r), __ldg(p.gain + j + 256 * i));
  }
#pragma unroll
  for (int i = 0; i < EPT; ++i) {  // y becomes xn = x + (y r) g in place
    y[i] = __fadd_rn(xr[j + 256 * i], __fmul_rn(__fmul_rn(y[i], r), __ldg(p.gain + j + 256 * i)));
    xr[j + 256 * i] = y[i];
  }
  if constexpr (NEXT != 0) {
    float g2[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) g2[i] = __ldg(p.gain2 + j + 256 * i);
    norm_out_g<EPT, NEXT>(y, g2, p.eps2, row, p.next, sm, ys);  // (ys is free by now)
  }
}

// ------------------------------------------------------------------------------------------------- the issuer
// Thread 0 keeps the ring full: the CTA's GEMV chunks in table order (mega_seq inside an instruction), each into the
// slot its predecessor S chunks back has freed. It refills whenever it would otherwise wait (dependency spins, the end
// of a GEMV) and after each chunk its own warp consumes, so DRAM streams the next GEMVs' weights while this CTA runs
// or waits for attention and glue. A live exclusive instruction on this CTA stops the cursor until the task warps are
// done with it (the attention body uses the ring's memory, which is empty by then). Only thread 0 touches this state.
struct MegaIssuer {
  int F;        // next chunk (CTA sequence number)
  int ii;       // instruction under the cursor (P.n: none left)
  int blocked;  // the exclusive instruction the cursor waits at, or -1
  int lo, nt, nc, ks, a4, v, k, u, nw;
  const uint8_t* w;
  const uint8_t* ws;
};

// the static shared state (the ring and the glue region are the dynamic part), by symbol: nothing of it occupies
// registers across the task loop (the attention bodies need nearly all 255)
__shared__ uint64_t g_mega_full[MEGA_SLOTS], g_mega_empty[MEGA_SLOTS];
__shared__ int g_mega_done;  // GEMV warps finished (monotonic, 8 per GEMV task)
__shared__ int g_mega_gemvs;  // GEMV tasks this CTA ran (thread 0)
__shared__ MegaIssuer g_mega_iss;
__shared__ MegaIssuer g_mega_hint;  // (MG_MEGA_L2: a second cursor up to l2ahead chunks ahead, hints only)
__shared__ __align__(16) uint8_t g_mega_rec[MEGA_REC];
extern __shared__ __align__(128) uint8_t mega_dyn[];

// MG_MEGA_PROF: thread 0's clock64 totals per phase (window: where the step's time goes), written at the kernel's end
enum MegaProf : int {
  MPF_DEPS = 0,    // dependency waits (counter spins)
  MPF_GEMV = 1,    // GEMV tasks, staging x to release (thread 0's view: its tiles + the warps' end)
  MPF_RING = 2,    // inside MPF_GEMV: thread 0 waiting for its chunks (issued, then landed)
  MPF_WARPS = 3,   // inside MPF_GEMV: thread 0 waiting for the other warps' tiles
  MPF_ATTN = 4,    // attention bodies + combine
  MPF_GLUE = 5,    // qkvg_post, post, down_act_quant, taps
  MPF_ISSUE = 6,   // thread 0 inside the issuer (any context)
  MPF_TOTAL = 7,   // the whole kernel, SM clocks
  MPF_NS = 8,      // the whole kernel, globaltimer ns (cycles -> time)
  MPF_CHUNKS = 9,  // chunks thread 0 issued itself
  MPF_LOCK_OK = 10,    // issuer try-lock taken (any thread)
  MPF_LOCK_FAIL = 11,  // issuer try-lock found held (any thread): contention
  MEGA_NPROF = 12,
};
__shared__ long long g_mega_prof[MEGA_NPROF];
__shared__ int g_mega_lock;  // the issuer's try-lock: any warp's lane 0 may refill the ring (thread 0 alone was too slow)
__shared__ int16_t g_mega_tasks[MEGA_TMAX];  // this CTA's instructions (window #4: walking all 526 rows from L2 per CTA,
__shared__ int g_mega_ntasks;                // ~10 dependent loads an instruction, sat on every hand-off)
__device__ __forceinline__ long long mega_clk(const MegaParams& P) { return P.prof != nullptr ? clock64() : 0; }
__device__ __forceinline__ void mega_pacc(const MegaParams& P, int k, long long t0) {
  if (P.prof != nullptr) g_mega_prof[k] += clock64() - t0;
}
__device__ __forceinline__ unsigned long long mega_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ const MegaRec& mega_rec(const MegaParams& P, int i) {
  return *reinterpret_cast<const MegaRec*>(P.rec + int64_t(i) * MEGA_REC);
}

__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(done) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return done != 0;
}

__device__ __forceinline__ bool mbar_try(uint64_t* bar, uint32_t parity) {  // (may suspend for a while: common.cuh)
  uint32_t done;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(done) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return done != 0;
}

// the next stop from s.ii on: a GEMV with tiles on this CTA, or a live exclusive instruction mapped to it (stops:
// false, the L2 hint cursor, which runs over exclusive instructions: a prefetch never touches shared memory)
// (s.ii: a position in this CTA's task list; s.blocked: an instruction index)
__device__ __forceinline__ void iss_seek(MegaIssuer& s, const MegaParams& P, int c, bool stops = true) {
  for (; s.ii < g_mega_ntasks; ++s.ii) {
    const int ins = g_mega_tasks[s.ii];
    const int32_t* row = P.tab + int64_t(ins) * MF_NF;
    const int kind = __ldg(row + MF_KIND);
    if (kind == MK_GEMV_A16 || kind == MK_GEMV_A4) {
      int lo, hi;
      mega_range(__ldg(row + MF_ITEMS), __ldg(row + MF_CTA0), __ldg(row + MF_NCTA), c, &lo, &hi);
      if (lo >= hi) continue;
      const MegaGemv& g = mega_rec(P, ins).g;
      s.lo = lo;
      s.nt = hi - lo;
      s.ks = __ldg(row + MF_KS);
      s.nc = s.ks / MEGA_CH_STEPS;
      s.a4 = kind == MK_GEMV_A4;
      s.v = s.k = s.u = 0;
      s.nw = min(MEGA_TASK_WARPS, s.nt);
      s.w = g.w;
      s.ws = g.ws;
      return;
    }
    if (stops && __ldg(row + MF_EXCL)) {
      const int v = c - __ldg(row + MF_CTA0);
      if (v >= 0 && v < __ldg(row + MF_ITEMS) &&
          mega_live(kind, mega_rec(P, ins), v, __ldg(row + MF_GX), __ldg(row + MF_GY))) {
        s.blocked = ins;
        return;
      }
    }
  }
}

__device__ __forceinline__ void iss_fill_locked(MegaIssuer& s, const MegaParams& P, int c) {
  uint8_t* ring = mega_dyn;
  uint64_t* full = g_mega_full;
  uint64_t* empty = g_mega_empty;
  while (s.ii < g_mega_ntasks && s.blocked < 0) {
    const int slot = s.F % MEGA_SLOTS;
    if (s.F >= MEGA_SLOTS && !mbar_test(&empty[slot], uint32_t(s.F / MEGA_SLOTS - 1) & 1u)) return;
    const int64_t rt = s.lo + s.v * MEGA_TASK_WARPS + s.u;
    uint8_t* dst = ring + slot * MEGA_CH_BYTES;
    mbar_expect_tx(&full[slot], MEGA_CH_BYTES);
    bulk_g2s(dst, s.w + mega_codes_off(rt, s.ks, s.k), MEGA_CH_CODES, &full[slot]);
    bulk_g2s(dst + MEGA_CH_CODES, s.ws + mega_scales_off(rt, s.ks, s.k, s.a4 != 0), MEGA_CH_BYTES - MEGA_CH_CODES,
             &full[slot]);
    __threadfence_block();  // (the slot is armed before a warp can see it issued: mega_gemv's guard)
    *reinterpret_cast<volatile int*>(&s.F) = s.F + 1;
    if (P.prof != nullptr && threadIdx.x == 0) ++g_mega_prof[MPF_CHUNKS];
    if (++s.u < s.nw) continue;  // (mega_seq: tile fastest, then chunk, then wave)
    s.u = 0;
    if (++s.k < s.nc) continue;
    s.k = 0;
    if (++s.v * MEGA_TASK_WARPS < s.nt) {
      s.nw = min(MEGA_TASK_WARPS, s.nt - s.v * MEGA_TASK_WARPS);
      continue;
    }
    ++s.ii;
    iss_seek(s, P, c);
  }
  if (P.l2ahead > 0) {  // MG_MEGA_L2: hint the chunks after the ring into L2 (the same order; no architectural effect)
    MegaIssuer& h = g_mega_hint;
    const int lim = s.F + P.l2ahead;
    while (h.ii < g_mega_ntasks && h.F < lim) {
      if (h.F >= s.F) {  // (one bulk L2 prefetch per part: window #3's 36 per-line prefetches cost issue time)
        const int64_t rt = h.lo + h.v * MEGA_TASK_WARPS + h.u;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(h.w + mega_codes_off(rt, h.ks, h.k)),
                     "r"(MEGA_CH_CODES) : "memory");
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(h.ws + mega_scales_off(rt, h.ks, h.k, h.a4 != 0)),
                     "r"(MEGA_CH_BYTES - MEGA_CH_CODES) : "memory");
      }
      ++h.F;
      if (++h.u < h.nw) continue;
      h.u = 0;
      if (++h.k < h.nc) continue;
      h.k = 0;
      if (++h.v * MEGA_TASK_WARPS < h.nt) {
        h.nw = min(MEGA_TASK_WARPS, h.nt - h.v * MEGA_TASK_WARPS);
        continue;
      }
      ++h.ii;
      iss_seek(h, P, c, false);
    }
  }
}


// any thread: refill under the try-lock (a holder is already refilling: nothing to do). The lock's atomics and
// fences order the issuer state between the threads that take turns.
__device__ __forceinline__ void iss_fill(MegaIssuer& s, const MegaParams& P, int c) {
  const long long t0 = threadIdx.x == 0 ? mega_clk(P) : 0;
  if (atomicCAS(&g_mega_lock, 0, 1) == 0) {
    __threadfence_block();
    iss_fill_locked(s, P, c);
    __threadfence_block();
    atomicExch(&g_mega_lock, 0);
    if (P.prof != nullptr) atomicAdd(reinterpret_cast<unsigned long long*>(&g_mega_prof[MPF_LOCK_OK]), 1ull);
  } else if (P.prof != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&g_mega_prof[MPF_LOCK_FAIL]), 1ull);
  }
  if (threadIdx.x == 0) mega_pacc(P, MPF_ISSUE, t0);
}
// thread 0, after an exclusive instruction: move the cursor on (must happen: waits for the lock)
__device__ __forceinline__ void iss_pass(MegaIssuer& s, const MegaParams& P, int c) {
  while (atomicCAS(&g_mega_lock, 0, 1) != 0) __nanosleep(20);
  __threadfence_block();
  s.blocked = -1;
  ++s.ii;
  iss_seek(s, P, c);
  iss_fill_locked(s, P, c);
  __threadfence_block();
  atomicExch(&g_mega_lock, 0);
}

// ------------------------------------------------------------------------------------------- GEMV consumers
// One warp per 16-row tile (tiles lo + w, lo + w + 8, ...), its chunks from the ring in mega_seq order; x staged in
// shared memory (xs). Per element: w4a4_decode / w4a16_decode_main's mma chain at T = 1 (NT = 1, RT = 1).
template <bool A4>
__device__ __forceinline__ void mega_gemv(const MegaGemv& g, int lo, int hi, int base, int ks, const MegaParams& P,
                                          int c, const uint8_t* xs, int ins) {
  const uint8_t* ring = mega_dyn;
  uint64_t* full = g_mega_full;
  uint64_t* empty = g_mega_empty;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, g4 = lane >> 2;
  const int nc = ks / MEGA_CH_STEPS, nt = hi - lo;
  GemmArgs ga{};
  ga.out = g.out;
  ga.T = 1;
  ga.N = g.N;
  ga.K = g.K;
  ga.ws2 = g.ws2;
  ga.softcap = g.softcap;
  ga.gs = g.gs;
  ga.amax = g.amax;
  for (int i = warp; i < nt; i += MEGA_TASK_WARPS) {
    const int64_t rt = lo + i;
    float acc[1][1][4] = {{{0.f, 0.f, 0.f, 0.f}}};
    for (int k = 0; k < nc; ++k) {
      const int seq = base + mega_seq(nt, nc, i, k), slot = seq % MEGA_SLOTS;
      const uint32_t par = uint32_t(seq / MEGA_SLOTS) & 1u;
      // Window mega #2's fault: a warp may reach chunk seq while the slot's previous use (another warp's chunk, seq
      // - 15) has not landed or not even been issued; the parity wait cannot tell phase u from u - 2, so it passed,
      // read stale bytes and released the slot early, and the slot was re-armed twice in one phase (mega.ring_replay
      // reproduces it on the real shapes). So first wait until thread 0 has issued this chunk: then the previous use
      // was consumed and this one armed, and the parity names this use. (Thread 0 issues every chunk: it polls and
      // keeps issuing while it waits; the others may suspend in try_wait.)
      const long long t0 = clock64();
      while (*reinterpret_cast<volatile int*>(&g_mega_iss.F) <= seq) {
        if (lane == 0) iss_fill(g_mega_iss, P, c);
        else __nanosleep(20);
        mega_hang_check(t0, P.hang, threadIdx.x == 0 ? P.trace : nullptr, ins, -2 - seq);
      }
      __threadfence_block();
      while (threadIdx.x == 0 ? !mbar_test(&full[slot], par) : !mbar_try(&full[slot], par)) {
        if (threadIdx.x == 0) iss_fill(g_mega_iss, P, c);
        mega_hang_check(t0, P.hang, threadIdx.x == 0 ? P.trace : nullptr, ins, seq);
      }
      __syncwarp();
      if (threadIdx.x == 0 && P.prof != nullptr) g_mega_prof[MPF_RING] += clock64() - t0;
      const uint8_t* ch = ring + slot * MEGA_CH_BYTES;
#pragma unroll
      for (int q = 0; q < MEGA_CH_STEPS; ++q) {
        const int s = k * MEGA_CH_STEPS + q;
        const uint4 a = *reinterpret_cast<const uint4*>(ch + q * 512 + lane * 16);
        if constexpr (A4) {
          const uint32_t sa = *reinterpret_cast<const uint32_t*>(ch + MEGA_CH_CODES + q * 64 + sfa_row(lane) * 4);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xs + s * 32 + 4 * t);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xs + s * 32 + 16 + 4 * t);
          const uint32_t sb = *reinterpret_cast<const uint32_t*>(xs + g.K / 2 + s * 4);
          mma_nvf4(acc[0][0], reinterpret_cast<const uint32_t*>(&a), b0, b1, sa, sb);
        } else {
          const uint32_t sa =
              *reinterpret_cast<const uint16_t*>(ch + MEGA_CH_CODES + (q >> 2) * 256 + lane * 8 + 2 * (q & 3));
          const uint4 x0 = *reinterpret_cast<const uint4*>(xs + s * 128 + 32 * t);
          const uint4 x1 = *reinterpret_cast<const uint4*>(xs + s * 128 + 32 * t + 16);
          const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
          uint32_t ag[8], ah[8];
          w4a16_dequant(a, sa, ag, ah);
#pragma unroll
          for (int m = 0; m < 4; ++m)
            mma_bf16(acc[0][0], ag[2 * m], ah[2 * m], ag[2 * m + 1], ah[2 * m + 1], xw[2 * m], xw[2 * m + 1]);
        }
      }
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(&empty[slot]);
        iss_fill(g_mega_iss, P, c);  // (every warp refills the slot it frees, when the lock is free)
      }
    }
    if constexpr (A4) {
      if (g.epi == EPI_SWIGLU) {  // gemm.cuh epilogue<EPI_SWIGLU>'s per-element work; the partial via atomicMax
        const int half = g.N / 2;
        __nv_bfloat16* m = reinterpret_cast<__nv_bfloat16*>(g.out);
        const int64_t col = rt * 8 + g4;
        float mx[2] = {0.f, 0.f};
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 2 * t + e;
          const float al = tok < 1 ? __fdiv_rn(g.ws2, g.gs[tok]) : 0.f;
          const float gg = __fmul_rn(acc[0][0][e], al), uu = __fmul_rn(acc[0][0][2 + e], al);
          const __nv_bfloat16 mv = __float2bfloat16_rn(__fmul_rn(silu_f(gg), uu));
          if (tok < 1) {
            m[int64_t(tok) * half + col] = mv;
            mx[e] = fmaxf(mx[e], fabsf(__bfloat162float(mv)));
          }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], o));
        // (mx >= +0 and never NaN: the int order of the bits is the float order, so the max is exact in any order)
        if (g4 == 0)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (2 * t + e < 1)
              atomicMax(reinterpret_cast<int*>(g.amax) + int64_t(2 * t + e) * (half / PART) + rt / 16,
                        __float_as_int(mx[e]));
      } else {
        epilogue<EPI_PLAIN, true, 1, 1>(ga, acc, rt, 0, nullptr, warp, MEGA_TASK_WARPS, 0);
      }
    } else {
      if (g.epi == EPI_SOFTCAP) epilogue<EPI_SOFTCAP, false, 1, 1>(ga, acc, rt, 0, nullptr, warp, MEGA_TASK_WARPS, 0);
      else epilogue<EPI_PLAIN, false, 1, 1>(ga, acc, rt, 0, nullptr, warp, MEGA_TASK_WARPS, 0);
    }
  }
}

// attn_coop_kernel<KS_RING>'s body as its own function: inlined next to attn_coop3_kernel's, ptxas spills a few
// registers that neither needs alone (each fits 255). Called, it gets its own allocation, no stack frame (gate).
__device__ __noinline__ void mega_ring_body(const AttnArgs& p) { attn_coop_kernel<KS_RING, false>(p); }

// ------------------------------------------------------------------------------------------- the task loop
__device__ __forceinline__ void mega_wait(const MegaParams& P, const int32_t* row, int c, int i) {
  if (threadIdx.x == 0) {
    int dj[MEGA_MAXDEP], dn[MEGA_MAXDEP];
#pragma unroll
    for (int d = 0; d < MEGA_MAXDEP; ++d) {  // (one round of loads: the needs ride in the row)
      dj[d] = __ldg(row + MF_DEP0 + d);
      dn[d] = __ldg(row + MF_NEED0 + d);
    }
#pragma unroll  // (constant indices: dj / dn stay in registers, no stack frame)
    for (int d = 0; d < MEGA_MAXDEP; ++d) {
      const int j = dj[d];
      if (j < 0) continue;
      const int need = dn[d];
      mega_trace(P.trace, i, MP_DEPS, j);
      const long long t0 = clock64();
      int nap = 16;
      while (ld_acquire(P.cnt + j) < need) {
        iss_fill(g_mega_iss, P, c);
        __nanosleep(nap);
        nap = min(nap * 2, 256);  // (backoff: 170 CTAs poll one L2 line; short first naps keep the hand-off fast)
        mega_hang_check(t0, P.hang, P.trace, i, j);
      }
      if (P.prof != nullptr) g_mega_prof[MPF_DEPS] += clock64() - t0;
    }
  }
  mega_tsync();
}

__device__ __forceinline__ void mega_release(const MegaParams& P, int i) {  // (thread 0, after a CTA-scope sync)
  __threadfence();
  atomicAdd(P.cnt + i, 1);
}

__global__ void __launch_bounds__(MEGA_THREADS, 1) mega_kernel(const __grid_constant__ MegaParams P) {
  const int tid = threadIdx.x, c = blockIdx.x;
  const long long k0 = mega_clk(P);
  const unsigned long long g0 = P.prof != nullptr ? mega_gtime() : 0;
  int base = 0;
  MegaIssuer& s = g_mega_iss;
  {  // this CTA's task list -> shared memory, every thread (one round of loads)
    const int16_t* tl = P.tasks + int64_t(c) * (1 + MEGA_TMAX) + 1;
    for (int k = tid; k < MEGA_TMAX; k += MEGA_THREADS) g_mega_tasks[k] = __ldg(tl + k);
  }
  __syncthreads();
  if (tid == 0) {
    for (int k = 0; k < MEGA_SLOTS; ++k) {
      mbar_init(&g_mega_full[k], 1);
      mbar_init(&g_mega_empty[k], 1);
    }
    g_mega_done = 0;
    g_mega_gemvs = 0;
    g_mega_lock = 0;
    for (int k = 0; k < MEGA_NPROF; ++k) g_mega_prof[k] = 0;
    int nt = 0;  // (the list is in shared memory already; MG_MEGA_N: only instructions < P.n)
    const int cnt = P.tasks[int64_t(c) * (1 + MEGA_TMAX)];
    while (nt < cnt && g_mega_tasks[nt] < P.n) ++nt;
    g_mega_ntasks = nt;
    mbar_init_fence();
    s.F = 0;
    s.ii = 0;
    s.blocked = -1;
    g_mega_hint.F = 0;
    g_mega_hint.ii = 0;
    g_mega_hint.blocked = -1;
    iss_seek(g_mega_hint, P, c, false);
    iss_seek(s, P, c);
    iss_fill(s, P, c);
  }
  __syncthreads();
  uint8_t* glue = mega_dyn + MEGA_GLUE_OFF;
  float* gsm = reinterpret_cast<float*>(glue);
  const int ntasks = g_mega_ntasks;
  for (int t = 0; t < ntasks; ++t) {
    const int i = g_mega_tasks[t];
    const int32_t* row = P.tab + int64_t(i) * MF_NF;
    if (tid == 0 && t + 1 < ntasks) {  // the next task's row and record head into L1 meanwhile
      const int nx = g_mega_tasks[t + 1];
      asm volatile("prefetch.global.L1 [%0];" ::"l"(P.tab + int64_t(nx) * MF_NF));
      asm volatile("prefetch.global.L1 [%0];" ::"l"(P.tab + int64_t(nx) * MF_NF + 16));
      asm volatile("prefetch.global.L1 [%0];" ::"l"(P.rec + int64_t(nx) * MEGA_REC));
    }
    const int kind = __ldg(row + MF_KIND), items = __ldg(row + MF_ITEMS), cta0 = __ldg(row + MF_CTA0);
    if (kind == MK_GEMV_A16 || kind == MK_GEMV_A4) {
      int lo, hi;
      mega_range(items, cta0, __ldg(row + MF_NCTA), c, &lo, &hi);
      if (lo >= hi) continue;
      const MegaGemv& g = mega_rec(P, i).g;
      const int ks = __ldg(row + MF_KS);
      mega_wait(P, row, c, i);
      // x -> shared memory (read through L2: written by other CTAs of this kernel)
      const bool a4 = kind == MK_GEMV_A4;
      const int nx = a4 ? g.K / 2 / 16 : g.K * 2 / 16, ns = a4 ? g.K / 16 / 16 : 0;
      for (int k = tid; k < nx + ns; k += MEGA_THREADS) {
        const uint4* src = k < nx ? reinterpret_cast<const uint4*>(g.a) + k : reinterpret_cast<const uint4*>(g.as) + (k - nx);
        reinterpret_cast<uint4*>(glue)[k] = __ldcg(src);
      }
      mega_tsync();
      if (tid == 0) mega_trace(P.trace, i, MP_RUN, kind);
      const long long tg = mega_clk(P);
      if (a4) mega_gemv<true>(g, lo, hi, base, ks, P, c, glue, i);
      else mega_gemv<false>(g, lo, hi, base, ks, P, c, glue, i);
      base += (hi - lo) * (ks / MEGA_CH_STEPS);
      // every warp's outputs, then the release; thread 0 keeps refilling meanwhile (the other warps go on to the
      // next instruction's wait, whose barrier also keeps the glue region's x alive until every warp is done)
      __threadfence_block();
      __syncwarp();
      if ((tid & 31) == 0) atomicAdd(&g_mega_done, 1);
      if (tid == 0) {
        const int target = MEGA_TASK_WARPS * ++g_mega_gemvs;
        const long long t0 = clock64();
        const long long tw = mega_clk(P);
        while (*reinterpret_cast<volatile int*>(&g_mega_done) < target) {
          iss_fill(s, P, c);
          mega_hang_check(t0, P.hang, P.trace, i, -1);
        }
        mega_pacc(P, MPF_WARPS, tw);
        mega_pacc(P, MPF_GEMV, tg);
        __threadfence_block();
        mega_release(P, i);
        mega_trace(P.trace, i, MP_DONE, kind);
      }
    } else {
      const int v = c - cta0;
      if (v < 0 || v >= items) continue;
      const int gx = __ldg(row + MF_GX), gy = __ldg(row + MF_GY), nth = __ldg(row + MF_NTH);
      mega_wait(P, row, c, i);
      const uint4* rs = reinterpret_cast<const uint4*>(P.rec + int64_t(i) * MEGA_REC);
      for (int k = tid; k < MEGA_REC / 16; k += MEGA_THREADS) reinterpret_cast<uint4*>(g_mega_rec)[k] = __ldg(rs + k);
      if (tid == 0) {
        int x, y, z;
        mega_vblock(v, gx, gy, &x, &y, &z);
        g_mega_vb = make_uint3(x, y, z);
        g_mega_vg = make_uint3(gx, gy, __ldg(row + MF_GZ));
        g_mega_vd = make_uint3(nth, 1, 1);
      }
      mega_tsync();
      const MegaRec& r = *reinterpret_cast<const MegaRec*>(g_mega_rec);
      if (tid == 0) mega_trace(P.trace, i, MP_RUN, kind);
      const long long tb = mega_clk(P);
      if (tid < nth) {
        switch (kind) {
          case MK_QPOST: qkvg_post_kernel(r.q); break;
          case MK_ATTN_RING: mega_ring_body(P.attn[__ldg(row + MF_PSLOT)]); break;
          case MK_ATTN_C3: attn_coop3_kernel<false, false, false>(P.attn[__ldg(row + MF_PSLOT)]); break;
          case MK_COMB: attn_combine_kernel<128>(r.at.a, r.at.row_cta); break;
          case MK_POST:
            if (r.next == 2) mega_post<26, 2>(r.po, g_mega_vb.x, gsm, gsm + 264, gsm + 264 + 64);
            else mega_post<26, 1>(r.po, g_mega_vb.x, gsm, gsm + 264, gsm + 264 + 64);
            break;
          case MK_DAQ: down_act_quant_kernel(r.dq.m, r.dq.amax, r.dq.F, r.dq.codes, r.dq.scales, r.dq.gs, 0); break;
          case MK_TAP: head_norm_rope_kernel(r.hd); break;
          default: break;
        }
      }
      fence_proxy_async();  // (an attention body's generic writes before the next bulk copies into that memory)
      mega_tsync();         // the task's writes are done (CTA scope); its shared memory is free
      if (tid == 0) {
        mega_pacc(P, kind == MK_ATTN_RING || kind == MK_ATTN_C3 || kind == MK_COMB ? MPF_ATTN : MPF_GLUE, tb);
        mega_release(P, i);
        mega_trace(P.trace, i, MP_DONE, kind);
        if (s.blocked == i) iss_pass(s, P, c);  // the exclusive instruction is done: the cursor moves on, refills
      }
    }
  }
  if (tid == 0 && P.prof != nullptr) {
    mega_pacc(P, MPF_TOTAL, k0);
    g_mega_prof[MPF_NS] = (long long)(mega_gtime() - g0);
    for (int k = 0; k < MEGA_NPROF; ++k) P.prof[c * MEGA_NPROF + k] = g_mega_prof[k];
  }
}

}  // namespace mg
