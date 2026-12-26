// Launchers for #1 / #2 / #6 / #7 and the weight repack. Variant selection depends only on the weight shape and
// the epilogue (never on T beyond the n-tile count), so every row's arithmetic is the same at any batch size; the
// one T-dependent pick (w4a4_pre: v1 vs the v2 forms) is between kernels with equal bits.
#include "gemm.cuh"
#include "skinny.cuh"
#include "scale4_ops.cuh"  // scale4 (MG_SCALE4): compact-scale decode kernels, same bits
#include "qkvg.cuh"
#include "ops.h"
#include "smem.h"

#include <unordered_map>

namespace mg {

QkvgArgs qkvg_args(const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv,
                   const Tensor& pos, const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate,
                   const OptT& ring, int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs,
                   const OptT& tbl, int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr,
                   const OptT& v_scr, const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs);  // ops_glue.cu

// ------------------------------------------------------------------- decode r5: q|k|v|gate GEMM + qkvg_post fused
// w4a16_decode's loop and epilogue (acc fp32 as before), then the qkvg_post work in the same kernel: gate CTAs cast
// their own columns to bf16 from the values they just stored; each head (128 rows = CPH CTAs) is finished by the
// last of its CTAs to arrive (threadfence + per-head counter, reset by that CTA, so the counters are zero between
// launches), which runs qkvg_post_kernel's per-head code (glue.cuh qkvg_head) on the head's accumulators read back
// through L2, for every row. Same operations on the same fp32 values: q / gate / ring / pages / dense outputs equal
// the two-kernel path bit for bit (matrix: MG_QKVG_FUSE=0 vs 1). Saves the qkvg_post launch and its PDL gap (~4-5 us
// a layer at B = 1) for a ~1-2 us tail on the last CTA of each head; only for decode-sized T (the tail runs a
// head's rows on WARPS warps).
constexpr int QKVG_MAXH = 128;
__device__ int g_qkvg_cnt[QKVG_MAXH];

template <int NT, int WARPS, int PF>
__global__ void __launch_bounds__(WARPS * 32, 1) w4a16_qkvg(GemmArgs p, QkvgArgs q) {
  constexpr int HD = 128, R = 16 * WARPS, CPH = HD / R;
  static_assert(HD % R == 0 && CPH > 1, "a head spans whole CTAs");
  __shared__ int last;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int64_t rt0 = int64_t(blockIdx.x) * WARPS + warp;
  float acc[1][NT][4];
  w4a16_decode_main<1, NT, PF>(p, rt0, acc);
  pdl_launch();
  epilogue<EPI_PLAIN, false, 1, NT>(p, acc, rt0, 0, nullptr, warp, WARPS, blockIdx.x);
  const int nqkv = q.nh + 2 * q.nkv;
  const int64_t row0 = int64_t(blockIdx.x) * R, gate0 = int64_t(nqkv) * HD;
  if (row0 >= gate0) {  // gate: bf16 of the epilogue's v = acc * ws2 (what qkvg_post reads back and casts)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int64_t row = rt0 * 16 + g + 8 * h;
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 8 * j + 2 * t + e;
          if (tok < p.T)
            q.gate[int64_t(tok) * q.nh * HD + (row - gate0)] = __float2bfloat16_rn(__fmul_rn(acc[0][j][2 * h + e], p.ws2));
        }
    }
    return;
  }
  const int hh = int(row0 / HD);
  __threadfence();  // this CTA's accumulators are visible device-wide before it counts itself
  __syncthreads();
  if (threadIdx.x == 0) {
    const int prev = atomicAdd(&g_qkvg_cnt[hh], 1);
    last = prev == CPH - 1;
    if (last) g_qkvg_cnt[hh] = 0;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int64_t W = gate0 + int64_t(q.nh) * HD;
  for (int64_t row = warp; row < q.T; row += WARPS) {
    const int32_t pos = q.pos[row];
    float cs[2], sn[2];
    qkvg_rope(q, pos, lane, cs, sn);
    qkvg_head<true>(q, row, hh, lane, q.acc + row * W, qkvg_wpos(q, row, pos), cs, sn);
  }
}

// Load time only: the decode GEMMs read weights before their PDL wait, so a GEMM must never directly follow the
// repack of its own weights on a stream without a synchronization (or any non-kernel op) in between.
void repack(const Tensor& src, const Tensor& dst, int64_t kind, int64_t K, int64_t map, int64_t half) {
  MG_CHECK_CUDA(src);
  MG_CHECK_CUDA(dst);
  TORCH_CHECK(src.numel() == dst.numel() && src.element_size() == 1 && dst.element_size() == 1, "repack: u8 / e4m3");
  TORCH_CHECK(src.dim() == 2, "repack: src [N, bytes]");
  const int64_t n = dst.numel(), N = src.size(0), rb = src.size(1);
  TORCH_CHECK(N % 16 == 0 && K % (kind >= 2 ? 256 : 64) == 0, "repack: N % 16, K % 64 (W4A4) / 256 (W4A16)");
  const dim3 grid(unsigned(std::min<int64_t>((n + 255) / 256, 65535))), block(256);
  auto s = ptr<const uint8_t>(src);
  auto d = ptr<uint8_t>(dst);
  int mp = int(map);
  switch (kind) {
    case 0: launch(repack_kernel<0>, grid, block, 0, s, d, n, K, rb, mp, half); break;
    case 1: launch(repack_kernel<1>, grid, block, 0, s, d, n, K, rb, mp, half); break;
    case 2: launch(repack_kernel<2>, grid, block, 0, s, d, n, K, rb, mp, half); break;
    case 3: launch(repack_kernel<3>, grid, block, 0, s, d, n, K, rb, mp, half); break;
    default: TORCH_CHECK(false, "repack: kind 0..3");
  }
}

namespace {

int nt_of(int T) { return T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 8; }

template <int NT, int WARPS, int EPI, int PF>
void w4a4_dec(const GemmArgs& p) {
  constexpr int ROWS = 16 * WARPS;
  launch(w4a4_decode<1, NT, WARPS, EPI, PF>, dim3(p.N / ROWS), dim3(WARPS * 32), 0, p);
}

template <int WARPS, int EPI, int PF>
void w4a4_dec_nt(const GemmArgs& p) {
  switch (nt_of(p.T)) {
    case 1: w4a4_dec<1, WARPS, EPI, PF>(p); break;
    case 2: w4a4_dec<2, WARPS, EPI, PF>(p); break;
    case 4: w4a4_dec<4, WARPS, EPI, PF>(p); break;
    default: w4a4_dec<8, WARPS, EPI, PF>(p); break;
  }
}

template <int EPI>
void w4a4_pre(const GemmArgs& p);

// gate|up (SWIGLU) decode CTAs own 256 rows = 16 warps, so 128 registers per thread: n-tiles <= 4 there; T > 32 runs
// the smem-staged prefill kernel, whose per-element MMA chain is identical (same bits)
template <int WARPS, int EPI, int PF>
void w4a4_dec_nt4(const GemmArgs& p) {
  switch (nt_of(p.T)) {
    case 1: w4a4_dec<1, WARPS, EPI, PF>(p); break;
    case 2: w4a4_dec<2, WARPS, EPI, PF>(p); break;
    case 4: w4a4_dec<4, WARPS, EPI, PF>(p); break;
    default: w4a4_pre<EPI>(p); break;
  }
}

template <int EPI>
void w4a4_dec_cfg(const GemmArgs& p, int warps, int pf) {
  if constexpr (EPI == EPI_SWIGLU) {
    (void)warps;
    if (pf == 8) w4a4_dec_nt4<16, EPI, 8>(p);
    else w4a4_dec_nt4<16, EPI, 4>(p);
  } else {
    if (warps == 2 && pf == 8) w4a4_dec_nt<2, EPI, 8>(p);
    else if (warps == 2) w4a4_dec_nt<2, EPI, 4>(p);
    else if (pf == 8) w4a4_dec_nt<4, EPI, 8>(p);
    else w4a4_dec_nt<4, EPI, 4>(p);
  }
}

// prefill perf: MG_GEMM_RASTER (default 1) token tiles on grid.x, 0 = the old row-major grid; read at every launch
// like the other switches (graphs freeze it at capture). Same bits either way (gemm.cuh w4a4_prefill).
GemmArgs raster(GemmArgs p) {
  p.tmaj = env_int("MG_GEMM_RASTER", 1) != 0;
  return p;
}
dim3 pre_grid(const GemmArgs& p, int rows, int toks = 64) {
  const unsigned rb = unsigned(p.N / rows), tb = unsigned((p.T + toks - 1) / toks);
  return p.tmaj ? dim3(tb, rb) : dim3(rb, tb);
}

template <int EPI, int ST, int MINB>
void w4a4_pre_run(const GemmArgs& q) {
  constexpr int RT = 2, WARPS = 8, SM = w4a4_prefill_smem(RT, WARPS, ST);
  static_assert(SM <= SMEM_LIMIT && (MINB == 1 || MINB * (SM + 1024) <= 102400), "smem");
  const GemmArgs p = raster(q);
  MG_ALLOW_SMEM((w4a4_prefill<RT, WARPS, EPI, ST, MINB>), SM);
  if constexpr (MINB > 1) MG_PREFER_SMEM((w4a4_prefill<RT, WARPS, EPI, ST, MINB>));
  launch(w4a4_prefill<RT, WARPS, EPI, ST, MINB>, pre_grid(p, 16 * RT * WARPS), dim3(WARPS * 32), SM, p);
}

// prefill perf: MG_GEMM_OCC2 (bit 1: gate|up / SWIGLU, bit 2: PLAIN, i.e. down) runs two CTAs per SM (3 stages,
// <= 128 regs) so one CTA's barrier / epilogue / pipeline fill overlaps the other's MMAs; default 3 (both; window PF: gu 1529 -> 1211 us, down 728 -> 610 us, bit-exact) - 0 = the 4-stage,
// one-CTA kernel) until a window measures it (down: 832 CTAs = 2.45 waves of 340, vs 4.89 of 170).
// prefill perf r2: MG_GEMM_V2 (default 0 = v1 above) 1: w4a4_prefill2 256 rows x 128 tokens, 4 stages; 2: 6 stages.
// Same bits as v1 (gemm.cuh w4a4_prefill2); MG_GEMM_RASTER applies, MG_GEMM_OCC2 is v1 only.
template <int EPI, int ST, int KSUB = 1>
void w4a4_pre2_run(const GemmArgs& q) {
  constexpr int WM = 4, WN = 2, RT = 4, SM = w4a4_prefill2_smem(WM, WN, RT, ST * KSUB);
  static_assert(SM <= SMEM_LIMIT, "smem");
  const GemmArgs p = raster(q);
  MG_ALLOW_SMEM((w4a4_prefill2<WM, WN, RT, EPI, ST, KSUB>), SM);
  launch(w4a4_prefill2<WM, WN, RT, EPI, ST, KSUB>, pre_grid(p, 16 * RT * WM, 64 * WN), dim3(WM * WN * 32), SM, p);
}

// prefill perf r3: v2 with per-stage full / empty mbarriers instead of the CTA barrier (gemm.cuh w4a4_prefill2mb)
template <int EPI, int ST, bool HOIST = false>
void w4a4_pre2mb_run(const GemmArgs& q) {
  constexpr int WM = 4, WN = 2, RT = 4, SM = w4a4_prefill2mb_smem(WM, WN, RT, ST);
  static_assert(SM <= SMEM_LIMIT, "smem");
  const GemmArgs p = raster(q);
  MG_ALLOW_SMEM((w4a4_prefill2mb<WM, WN, RT, EPI, ST, HOIST>), SM);
  launch(w4a4_prefill2mb<WM, WN, RT, EPI, ST, HOIST>, pre_grid(p, 16 * RT * WM, 64 * WN), dim3(WM * WN * 32), SM, p);
}

// prefill perf r4: v2mb as a persistent kernel (gemm.cuh w4a4_prefill2p): min(tiles, SMs) CTAs, each walks tiles
// blockIdx.x, + gridDim.x, ... in v2mb's grid order with one copy stream across its tiles (same smem as v2mb)
int sk_sms();
template <int EPI, int ST>
void w4a4_pre2p_run(const GemmArgs& q) {
  constexpr int WM = 4, WN = 2, RT = 4, SM = w4a4_prefill2mb_smem(WM, WN, RT, ST);
  static_assert(SM <= SMEM_LIMIT, "smem");
  const GemmArgs p = raster(q);
  const int tiles = (p.N / (16 * RT * WM)) * ((p.T + 64 * WN - 1) / (64 * WN));
  MG_ALLOW_SMEM((w4a4_prefill2p<WM, WN, RT, EPI, ST>), SM);
  launch(w4a4_prefill2p<WM, WN, RT, EPI, ST>, dim3(std::min(tiles, sk_sms())), dim3(WM * WN * 32), SM, p);
}

// MG_GEMM_V2: 1 = v2 (4 stages, default), 2 = v2 6 stages, 0 = v1 (OCC2 applies); prefill perf r3 (all == v2 bit for
// bit): 3 = two k-steps per stage x 2 stages (half the barriers), 4 / 5 = mbarrier pipeline, 4 / 5 stages
// prefill perf r3: the v2 forms (256 x 128 tiles) only from T rows on; below, v1 + OCC2 (more CTAs: down at T = 128
// is 26 v2 CTAs on 170 SMs; batched verify at T = 64 / 128 lost ~15% with v2). Same bits either way (the matrix
// checks every form == v1), so dispatching on T keeps batched == alone. Defaults from CTA counts until --bench-gemm's
// T sweep measures the crossover (MG_GEMM_V2_FROM_GU / _DOWN; gu 512 keeps every decode bucket, <= 256 rows, on v1).
template <int EPI>
void w4a4_pre(const GemmArgs& p) {
  const int from = EPI == EPI_SWIGLU ? env_int("MG_GEMM_V2_FROM_GU", 128) : env_int("MG_GEMM_V2_FROM_DOWN", 128);  // window g5b: mbarrier v2 from 128 rows, spec B=8 539 -> 590
  const int v2 = p.T >= from ? env_int("MG_GEMM_V2", 6) : 0;  // window gemm5: mbarrier 5-stage gu+down 1348 us (v2 1524, occ2 1820), bit-exact; window prefill4: 6 (hoisted alphas) gu 876->837, down 469->449 us
  if (v2 == 1) return w4a4_pre2_run<EPI, 4>(p);
  if (v2 == 2) return w4a4_pre2_run<EPI, 6>(p);
  if (v2 == 3) return (p.K / 64) % 2 ? w4a4_pre2_run<EPI, 4>(p) : w4a4_pre2_run<EPI, 2, 2>(p);
  if (v2 == 4) return w4a4_pre2mb_run<EPI, 4>(p);
  if (v2 == 5) return w4a4_pre2mb_run<EPI, 5>(p);
  // prefill perf r4 (all == v2mb bit for bit): 6 = v2mb 5 stages + the hoisted-alpha epilogue; 7 / 8 = persistent
  // v2p (one copy stream across a CTA's tiles + that epilogue), 5 / 6 stages
  if (v2 == 6) return w4a4_pre2mb_run<EPI, 5, true>(p);
  if (v2 == 7) return w4a4_pre2p_run<EPI, 5>(p);
  if (v2 == 8) return w4a4_pre2p_run<EPI, 6>(p);
  if (env_int("MG_GEMM_OCC2", 3) & (EPI == EPI_SWIGLU ? 1 : 2)) w4a4_pre_run<EPI, 3, 2>(p);
  else w4a4_pre_run<EPI, 4, 1>(p);
}

template <int NT, int WARPS, int EPI, int PF>
void w4a16_dec(const GemmArgs& p) {
  launch(w4a16_decode<1, NT, WARPS, EPI, PF>, dim3(p.N / (16 * WARPS)), dim3(WARPS * 32), 0, p);
}

template <int WARPS, int EPI, int PF>
void w4a16_dec_nt(const GemmArgs& p) {
  switch (nt_of(p.T)) {
    case 1: w4a16_dec<1, WARPS, EPI, PF>(p); break;
    case 2: w4a16_dec<2, WARPS, EPI, PF>(p); break;
    case 4: w4a16_dec<4, WARPS, EPI, PF>(p); break;
    default: w4a16_dec<8, WARPS, EPI, PF>(p); break;
  }
}

// decode r4: the warp-specialized decode kernel (gemm.cuh w4a16_decode_ws), one CTA per 16-row tile, n-tiles <= 2
template <int NT, int EPI>
void w4a16_ws_run(const GemmArgs& p) {
  MG_PREFER_SMEM((w4a16_decode_ws<NT, EPI>));  // (four CTAs per SM need the 100 KB carveout)
  launch(w4a16_decode_ws<NT, EPI>, dim3(p.N / 16), dim3((WS_P + 1) * 32), w4a16_ws_smem(NT), p);
}

template <int EPI>
void w4a16_ws(const GemmArgs& p) {
  if (nt_of(p.T) == 1) w4a16_ws_run<1, EPI>(p);
  else w4a16_ws_run<2, EPI>(p);
}

template <int EPI>
void w4a16_dec_cfg(const GemmArgs& p, int warps, int pf) {
  if (warps == 2 && pf == 8) w4a16_dec_nt<2, EPI, 8>(p);
  else if (warps == 2) w4a16_dec_nt<2, EPI, 4>(p);
  else if (pf == 8) w4a16_dec_nt<4, EPI, 8>(p);
  else w4a16_dec_nt<4, EPI, 4>(p);
}

template <int WARPS, int EPI>
void w4a16_pre(const GemmArgs& q) {
  constexpr int RT = 1, ST = 3, SM = w4a16_prefill_smem(RT, WARPS, ST);
  static_assert(SM <= SMEM_LIMIT, "smem");
  const GemmArgs p = raster(q);
  MG_ALLOW_SMEM((w4a16_prefill<RT, WARPS, EPI, ST>), SM);
  launch(w4a16_prefill<RT, WARPS, EPI, ST>, pre_grid(p, 16 * RT * WARPS), dim3(WARPS * 32), SM, p);
}

// decode config by shape: CTA rows 16 x warps (32 or 64), the deepest prefetch dividing the k-steps
void pick_decode(int N, int KS, int* warps, int* pf) {
  *warps = (N % 64 == 0 && N / 64 >= 128) ? 4 : 2;
  *pf = KS % 8 == 0 ? 8 : 4;
}

// perf round 1: L2 prefetch depth (k-steps per row tile, after the register prefetch) for MG_L2_PF_MB (default 8,
// 0 off) of this matrix's weights: ~what DRAM moves during the 3-6 us latency-bound kernel before each GEMM.
// perf round 2: variant bit GEMM_PF_DEEP (128) budgets MG_L2_PF_DEEP_MB (round 3: default 0 = off, 8-32 measured
// no gain; was 16) instead, for the GEMMs behind
// a longer latency-bound stretch (o_proj after attention ~13-17 us = ~25 MB of DRAM time: all of its 15.3 MB;
// gate|up after the post-attention glue). MG_L2_PF_MB=0 still turns every prefetch off.
int l2_pre(int N, int KS, int pf, bool deep) {
  int64_t mb = env_int("MG_L2_PF_MB", 8);
  if (mb <= 0) return 0;
  if (deep && env_int("MG_L2_PF_DEEP_MB", 0) > 0) mb = env_int("MG_L2_PF_DEEP_MB", 0);
  const int64_t per_step = int64_t(N / 16) * 576;  // codes 512 B + scales 64 B per row tile
  return int(std::min<int64_t>(KS - pf, (mb << 20) / per_step));
}

// decode r6 (MG_XPF): cross-kernel L2 prefetch links, set at load by model.Cuda (xpf_link) and applied at every
// decode launch (a graph keeps what it captured). A link on weight w makes w's decode GEMM prefetch the first steps
// of the next GEMM's weights (before its PDL wait, or after its mainloop for tail links: MG_XPF >= 2), and extends
// the next GEMM's own L2 prefetch past them; own_mb overrides w's own budget (MG_L2_PF_MB). Hints only: same bits.
struct XpfLink {
  const uint8_t* w = nullptr;
  const uint8_t* ws = nullptr;
  int tiles = 0, ks = 0, a4 = 0, n = 0, tail = 0, own_mb = 0;
};
std::unordered_map<const void*, XpfLink> g_xpf;   // this GEMM's weight -> what it prefetches
std::unordered_map<const void*, XpfLink> g_xpf_in;  // the next GEMM's weight -> the link that feeds it

// p.pre already set from l2_pre; KS / pf of this GEMM
void xpf_apply(GemmArgs& p, int pf) {
  const int mode = env_int("MG_XPF", 0);  // window decode6: 1 neutral, 2+ws +0.6 ms -> off
  if (mode <= 0) return;
  const int KS = p.K / 64;
  auto it = g_xpf.find(p.w);
  if (it != g_xpf.end()) {
    const XpfLink& L = it->second;
    if (L.own_mb > 0 && env_int("MG_L2_PF_MB", 8) > 0)
      p.pre = int(std::min<int64_t>(KS - pf, (int64_t(L.own_mb) << 20) / (int64_t(p.N / 16) * 576)));
    if (L.n > 0 && (!L.tail || mode >= 2)) {
      p.xw = L.w; p.xws = L.ws; p.xtiles = L.tiles; p.xks = L.ks; p.xn = L.n; p.xa4 = L.a4; p.xtail = L.tail;
      p.xhint = env_int("MG_XPF_HINT", 1);
    }
  }
  auto in = g_xpf_in.find(p.w);
  if (in != g_xpf_in.end() && p.pre > 0 && (!in->second.tail || mode >= 2))
    p.pre = std::min(KS - pf, p.pre + in->second.n);  // (the first steps are L2 hits by then)
}

// ---------------------------------------------------------------- spec r8: skinny-M decode GEMMs (skinny.cuh)
// MG_SKINNY (default 1): decode-kind launches of MG_SKINNY_FROM (17) .. 64 rows run w4a4_skinny / w4a16_skinny, same
// bits as w4a4_decode / w4a16_decode / prefill; variant kind GEMM_SKINNY (4) forces them (benches), MG_SKINNY=0 the
// old kernels. Read at every launch (graphs keep what they captured).
constexpr int GEMM_SKINNY = 4;
bool sk_on(int T, int kind) {
  return T <= 64 && (kind == GEMM_SKINNY || (kind == 1 && env_int("MG_SKINNY", 1) && T >= env_int("MG_SKINNY_FROM", 17)));
}
int sk_sms() {
  static const int n = [] {
    int d = 0, v = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) != cudaSuccess)
      v = 0;
    return v > 0 ? v : 170;
  }();
  return n;
}
// W4A16 token groups G (nt / G n-tiles each) for a weight of `tiles` 16-row tiles: the fewest k-step cycles on the
// busiest sub-partition: u = its warps; u >= 2 overlap one warp's dequant (~200 issue slots) with the others' bf16 HMMAs
// (~26 cycles each, 4 per n-tile); a lone warp runs both in series (~344 + 104 per n-tile). MG_SKINNY_G overrides.
int sk_groups(int tiles, int nt) {
  if (const int e = env_int("MG_SKINNY_G", 0); e > 0) {
    int G = 1;
    while (G * 2 <= std::min(e, nt)) G *= 2;
    return G;
  }
  const double sp = 4.0 * sk_sms();
  int best = 1;
  double bc = 1e30;
  for (int G = 1; G <= nt; G *= 2) {
    const int ng = nt / G, u = int(std::ceil(double(tiles) * G / sp));
    const double c = u >= 2 ? u * std::max(104.0 * ng, 200.0 + 6.0 * ng) : 344.0 + 104.0 * ng;
    if (c < bc - 1e-9) bc = c, best = G;
  }
  return best;
}
template <int NT, int W, int EPI, int PF>
void sk16_run(const GemmArgs& p, int G) {
  launch(w4a16_skinny<NT, W, EPI, PF>, dim3(unsigned(p.N / (16 * W) * G)), dim3(W * 32), 0, p, G);
}
template <int W, int EPI, int PF>
void sk16_nt(const GemmArgs& p, int ng, int G) {
  switch (ng) {
    case 1: sk16_run<1, W, EPI, PF>(p, G); break;
    case 2: sk16_run<2, W, EPI, PF>(p, G); break;
    case 4: sk16_run<4, W, EPI, PF>(p, G); break;
    default: sk16_run<8, W, EPI, PF>(p, G); break;
  }
}
template <int EPI>
void w4a16_skinny_run(const GemmArgs& p, int warps, int pf) {
  const int nt = nt_of(p.T), ng = nt / sk_groups(p.N / 16, nt), G = (p.T + 8 * ng - 1) / (8 * ng);  // (no empty group)
  if (warps == 2 && pf == 8) sk16_nt<2, EPI, 8>(p, ng, G);
  else if (warps == 2) sk16_nt<2, EPI, 4>(p, ng, G);
  else if (pf == 8) sk16_nt<4, EPI, 8>(p, ng, G);
  else sk16_nt<4, EPI, 4>(p, ng, G);
}
template <int NT, int W, int EPI, int PF>
void sk4_run(const GemmArgs& p) {
  constexpr int SM = w4a4_skinny_smem(NT);
  static_assert(SM <= SMEM_LIMIT && SM <= 48 * 1024, "skinny smem (no opt-in)");
  MG_PREFER_SMEM((w4a4_skinny<1, NT, W, EPI, PF>));  // (several CTAs per SM for the 2 / 4-warp configs)
  launch(w4a4_skinny<1, NT, W, EPI, PF>, dim3(unsigned(p.N / (16 * W))), dim3(W * 32), SM, p);
}
// gate|up (SWIGLU): 16 warps = 256 rows a CTA (one amax partial); down (PLAIN): the decode config's 2 / 4 warps
template <int EPI>
void w4a4_skinny_run(const GemmArgs& p, int warps, int pf) {
  const bool n8 = nt_of(p.T) > 4;  // (T <= 32: 4 n-tiles)
  if constexpr (EPI == EPI_SWIGLU) {
    (void)warps;
    if (n8) sk4_run<8, 16, EPI, 4>(p);  // (the launcher passes pf 4 here)
    else if (pf == 8) sk4_run<4, 16, EPI, 8>(p);
    else sk4_run<4, 16, EPI, 4>(p);
  } else {
    if (warps == 2 && pf == 8) n8 ? sk4_run<8, 2, EPI, 8>(p) : sk4_run<4, 2, EPI, 8>(p);
    else if (warps == 2) n8 ? sk4_run<8, 2, EPI, 4>(p) : sk4_run<4, 2, EPI, 4>(p);
    else if (pf == 8) n8 ? sk4_run<8, 4, EPI, 8>(p) : sk4_run<4, 4, EPI, 8>(p);
    else n8 ? sk4_run<8, 4, EPI, 4>(p) : sk4_run<4, 4, EPI, 4>(p);
  }
}
bool sk4_ok(const GemmArgs& p, int warps, int pf) {
  return p.K % 256 == 0 && (p.K / 64) % SK_KC == 0 && SK_KC % pf == 0 && p.N % (16 * warps) == 0;
}

}  // namespace

// decode r6: w's decode GEMM prefetches k-steps [0, n) of every row tile of nw / nws (K = the next GEMM's K, a4 its
// scale layout), n from mb MB of codes + scales; tail 1 = after its mainloop (MG_XPF >= 2 only). nw None: own_mb
// only (0 and no next: the link is removed). Host-side registry, read at launch.
void xpf_link(const Tensor& w, const OptT& nw, const OptT& nws, int64_t K, int64_t a4, int64_t mb, int64_t tail,
              int64_t own_mb) {
  MG_CHECK_CUDA(w);
  XpfLink L;
  L.own_mb = int(own_mb);
  if (nw.has_value()) {
    TORCH_CHECK(nws.has_value() && K % 256 == 0 && nw->numel() % (K / 2) == 0 && nws->numel() * 8 == nw->numel(),
                "xpf_link: nw codes [N, K/2], nws scales [N, K/16], K % 256");
    const int64_t N = nw->numel() / (K / 2);
    TORCH_CHECK(N % 16 == 0, "xpf_link: N % 16");
    L.w = ptr<const uint8_t>(*nw); L.ws = ptr<const uint8_t>(*nws);
    L.tiles = int(N / 16); L.ks = int(K / 64); L.a4 = int(a4 != 0); L.tail = int(tail != 0);
    L.n = int(std::min<int64_t>(L.ks, (std::max<int64_t>(mb, 0) << 20) / ((N / 16) * 576)));
  }
  const void* key = w.data_ptr();
  auto old = g_xpf.find(key);
  if (old != g_xpf.end() && old->second.w != nullptr) g_xpf_in.erase(old->second.w);
  if (!nw.has_value() && own_mb <= 0) { g_xpf.erase(key); return; }
  g_xpf[key] = L;
  if (L.w != nullptr && L.n > 0) g_xpf_in[L.w] = L;
}

void xpf_clear() { g_xpf.clear(); g_xpf_in.clear(); }

// prefill perf r3 (MG_PROJ_FP8): e4m3 activations for the W4A16 prefill GEMMs (gemm.cuh act_quant8_kernel)
void act_quant8(const Tensor& x, const Tensor& x8, const Tensor& gs) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(x8); MG_CHECK_CUDA(gs);
  MG_CHECK_DT(x, at::kBFloat16);
  MG_CHECK_DT(gs, at::kFloat);
  const int T = int(x.size(0)), K = int(x.size(1));
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x8.is_contiguous() && K % 8 == 0 && x8.element_size() == 1 &&
                  x8.numel() == int64_t(T) * K && gs.numel() == T, "act_quant8: x bf16 [T, K % 8], x8 [T, K], gs [T]");
  if (T == 0) return;
  const c10::cuda::CUDAGuard guard(x.device());
  launch(act_quant8_kernel, dim3(T), dim3(256), 0, ptr<const __nv_bfloat16>(x), ptr<uint8_t>(x8), ptr<float>(gs), K);
}

// out fp32 [T, N] = (x8 . e4m3(W 2^-wsh)) * (ws2 2^wsh) / gs[t]; w / ws: the W4A16-repacked weight (kref.gemm_w4a16_x8)
void gemm_w4a16_x8(const Tensor& w, const Tensor& ws, const Tensor& x8, const Tensor& gs, double ws2, int64_t wsh,
                   const Tensor& out) {
  MG_CHECK_CUDA(w); MG_CHECK_CUDA(ws); MG_CHECK_CUDA(x8); MG_CHECK_CUDA(gs); MG_CHECK_CUDA(out);
  MG_CHECK_DT(gs, at::kFloat);
  MG_CHECK_DT(out, at::kFloat);
  const int T = int(x8.size(0)), K = int(x8.size(1)), N = int(w.numel() / (K / 2));
  TORCH_CHECK(x8.dim() == 2 && x8.element_size() == 1 && T >= 1 && K % 256 == 0 && N % 128 == 0 && wsh >= 0 &&
                  wsh <= 3, "gemm_w4a16_x8: x8 [T, K % 256], N % 128, wsh 0..3");
  TORCH_CHECK(ws.numel() == int64_t(N) * K / 16 && out.numel() == int64_t(T) * N && gs.numel() == T,
              "gemm_w4a16_x8: shapes");
  GemmArgs q{};
  q.w = ptr<const uint8_t>(w); q.ws = ptr<const uint8_t>(ws); q.a = x8.data_ptr(); q.gs = ptr<const float>(gs);
  q.out = out.data_ptr(); q.T = T; q.N = N; q.K = K;
  q.ws2 = float(ws2 * double(1 << wsh)); q.w8 = 1.0f / float(1 << wsh);  // (exact powers of two)
  const c10::cuda::CUDAGuard guard(w.device());
  constexpr int WARPS = 8, ST = 4, SM = w4a16_prefill8_smem(WARPS, ST);
  static_assert(SM <= SMEM_LIMIT, "smem");
  const GemmArgs p = raster(q);
  MG_ALLOW_SMEM((w4a16_prefill8<WARPS, ST, 1>), SM);
  launch(w4a16_prefill8<WARPS, ST, 1>, pre_grid(p, 16 * WARPS, 128), dim3(WARPS * 32), SM, p);
}

// variant: 0 auto (T <= 64: decode MMA, else prefill), 1 decode MMA, 2 decode CUDA-core (T <= 4), 3 prefill;
// + 16 * cfg (decode warps override: 1 -> 2 warps, 2 -> 4 warps; prefetch: + 64 -> PF 4; + 128 -> deep L2 prefetch)
// decode r4, W4A16 only: + 256 -> the warp-specialized decode kernel at n-tiles <= 2 (T <= 16; above, and with
// MG_GEMM_WS=0, the variant's w4a16_decode config: same bits either way)
void gemm_w4a4(const Tensor& w, const Tensor& ws, const Tensor& a, const Tensor& as, const Tensor& gs, double ws2,
               int64_t epi, const Tensor& out, const OptT& amax, int64_t variant) {
  MG_CHECK_CUDA(w); MG_CHECK_CUDA(ws); MG_CHECK_CUDA(a); MG_CHECK_CUDA(as); MG_CHECK_CUDA(gs); MG_CHECK_CUDA(out);
  MG_CHECK_DT(gs, at::kFloat);
  const int T = int(a.size(0)), K = int(a.size(1)) * 2, N = int(w.numel() / (K / 2));
  TORCH_CHECK(T >= 1 && K % 64 == 0 && N % 256 == 0, "gemm_w4a4: T >= 1, K % 64, N % 256");
  TORCH_CHECK(ws.numel() == int64_t(N) * K / 16 && as.numel() == int64_t(T) * K / 16 && gs.numel() == T, "gemm_w4a4: shapes");
  GemmArgs p{};
  p.w = ptr<const uint8_t>(w); p.ws = ptr<const uint8_t>(ws); p.a = a.data_ptr(); p.as = ptr<const uint8_t>(as);
  p.gs = ptr<const float>(gs); p.out = out.data_ptr(); p.T = T; p.N = N; p.K = K; p.ws2 = float(ws2);
  if (epi == EPI_SWIGLU) {
    TORCH_CHECK(amax.has_value() && amax->numel() == int64_t(T) * (N / 2 / PART), "gemm_w4a4: amax [T, N/256]");
    MG_CHECK_DT(out, at::kBFloat16);
    TORCH_CHECK(out.numel() == int64_t(T) * (N / 2), "gemm_w4a4: m [T, N/2]");
    p.amax = optr<float>(amax);
  } else {
    TORCH_CHECK(epi == EPI_PLAIN, "gemm_w4a4: epi PLAIN | SWIGLU");
    MG_CHECK_DT(out, at::kFloat);
    TORCH_CHECK(out.numel() == int64_t(T) * N, "gemm_w4a4: out [T, N]");
  }
  const c10::cuda::CUDAGuard guard(w.device());
  int kind = int(variant & 15), cfg = int((variant >> 4) & 3);
  if (kind == 0) kind = T <= 64 ? 1 : 3;
  int warps, pf;
  pick_decode(N, K / 64, &warps, &pf);
  if (cfg) warps = cfg == 1 ? 2 : 4;
  if (variant & 64) pf = 4;
  TORCH_CHECK((K / 64) % pf == 0, "gemm_w4a4: prefetch must divide K / 64");
  // (gate|up at 8 n-tiles: 16 warps x 128 registers spill with an 8-deep register prefetch, so 4)
  const int spf = epi == EPI_SWIGLU && nt_of(T) > 4 ? 4 : pf;
  if (sk_on(T, kind) && sk4_ok(p, epi == EPI_SWIGLU ? 16 : warps, spf)) {  // spec r8 (skinny.cuh): decode's bits
    p.pre = l2_pre(N, K / 64, spf, variant & 128);
    xpf_apply(p, spf);
    if (scale4_w4a4(p, int(epi), warps, spf, true)) return;
    if (epi == EPI_SWIGLU) w4a4_skinny_run<EPI_SWIGLU>(p, warps, spf);
    else w4a4_skinny_run<EPI_PLAIN>(p, warps, spf);
    return;
  }
  if (kind == GEMM_SKINNY) kind = T <= 64 ? 1 : 3;
  if (kind == 1 && (epi != EPI_SWIGLU || nt_of(T) <= 4)) p.pre = l2_pre(N, K / 64, pf, variant & 128);
  if (kind == 1 && (epi != EPI_SWIGLU || nt_of(T) <= 4)) xpf_apply(p, pf);
  if (kind == 1) {
    TORCH_CHECK(T <= 64, "gemm_w4a4 decode: T <= 64");
    if (scale4_w4a4(p, int(epi), warps, pf, false)) return;
    if (epi == EPI_SWIGLU) w4a4_dec_cfg<EPI_SWIGLU>(p, 16, pf);
    else w4a4_dec_cfg<EPI_PLAIN>(p, warps, pf);
  } else if (kind == 2) {
    TORCH_CHECK(T <= 4, "gemm_w4a4 CUDA-core: T <= 4");
    if (epi == EPI_SWIGLU) launch(w4a4_decode_cc<16, EPI_SWIGLU>, dim3(N / 256), dim3(512), 0, p);
    else launch(w4a4_decode_cc<4, EPI_PLAIN>, dim3(N / 64), dim3(128), 0, p);
  } else {
    if (epi == EPI_SWIGLU) w4a4_pre<EPI_SWIGLU>(p);
    else w4a4_pre<EPI_PLAIN>(p);
  }
}

// decode r5: the q|k|v|gate GEMM (gemm_w4a16, EPI_PLAIN, into acc) and qkvg_post (same arguments) as one op. Fused
// (w4a16_qkvg) for the decode MMA kernel at T <= MG_QKVG_FUSE_T (default 4) rows; otherwise, and with
// MG_QKVG_FUSE=0, the two kernels. Same bits either way.
void qkvg_gemm(const Tensor& w, const Tensor& ws, const Tensor& x, double ws2, int64_t variant, const Tensor& acc,
               int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv, const Tensor& pos,
               const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate, const OptT& ring,
               int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl,
               int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr, const OptT& v_scr,
               const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs) {
  MG_CHECK_CUDA(w); MG_CHECK_CUDA(ws); MG_CHECK_CUDA(x);
  MG_CHECK_DT(x, at::kBFloat16);
  const int T = int(x.size(0)), K = int(x.size(1)), N = int(w.numel() / (K / 2));
  const QkvgArgs qa = qkvg_args(acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate, ring, layer, pk,
                                pks, pv, pvs, tbl, glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs);
  int kind = int(variant & 15), cfg = int((variant >> 4) & 3);
  if (kind == 0) kind = T <= 64 ? 1 : 3;
  int warps = 0, pf = 0;
  if (K % 256 == 0 && N % 64 == 0) {
    pick_decode(N, K / 64, &warps, &pf);
    if (cfg) warps = cfg == 1 ? 2 : 4;
    if (variant & 64) pf = 4;
  }
  const bool wsk = (variant & 256) && nt_of(T) <= 2 && env_int("MG_GEMM_WS", 0);  // (gemm_w4a16 would take ws)
  const bool fuse = env_int("MG_QKVG_FUSE", 0) && kind == 1 && !wsk && T >= 1 && T <= env_int("MG_QKVG_FUSE_T", 4) &&
                    nt_of(T) <= 2 && warps != 0 && N == acc.size(1) && acc.size(0) == T && pos.numel() >= T &&
                    nh + 2 * nkv <= QKVG_MAXH && ws.numel() == int64_t(N) * K / 16 && acc.numel() == int64_t(T) * N;
  if (!fuse) {
    gemm_w4a16(w, ws, x, ws2, 0.0, EPI_PLAIN, std::nullopt, acc, variant);
    qkvg_post(acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate, ring, layer, pk, pks, pv, pvs, tbl,
              glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs);
    return;
  }
  GemmArgs p{};
  p.w = ptr<const uint8_t>(w); p.ws = ptr<const uint8_t>(ws); p.a = x.data_ptr(); p.out = acc.data_ptr();
  p.T = T; p.N = N; p.K = K; p.ws2 = float(ws2);
  p.pre = l2_pre(N, K / 64, pf, variant & 128);
  xpf_apply(p, pf);  // (pre-wait links only take effect here: w4a16_qkvg has no tail prefetch)
  p.xn = p.xtail ? 0 : p.xn;
  const c10::cuda::CUDAGuard guard(w.device());
  const dim3 grid(unsigned(N / (16 * warps)));
  const int nt = nt_of(T);
#define MG_QKVG(NT_, W_, PF_) launch(w4a16_qkvg<NT_, W_, PF_>, grid, dim3(W_ * 32), 0, p, qa)
  if (warps == 2 && pf == 8) { if (nt == 1) MG_QKVG(1, 2, 8); else MG_QKVG(2, 2, 8); }
  else if (warps == 2) { if (nt == 1) MG_QKVG(1, 2, 4); else MG_QKVG(2, 2, 4); }
  else if (pf == 8) { if (nt == 1) MG_QKVG(1, 4, 8); else MG_QKVG(2, 4, 8); }
  else { if (nt == 1) MG_QKVG(1, 4, 4); else MG_QKVG(2, 4, 4); }
#undef MG_QKVG
}

void gemm_w4a16(const Tensor& w, const Tensor& ws, const Tensor& x, double ws2, double softcap, int64_t epi,
                const OptT& bias, const Tensor& out, int64_t variant) {
  MG_CHECK_CUDA(w); MG_CHECK_CUDA(ws); MG_CHECK_CUDA(x); MG_CHECK_CUDA(out);
  MG_CHECK_DT(x, at::kBFloat16);
  MG_CHECK_DT(out, at::kFloat);
  const int T = int(x.size(0)), K = int(x.size(1)), N = int(w.numel() / (K / 2));
  TORCH_CHECK(T >= 1 && K % 256 == 0 && N % 64 == 0, "gemm_w4a16: T >= 1, K % 256, N % 64");
  TORCH_CHECK(ws.numel() == int64_t(N) * K / 16 && out.numel() == int64_t(T) * N, "gemm_w4a16: shapes");
  TORCH_CHECK(epi == EPI_PLAIN || epi == EPI_SOFTCAP || epi == EPI_BIAS, "gemm_w4a16: epi PLAIN | SOFTCAP | BIAS");
  GemmArgs p{};
  p.w = ptr<const uint8_t>(w); p.ws = ptr<const uint8_t>(ws); p.a = x.data_ptr(); p.out = out.data_ptr();
  p.T = T; p.N = N; p.K = K; p.ws2 = float(ws2); p.softcap = float(softcap);
  if (epi == EPI_BIAS) {
    TORCH_CHECK(bias.has_value() && bias->numel() == N, "gemm_w4a16: bias [N]");
    p.bias = optr<const float>(bias);
  }
  const c10::cuda::CUDAGuard guard(w.device());
  int kind = int(variant & 15), cfg = int((variant >> 4) & 3);
  if (kind == 0) kind = T <= 64 ? 1 : 3;
  int warps, pf;
  pick_decode(N, K / 64, &warps, &pf);
  if (cfg) warps = cfg == 1 ? 2 : 4;
  if (variant & 64) pf = 4;
  // drafter r2: variant bit 512 (with 256) = the ws kernel whatever MG_GEMM_WS (data/drafter_variants.json picks it per
  // drafter matrix by measurement; same bits either way)
  const bool wsk = kind == 1 && (variant & 256) && nt_of(T) <= 2 && (K / 64) % WS_P == 0 &&
                   (env_int("MG_GEMM_WS", 0) || (variant & 512));
  if (!wsk && epi != EPI_BIAS && sk_on(T, kind)) {  // spec r8 (skinny.cuh): decode's bits, tokens split over CTAs
    p.pre = l2_pre(N, K / 64, pf, variant & 128);
    xpf_apply(p, pf);
    if (const int nt = nt_of(T), ng = nt / sk_groups(N / 16, nt);
        scale4_w4a16(p, int(epi), warps, pf, ng, (T + 8 * ng - 1) / (8 * ng)))
      return;
    if (epi == EPI_SOFTCAP) w4a16_skinny_run<EPI_SOFTCAP>(p, warps, pf);
    else w4a16_skinny_run<EPI_PLAIN>(p, warps, pf);
    return;
  }
  if (kind == GEMM_SKINNY) kind = T <= 64 ? 1 : 3;
  if (kind == 1) p.pre = l2_pre(N, K / 64, wsk ? WS_PP * WS_P : pf, variant & 128);
  if (kind == 1) xpf_apply(p, wsk ? WS_PP * WS_P : pf);
  if (kind == 1) {
    TORCH_CHECK(T <= 64, "gemm_w4a16 decode: T <= 64");
    TORCH_CHECK(epi != EPI_BIAS, "gemm_w4a16 decode: no BIAS variant (ViT runs prefill)");
    if (!wsk && scale4_w4a16(p, int(epi), warps, pf, nt_of(T), 1)) return;
    if (wsk && epi == EPI_SOFTCAP) w4a16_ws<EPI_SOFTCAP>(p);
    else if (wsk) w4a16_ws<EPI_PLAIN>(p);
    else if (epi == EPI_SOFTCAP) w4a16_dec_cfg<EPI_SOFTCAP>(p, warps, pf);
    else w4a16_dec_cfg<EPI_PLAIN>(p, warps, pf);
  } else {
    TORCH_CHECK(kind == 3, "gemm_w4a16: variant 0 | 1 | 3");
    const bool w8 = N % 128 == 0;
    if (epi == EPI_SOFTCAP) { if (w8) w4a16_pre<8, EPI_SOFTCAP>(p); else w4a16_pre<4, EPI_SOFTCAP>(p); }
    else if (epi == EPI_BIAS) { if (w8) w4a16_pre<8, EPI_BIAS>(p); else w4a16_pre<4, EPI_BIAS>(p); }
    else { if (w8) w4a16_pre<8, EPI_PLAIN>(p); else w4a16_pre<4, EPI_PLAIN>(p); }
  }
}

}  // namespace mg
