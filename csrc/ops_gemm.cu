// Launchers for #1 / #2 / #6 / #7 and the weight repack. Variant selection depends only on the weight shape and
// the epilogue (never on T beyond the n-tile count), so every row's arithmetic is the same at any batch size.
#include "gemm.cuh"
#include "ops.h"
#include "smem.h"

namespace mg {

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
template <int EPI, int ST>
void w4a4_pre2_run(const GemmArgs& q) {
  constexpr int WM = 4, WN = 2, RT = 4, SM = w4a4_prefill2_smem(WM, WN, RT, ST);
  static_assert(SM <= SMEM_LIMIT, "smem");
  const GemmArgs p = raster(q);
  MG_ALLOW_SMEM((w4a4_prefill2<WM, WN, RT, EPI, ST>), SM);
  launch(w4a4_prefill2<WM, WN, RT, EPI, ST>, pre_grid(p, 16 * RT * WM, 64 * WN), dim3(WM * WN * 32), SM, p);
}

template <int EPI>
void w4a4_pre(const GemmArgs& p) {
  const int v2 = env_int("MG_GEMM_V2", 1);  // window r2: gu+down 1822 -> 1529 us vs occ2, bit-exact
  if (v2 == 1) return w4a4_pre2_run<EPI, 4>(p);
  if (v2 == 2) return w4a4_pre2_run<EPI, 6>(p);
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

}  // namespace

// variant: 0 auto (T <= 64: decode MMA, else prefill), 1 decode MMA, 2 decode CUDA-core (T <= 4), 3 prefill;
// + 16 * cfg (decode warps override: 1 -> 2 warps, 2 -> 4 warps; prefetch: + 64 -> PF 4; + 128 -> deep L2 prefetch)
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
  if (kind == 1 && (epi != EPI_SWIGLU || nt_of(T) <= 4)) p.pre = l2_pre(N, K / 64, pf, variant & 128);
  if (kind == 1) {
    TORCH_CHECK(T <= 64, "gemm_w4a4 decode: T <= 64");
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
  if (kind == 1) p.pre = l2_pre(N, K / 64, pf, variant & 128);
  if (kind == 1) {
    TORCH_CHECK(T <= 64, "gemm_w4a16 decode: T <= 64");
    TORCH_CHECK(epi != EPI_BIAS, "gemm_w4a16 decode: no BIAS variant (ViT runs prefill)");
    if (epi == EPI_SOFTCAP) w4a16_dec_cfg<EPI_SOFTCAP>(p, warps, pf);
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
