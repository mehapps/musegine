// scale4 (ARCHITECTURE §7 "scale4"): the compact-scale registry, its load-time check and the decode launchers that
// gemm_w4a4 / gemm_w4a16 hand their decode / skinny launches to when MG_SCALE4=1 (read at every launch like the other
// switches; a graph keeps what it captured) and the weight is linked. Same grid, block and arguments as the kernel
// it replaces; only the scale loads differ (csrc/scale4.cuh), so the outputs are bit-identical. Included by
// ops_gemm.cu only (gemm.cuh defines a non-template kernel, so it lives in one translation unit).
#pragma once
#include "scale4.cuh"
#include "ops.h"

#include <unordered_map>

namespace mg {

namespace {

struct S4Link {
  const uint8_t* rec = nullptr;
  const uint8_t* base = nullptr;
  int a4 = 0;
};
std::unordered_map<const void*, S4Link> g_s4;  // repacked codes pointer -> its compact scales

inline int nt_of4(int T) { return T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 8; }  // (ops_gemm.cu nt_of)

// the S4Args of a launch: the weight's records, and the next GEMM's when an xpf link prefetches a compact matrix
inline bool s4_args(const GemmArgs& p, int a4, S4Args* s) {
  if (!env_int("MG_SCALE4", 0)) return false;
  auto it = g_s4.find(p.w);
  if (it == g_s4.end() || it->second.a4 != a4) return false;
  s->rec = it->second.rec;
  s->base = it->second.base;
  s->xrec = nullptr;
  if (p.xn > 0 && p.xw)
    if (auto nx = g_s4.find(p.xw); nx != g_s4.end()) s->xrec = nx->second.rec;
  return true;
}

// ---- W4A4
template <int NT, int W, int EPI, int PF>
void d4_run(const GemmArgs& p, const S4Args& s) {
  launch(w4a4_decode_s4<NT, W, EPI, PF>, dim3(unsigned(p.N / (16 * W))), dim3(W * 32), 0, p, s);
}
template <int W, int EPI, int PF>
void d4_nt(const GemmArgs& p, const S4Args& s, int nt) {
  if constexpr (EPI == EPI_SWIGLU) {  // (gate|up: n-tiles <= 4, as w4a4_dec_nt4)
    // (4 n-tiles: an 8-deep ring spills at 128 registers; the prefetch depth changes no bit)
    if (nt == 1) d4_run<1, W, EPI, PF>(p, s);
    else if (nt == 2) d4_run<2, W, EPI, PF>(p, s);
    else d4_run<4, W, EPI, 4>(p, s);
  } else {
    if (nt == 1) d4_run<1, W, EPI, PF>(p, s);
    else if (nt == 2) d4_run<2, W, EPI, PF>(p, s);
    else if (nt == 4) d4_run<4, W, EPI, PF>(p, s);
    else d4_run<8, W, EPI, PF>(p, s);
  }
}
template <int NT, int W, int EPI, int PF>
void k4_run(const GemmArgs& p, const S4Args& s) {
  constexpr int SM = w4a4_skinny_smem(NT);
  static_assert(SM <= 48 * 1024, "skinny smem (no opt-in)");
  MG_PREFER_SMEM((w4a4_skinny_s4<NT, W, EPI, PF>));
  launch(w4a4_skinny_s4<NT, W, EPI, PF>, dim3(unsigned(p.N / (16 * W))), dim3(W * 32), SM, p, s);
}

// ---- W4A16 (decode = G 1)
template <int NT, int W, int EPI, int PF>
void a16_run(const GemmArgs& p, const S4Args& s, int G) {
  launch(w4a16_s4<NT, W, EPI, PF>, dim3(unsigned(p.N / (16 * W) * G)), dim3(W * 32), 0, p, s, G);
}
template <int W, int EPI, int PF>
void a16_nt(const GemmArgs& p, const S4Args& s, int ng, int G) {
  if (ng == 1) a16_run<1, W, EPI, PF>(p, s, G);
  else if (ng == 2) a16_run<2, W, EPI, PF>(p, s, G);
  else if (ng == 4) a16_run<4, W, EPI, PF>(p, s, G);
  else a16_run<8, W, EPI, PF>(p, s, G);
}
template <int EPI>
void a16_cfg(const GemmArgs& p, const S4Args& s, int warps, int pf, int ng, int G) {
  if (warps == 2 && pf == 8) a16_nt<2, EPI, 8>(p, s, ng, G);
  else if (warps == 2) a16_nt<2, EPI, 4>(p, s, ng, G);
  else if (pf == 8) a16_nt<4, EPI, 8>(p, s, ng, G);
  else a16_nt<4, EPI, 4>(p, s, ng, G);
}

}  // namespace

// ---------------------------------------------------------------------------------- hooks (ops_gemm.cu)
// gemm_w4a4's decode (skinny = false: w4a4_dec_cfg's kernels) or skinny launch, p.pre / xpf already applied: true
// when the scale4 kernel ran instead. warps / pf: the config the old launcher would use.
bool scale4_w4a4(const GemmArgs& p, int epi, int warps, int pf, bool skinny) {
  S4Args s;
  if (!s4_args(p, 1, &s)) return false;
  const int nt = nt_of4(p.T);
  if (skinny) {
    const bool n8 = nt > 4;
    if (epi == EPI_SWIGLU) {
      if (n8) k4_run<8, 16, EPI_SWIGLU, 2>(p, s);  // (a 4-deep ring spills at 128 registers; same bits)
      else if (pf == 8) k4_run<4, 16, EPI_SWIGLU, 8>(p, s);
      else k4_run<4, 16, EPI_SWIGLU, 4>(p, s);
    } else if (warps == 2 && pf == 8) n8 ? k4_run<8, 2, EPI_PLAIN, 8>(p, s) : k4_run<4, 2, EPI_PLAIN, 8>(p, s);
    else if (warps == 2) n8 ? k4_run<8, 2, EPI_PLAIN, 4>(p, s) : k4_run<4, 2, EPI_PLAIN, 4>(p, s);
    else if (pf == 8) n8 ? k4_run<8, 4, EPI_PLAIN, 8>(p, s) : k4_run<4, 4, EPI_PLAIN, 8>(p, s);
    else n8 ? k4_run<8, 4, EPI_PLAIN, 4>(p, s) : k4_run<4, 4, EPI_PLAIN, 4>(p, s);
    return true;
  }
  if (epi == EPI_SWIGLU) {
    if (nt > 4) return false;  // (the old launcher runs the prefill kernel there)
    if (pf == 8) d4_nt<16, EPI_SWIGLU, 8>(p, s, nt);
    else d4_nt<16, EPI_SWIGLU, 4>(p, s, nt);
  } else if (warps == 2 && pf == 8) d4_nt<2, EPI_PLAIN, 8>(p, s, nt);
  else if (warps == 2) d4_nt<2, EPI_PLAIN, 4>(p, s, nt);
  else if (pf == 8) d4_nt<4, EPI_PLAIN, 8>(p, s, nt);
  else d4_nt<4, EPI_PLAIN, 4>(p, s, nt);
  return true;
}

// gemm_w4a16's decode (G = 1, ng = the n-tiles: w4a16_dec_cfg's kernels) or skinny (G token groups of ng n-tiles)
bool scale4_w4a16(const GemmArgs& p, int epi, int warps, int pf, int ng, int G) {
  S4Args s;
  if (!s4_args(p, 0, &s)) return false;
  if (epi == EPI_SOFTCAP) a16_cfg<EPI_SOFTCAP>(p, s, warps, pf, ng, G);
  else if (epi == EPI_PLAIN) a16_cfg<EPI_PLAIN>(p, s, warps, pf, ng, G);
  else return false;
  return true;
}

// ---------------------------------------------------------------------------------------------------- ops
// w: the repacked codes (registry key), ws: its repacked scales (shape check), rec / base: the sidecar's tensors on the
// device (the caller keeps them alive). rec None: unlink.
void scale4_link(const Tensor& w, const Tensor& ws, const OptT& rec, const OptT& base, int64_t a4, int64_t K) {
  MG_CHECK_CUDA(w);
  MG_CHECK_CUDA(ws);
  if (!rec.has_value()) {
    g_s4.erase(w.data_ptr());
    return;
  }
  TORCH_CHECK(base.has_value(), "scale4_link: base");
  MG_CHECK_CUDA(*rec);
  MG_CHECK_CUDA(*base);
  const int64_t N = ws.numel() / (K / 16);
  TORCH_CHECK(K % 256 == 0 && N % 16 == 0 && w.numel() == N * K / 2 && ws.numel() == N * K / 16 &&
                  rec->numel() == N / 16 * (K / 64) * S4_REC && base->numel() == N && rec->element_size() == 1 &&
                  base->element_size() == 1,
              "scale4_link: w [N, K/2], ws [N, K/16], rec [N/16 * K/64 * 36], base [N], K % 256");
  g_s4[w.data_ptr()] = S4Link{ptr<const uint8_t>(*rec), ptr<const uint8_t>(*base), int(a4 != 0)};
}

void scale4_clear() { g_s4.clear(); }

// bad int32 [1] += the lanes whose decoded scale word differs from the full repacked scales (0: exact)
void scale4_check(const Tensor& rec, const Tensor& base, const Tensor& ws, int64_t a4, int64_t K, const Tensor& bad) {
  MG_CHECK_CUDA(rec); MG_CHECK_CUDA(base); MG_CHECK_CUDA(ws); MG_CHECK_CUDA(bad);
  MG_CHECK_DT(bad, at::kInt);
  const int64_t N = ws.numel() / (K / 16);
  TORCH_CHECK(K % 256 == 0 && N % 16 == 0 && ws.numel() == N * K / 16 && rec.numel() == N / 16 * (K / 64) * S4_REC &&
                  base.numel() == N && bad.numel() >= 1,
              "scale4_check: ws [N, K/16], rec [N/16 * K/64 * 36], base [N], bad [1]");
  const c10::cuda::CUDAGuard guard(ws.device());
  const int64_t tiles = N / 16 * (K / 64);
  const dim3 grid(unsigned(std::min<int64_t>((tiles + 7) / 8, 4096))), block(256);
  auto r = ptr<const uint8_t>(rec);
  auto b = ptr<const uint8_t>(base);
  auto s = ptr<const uint8_t>(ws);
  if (a4) launch(scale4_check_kernel<true>, grid, block, 0, r, b, s, N / 16, int(K / 64), ptr<int>(bad));
  else launch(scale4_check_kernel<false>, grid, block, 0, r, b, s, N / 16, int(K / 64), ptr<int>(bad));
}

}  // namespace mg
