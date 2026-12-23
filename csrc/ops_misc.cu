// Launchers for #9 sampler and #10 ViT kernels.
#include "ops.h"
#include "sampler.cuh"
#include "smem.h"
#include "vit.cuh"

namespace mg {

void sample(const Tensor& logits, const Tensor& temp, const Tensor& top_p, const Tensor& top_k, const Tensor& min_p,
            const Tensor& rep, const Tensor& freq, const Tensor& pres, const Tensor& seed, const Tensor& step,
            const OptT& bias, const OptT& counts, const OptT& seen, const OptT& bits, const OptT& ban,
            const OptT& lp_k, const Tensor& token, const OptT& thr, const OptT& lp_tok, const OptT& lp_ids,
            const OptT& lp_val, const OptT& ws, int64_t mode) {
  MG_CHECK_CUDA(logits);
  MG_CHECK_DT(logits, at::kFloat);
  const int rows = int(logits.size(0)), V = int(logits.size(1));
  for (const Tensor* t : {&temp, &top_p, &min_p, &rep, &freq, &pres}) TORCH_CHECK(t->numel() == rows && t->scalar_type() == at::kFloat, "sample: fp32 [rows] params");
  TORCH_CHECK(top_k.numel() == rows && top_k.scalar_type() == at::kInt, "sample: top_k int32 [rows]");
  TORCH_CHECK(seed.scalar_type() == at::kLong && step.scalar_type() == at::kLong, "sample: seed / step int64 [rows]");
  TORCH_CHECK(token.numel() == rows && token.scalar_type() == at::kInt, "sample: token int32 [rows]");
  SampArgs p{};
  p.logits = ptr<float>(logits); p.rows = rows; p.V = V;
  p.temp = ptr<const float>(temp); p.top_p = ptr<const float>(top_p); p.min_p = ptr<const float>(min_p);
  p.rep = ptr<const float>(rep); p.freq = ptr<const float>(freq); p.pres = ptr<const float>(pres);
  p.top_k = ptr<const int32_t>(top_k); p.seed = ptr<const int64_t>(seed); p.step = ptr<const int64_t>(step);
  // pointer arrays: int64 [rows] of device addresses (0 = none)
  p.bias = reinterpret_cast<const float* const*>(optr<int64_t>(bias));
  p.counts = reinterpret_cast<const int32_t* const*>(optr<int64_t>(counts));
  p.seen = reinterpret_cast<const uint8_t* const*>(optr<int64_t>(seen));
  p.bits = reinterpret_cast<const int32_t* const*>(optr<int64_t>(bits));
  if (ban.has_value()) {
    TORCH_CHECK(ban->dim() == 2 && ban->size(0) == rows && ban->scalar_type() == at::kInt, "sample: ban int32 [rows, n]");
    p.ban = optr<const int32_t>(ban);
    p.nban = int(ban->size(1));
  }
  p.lp_k = optr<const int32_t>(lp_k);
  p.token = ptr<int32_t>(token); p.thr = optr<float>(thr); p.lp_tok = optr<float>(lp_tok);
  p.lp_ids = optr<int32_t>(lp_ids); p.lp_val = optr<float>(lp_val);
  if (lp_k.has_value()) TORCH_CHECK(lp_tok.has_value() && lp_ids.has_value() && lp_val.has_value(), "sample: logprob outputs");
  // spec r6: ws (>= rows samp2_row_bytes) -> the multi-CTA passes (same token / thr), logprobs after them on
  // sampler_kernel's 1,024-thread layout (sampler2_lp_kernel); MG_SAMPLE_V2=0 keeps sampler_kernel. mode: 1 some row
  // samples, 2 some row needs the radix threshold, 4 some row has top_p < 1.
  if (ws.has_value() && env_int("MG_SAMPLE_V2", 1)) {
    MG_CHECK_CUDA((*ws));
    TORCH_CHECK(ws->numel() * ws->element_size() >= rows * samp2_row_bytes(), "sample: ws < rows x ",
                samp2_row_bytes(), " B");
    uint8_t* w = reinterpret_cast<uint8_t*>(ws->data_ptr());
    C10_CUDA_CHECK(cudaMemsetAsync(w, 0, size_t(rows) * samp2_row_bytes(), c10::cuda::getCurrentCUDAStream()));
    const int cs = (V + SAMP2_C - 1) / SAMP2_C;
    const dim3 g(unsigned((V + cs - 1) / cs), unsigned(rows)), b(SAMP2_T);
    launch(sampler2_kernel<0>, g, b, 0, p, w, cs);
    if (mode & 2) {
      launch(sampler2_kernel<1>, g, b, 0, p, w, cs);
      launch(sampler2_kernel<2>, g, b, 0, p, w, cs);
      launch(sampler2_kernel<3>, g, b, 0, p, w, cs);
      launch(sampler2_kernel<4>, g, b, 0, p, w, cs);
    }
    if (mode & 4) {
      launch(sampler2_kernel<5>, g, b, 0, p, w, cs);
      launch(sampler2_kernel<6>, g, b, 0, p, w, cs);
      launch(sampler2_kernel<7>, g, b, 0, p, w, cs);
    }
    if (mode & 1) launch(sampler2_kernel<8>, g, b, 0, p, w, cs);
    launch(sampler2_final_kernel, dim3(rows), b, 0, p, static_cast<const uint8_t*>(w), int(g.x));
    if (lp_k.has_value()) launch(sampler2_lp_kernel, dim3(rows), dim3(SMP_THREADS), 0, p, static_cast<const uint8_t*>(w), int(g.x));
    return;
  }
  launch(sampler_kernel, dim3(rows), dim3(SMP_THREADS), 0, p);
}

void dequant_mxfp8(const Tensor& w, const Tensor& e8, const Tensor& out) {
  MG_CHECK_CUDA(w); MG_CHECK_CUDA(e8); MG_CHECK_CUDA(out);
  const int64_t n = w.numel();
  const int K = int(w.size(1));
  TORCH_CHECK(K % 32 == 0 && out.numel() == n && e8.numel() == n / 32, "dequant_mxfp8: shapes");
  launch(mxfp8_dequant_kernel, dim3(unsigned(std::min<int64_t>((n / 8 + 255) / 256, 65535))), dim3(256), 0,
         ptr<const uint8_t>(w), ptr<const uint8_t>(e8), n, K, ptr<__nv_bfloat16>(out));
}

void dequant_nvfp4(const Tensor& c, const Tensor& s, const Tensor& out) {
  MG_CHECK_CUDA(c); MG_CHECK_CUDA(s); MG_CHECK_CUDA(out);
  const int64_t n = out.numel();
  TORCH_CHECK(c.numel() * 2 == n && s.numel() * 16 == n, "dequant_nvfp4: shapes");
  launch(nvfp4_dequant_kernel, dim3(unsigned(std::min<int64_t>((n / 16 + 255) / 256, 65535))), dim3(256), 0,
         ptr<const uint8_t>(c), ptr<const uint8_t>(s), n, ptr<__nv_bfloat16>(out));
}

void vit_gemm(const Tensor& a, const Tensor& b, const OptT& bias, double ws2, int64_t epi, const OptT& out,
              const OptT& out_bf) {
  MG_CHECK_CUDA(a); MG_CHECK_CUDA(b);
  MG_CHECK_DT(a, at::kBFloat16);
  MG_CHECK_DT(b, at::kBFloat16);
  VGemmArgs p{};
  p.a = ptr<const __nv_bfloat16>(a); p.b = ptr<const __nv_bfloat16>(b); p.bias = optr<const float>(bias);
  p.ws2 = float(ws2); p.out = optr<float>(out); p.out_bf = optr<__nv_bfloat16>(out_bf);
  p.M = int(a.size(0)); p.K = int(a.size(1)); p.N = int(b.size(0));
  if (epi == VE_F32_DEC) {
    TORCH_CHECK(b.size(1) == p.K && p.K % 64 == 0 && p.N % 16 == 0 && p.out != nullptr,
                "vit_gemm VE_F32_DEC: K % 64, N % 16, out");
    const int M = p.M;
    for (int m0 = 0; m0 < M; m0 += 64) {  // 64-row chunks: a row's value never depends on the chunk it lands in
      VGemmArgs c = p;
      c.a = p.a + int64_t(m0) * p.K;
      c.out = p.out + int64_t(m0) * p.N;
      c.M = std::min(64, M - m0);
      const dim3 grid(p.N / 16);
      if (c.M <= 16) launch(bf16_skinny_kernel<2, 8>, grid, dim3(256), 0, c);
      else if (c.M <= 32) launch(bf16_skinny_kernel<4, 8>, grid, dim3(256), 0, c);
      else launch(bf16_skinny_kernel<8, 8>, grid, dim3(256), 0, c);
    }
    return;
  }
  TORCH_CHECK(b.size(1) == p.K && p.K % 32 == 0 && p.N % 128 == 0, "vit_gemm: K % 32, N % 128");
  TORCH_CHECK(epi == VE_GELU_BF16 ? p.out_bf != nullptr : p.out != nullptr, "vit_gemm: output");
  constexpr int SM = vit_gemm_smem();
  const dim3 grid(p.N / 128, (p.M + 127) / 128);
  if (epi == VE_F32) { MG_ALLOW_SMEM(vit_gemm_kernel<VE_F32>, SM); launch(vit_gemm_kernel<VE_F32>, grid, dim3(256), SM, p); }
  else if (epi == VE_RESID) { MG_ALLOW_SMEM(vit_gemm_kernel<VE_RESID>, SM); launch(vit_gemm_kernel<VE_RESID>, grid, dim3(256), SM, p); }
  else { MG_ALLOW_SMEM(vit_gemm_kernel<VE_GELU_BF16>, SM); launch(vit_gemm_kernel<VE_GELU_BF16>, grid, dim3(256), SM, p); }
}

void patch_embed(const Tensor& px, const Tensor& w, const Tensor& table, const Tensor& idx, const Tensor& wt,
                 int64_t hw, const Tensor& out) {
  MG_CHECK_CUDA(px); MG_CHECK_CUDA(w); MG_CHECK_CUDA(table); MG_CHECK_CUDA(idx); MG_CHECK_CUDA(wt); MG_CHECK_CUDA(out);
  MG_CHECK_DT(idx, at::kInt);
  const int n = int(px.size(0)), Kp = int(px.size(1)), W = int(w.size(0));
  TORCH_CHECK(w.size(1) == Kp && out.size(0) == n && out.size(1) == W, "patch_embed: shapes");
  launch(patch_embed_kernel, dim3((W + 63) / 64, (n + 63) / 64), dim3(256), 0, ptr<const float>(px),
         ptr<const float>(w), ptr<const float>(table), ptr<const int32_t>(idx), ptr<const float>(wt), n, Kp, W,
         int(hw), ptr<float>(out));
}

void layer_norm(const Tensor& x, const Tensor& w, const Tensor& b, double eps, const OptT& out, const OptT& out_bf) {
  MG_CHECK_CUDA(x);
  const int T = int(x.size(0)), H = int(x.size(1));
  TORCH_CHECK(H == 1536 || H == 256, "layer_norm: width 1536 (or 256 for the tiny test model)");
  auto xs = ptr<const float>(x);
  auto ws = ptr<const float>(w);
  auto bs = ptr<const float>(b);
  if (out_bf.has_value()) {
    if (H == 1536) launch(layer_norm_kernel<6, true>, dim3(T), dim3(256), 0, xs, ws, bs, float(eps), (float*)nullptr, optr<__nv_bfloat16>(out_bf));
    else launch(layer_norm_kernel<1, true>, dim3(T), dim3(256), 0, xs, ws, bs, float(eps), (float*)nullptr, optr<__nv_bfloat16>(out_bf));
  } else {
    TORCH_CHECK(out.has_value(), "layer_norm: out");
    if (H == 1536) launch(layer_norm_kernel<6, false>, dim3(T), dim3(256), 0, xs, ws, bs, float(eps), optr<float>(out), (__nv_bfloat16*)nullptr);
    else launch(layer_norm_kernel<1, false>, dim3(T), dim3(256), 0, xs, ws, bs, float(eps), optr<float>(out), (__nv_bfloat16*)nullptr);
  }
}

void vit_qkv_post(const Tensor& qkv, const Tensor& cos_t, const Tensor& sin_t, int64_t hw, const Tensor& q,
                  const Tensor& k, const Tensor& v) {
  MG_CHECK_CUDA(qkv); MG_CHECK_CUDA(q);
  TORCH_CHECK(q.dim() == 3, "vit_qkv_post: q [n, nh, D]");
  const int n = int(q.size(0)), nh = int(q.size(1)), D = int(q.size(2));
  TORCH_CHECK(qkv.numel() == int64_t(n) * 3 * nh * D, "vit_qkv_post: qkv [n, 3, nh, D]");
  const int64_t total = int64_t(n) * nh * (D / 2);
  launch(vit_qkv_post_kernel, dim3(unsigned(std::min<int64_t>((total + 255) / 256, 65535))), dim3(256), 0,
         ptr<const float>(qkv), ptr<const float>(cos_t), ptr<const float>(sin_t), n, nh, D, int(hw),
         ptr<__nv_bfloat16>(q), ptr<__nv_bfloat16>(k), ptr<__nv_bfloat16>(v));
}

void video_pool(const Tensor& x, int64_t t, int64_t h, int64_t w, const Tensor& out) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(out);
  const int D = int(x.size(1));
  const int64_t total = t * (h / 2) * (w / 2) * D;
  launch(video_pool_kernel, dim3(unsigned(std::min<int64_t>((total + 255) / 256, 65535))), dim3(256), 0,
         ptr<const float>(x), int(t), int(h), int(w), D, ptr<float>(out));
}

void pixel_shuffle(const Tensor& x, int64_t t, int64_t h, int64_t w, const Tensor& out) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(out);
  MG_CHECK_DT(out, at::kBFloat16);
  const int D = int(x.size(1));
  const int64_t total = t * (h / 2) * (w / 2) * 4 * D;
  launch(pixel_shuffle_kernel, dim3(unsigned(std::min<int64_t>((total + 255) / 256, 65535))), dim3(256), 0,
         ptr<const float>(x), int(t), int(h), int(w), D, ptr<__nv_bfloat16>(out));
}

// cold prefill: tensor-pipe peak per MMA kind (the ceilings the floor analysis uses; window_cold.sh measures them).
// Every warp runs CH independent accumulator chains of `iters` MMAs on register operands; out gets one value per
// thread so nothing is dead. kind 0 bf16 m16n8k16, 1 e4m3 m16n8k32, 2 e2m1 mxf4nvf4 m16n8k64 (all fp32 accumulate).
// cold prefill r3: kinds 3-6 = e4m3 with 8 / 4 / 2 / 1 chains on ONE warp per SM sub-partition (128-thread CTAs, one
// per SM: 64 KB of dynamic smem): whether a single warp's MMA stream fills the pipe, and the chain depth it needs
// (the ping-pong kernel issues one warp per sub-partition at a time)
// cold prefill r7: kind 7 = e4m3 with f16 accumulate (8 warps x 8 chains), GeForce's full-rate fp8 path; 8 = s8 x s8 -> s32
template <int KIND, int CH = 8>
__global__ void __launch_bounds__(256) mma_peak_kernel(float* out, int iters) {
  float d[CH][4] = {};
  const uint32_t a = 0x3c003c00u ^ threadIdx.x, b = 0x38003800u ^ (threadIdx.x << 3);
  const uint32_t av[4] = {a, a ^ 1u, a ^ 2u, a ^ 3u};
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      if constexpr (KIND == 0) mma_bf16(d[c], av[0], av[1], av[2], av[3], b, b ^ 1u);
      else if constexpr (KIND == 1) mma_e4m3(d[c], av[0], av[1], av[2], av[3], b, b ^ 1u);
      else if constexpr (KIND == 7) mma_e4m3_f16(reinterpret_cast<uint32_t*>(d[c]), av[0], av[1], av[2], av[3], b,
                                                 b ^ 1u);
      else if constexpr (KIND == 8) mma_s8(reinterpret_cast<int*>(d[c]), av[0], av[1], av[2], av[3], b, b ^ 1u);
      else mma_nvf4(d[c], av, b, b ^ 1u, 0x38383838u, 0x38383838u);
    }
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) s += d[c][0] + d[c][1] + d[c][2] + d[c][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

// out: fp32 [ctas * 256]; FLOP = ctas * 8 warps * 8 chains * iters * (4,096 << kind)
void mma_peak(const Tensor& out, int64_t kind, int64_t iters) {
  MG_CHECK_CUDA(out);
  MG_CHECK_DT(out, at::kFloat);
  TORCH_CHECK(out.numel() % 256 == 0 && kind >= 0 && kind <= 8 && iters > 0, "mma_peak: out [ctas * 256], kind 0-8");
  if (kind == 7 || kind == 8) {  // (FLOP as kind 1)
    if (kind == 7) launch(mma_peak_kernel<7>, dim3(unsigned(out.numel() / 256)), dim3(256), 0, ptr<float>(out), int(iters));
    else launch(mma_peak_kernel<8>, dim3(unsigned(out.numel() / 256)), dim3(256), 0, ptr<float>(out), int(iters));
    return;
  }
  if (kind >= 3) {  // out [ctas * 128], one CTA of 4 warps per SM
    const dim3 g1(unsigned(out.numel() / 128));
    constexpr int SM = 64 << 10;
    MG_ALLOW_SMEM((mma_peak_kernel<1, 8>), SM);
    MG_ALLOW_SMEM((mma_peak_kernel<1, 4>), SM);
    MG_ALLOW_SMEM((mma_peak_kernel<1, 2>), SM);
    MG_ALLOW_SMEM((mma_peak_kernel<1, 1>), SM);
    if (kind == 3) launch(mma_peak_kernel<1, 8>, g1, dim3(128), SM, ptr<float>(out), int(iters));
    else if (kind == 4) launch(mma_peak_kernel<1, 4>, g1, dim3(128), SM, ptr<float>(out), int(iters));
    else if (kind == 5) launch(mma_peak_kernel<1, 2>, g1, dim3(128), SM, ptr<float>(out), int(iters));
    else launch(mma_peak_kernel<1, 1>, g1, dim3(128), SM, ptr<float>(out), int(iters));
    return;
  }
  const dim3 g(unsigned(out.numel() / 256));
  if (kind == 0) launch(mma_peak_kernel<0>, g, dim3(256), 0, ptr<float>(out), int(iters));
  else if (kind == 1) launch(mma_peak_kernel<1>, g, dim3(256), 0, ptr<float>(out), int(iters));
  else launch(mma_peak_kernel<2>, g, dim3(256), 0, ptr<float>(out), int(iters));
}

}  // namespace mg
