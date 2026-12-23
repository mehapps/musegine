// Launchers for the #11 drafter pieces.
#include "drafter.cuh"
#include "ops.h"

namespace mg {

// drafter r2: out optional, out_bf (bf16 copy of the result, the next GEMM's input) optional
void drafter_conv(const Tensor& y, const Tensor& delta, const Tensor& base, const OptT& out, const OptT& out_bf) {
  MG_CHECK_CUDA(y);
  TORCH_CHECK(delta.is_cuda() && base.is_cuda(), "drafter_conv: CUDA tensors");
  TORCH_CHECK(out.has_value() || out_bf.has_value(), "drafter_conv: out and / or out_bf");
  MG_CHECK_DT(y, at::kFloat); MG_CHECK_DT(delta, at::kFloat); MG_CHECK_DT(base, at::kFloat);
  const int n = int(y.size(0)), H = int(y.size(1)), group = 16, rows = 16;
  TORCH_CHECK(n % rows == 0 && delta.dim() == 3 && delta.size(0) == n && delta.size(1) == 2 &&
                  delta.size(2) == H / group && base.dim() == 2 && base.size(0) == 2 && base.size(1) == H,
              "drafter_conv: y [n (whole 16-row blocks), H], delta [n, 2, H/16], base [2, H]");
  const int64_t total = int64_t(n) * H;
  if (out.has_value()) {
    MG_CHECK_CUDA((*out));
    MG_CHECK_DT((*out), at::kFloat);
    TORCH_CHECK(out->is_contiguous() && out->numel() == total, "drafter_conv: out [n, H]");
  }
  if (out_bf.has_value()) {
    MG_CHECK_CUDA((*out_bf));
    MG_CHECK_DT((*out_bf), at::kBFloat16);
    TORCH_CHECK(out_bf->is_contiguous() && out_bf->numel() == total, "drafter_conv: out_bf [n, H]");
  }
  const dim3 grid(unsigned(std::min<int64_t>((total + 255) / 256, 65535)));
  if (!out_bf.has_value()) {
    launch(drafter_conv_kernel, grid, dim3(256), 0, ptr<const float>(y), ptr<const float>(delta), delta.stride(0),
           delta.stride(1), delta.stride(2), ptr<const float>(base), base.stride(0), base.stride(1), n, H, group,
           rows, ptr<float>(*out));
    return;
  }
  launch(drafter_conv2_kernel, grid, dim3(256), 0, ptr<const float>(y), ptr<const float>(delta), delta.stride(0),
         delta.stride(1), delta.stride(2), ptr<const float>(base), base.stride(0), base.stride(1), n, H, group, rows,
         optr<float>(out), optr<__nv_bfloat16>(out_bf));
}

void head_norm_rope(const Tensor& x, const OptT& w, double eps, const OptT& inv, const Tensor& pos, const OptT& out,
                    const OptT& out_f, const OptT& ring, int64_t layer, int64_t kv, const OptT& row_slot) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(2) == 128 && x.stride(2) == 1 && x.stride(1) == 128,
              "head_norm_rope: x [T, heads, 128] (rows may be strided)");
  MG_CHECK_DT(x, at::kFloat);
  HeadArgs p{};
  p.x = ptr<const float>(x); p.xs = x.stride(0); p.T = int(x.size(0)); p.heads = int(x.size(1));
  p.w = optr<const float>(w); p.eps = float(eps); p.inv = optr<const float>(inv); p.pos = ptr<const int32_t>(pos);
  if (out.has_value()) {
    TORCH_CHECK(out->dim() == 3 && out->stride(2) == 1 && out->stride(1) == 128, "head_norm_rope: out [T, heads, 128]");
    p.out = optr<__nv_bfloat16>(out); p.os = out->stride(0);
  }
  p.out_f = optr<float>(out_f);
  if (ring.has_value()) {
    TORCH_CHECK(ring->dim() == 6 && row_slot.has_value(), "head_norm_rope: ring [S, R, L, 2, heads, 128] + row_slot");
    p.ring = optr<__nv_bfloat16>(ring); p.R = int(ring->size(1)); p.L = int(ring->size(2)); p.layer = int(layer);
    p.kv = int(kv); p.row_slot = optr<const int32_t>(row_slot);
  }
  const int64_t items = int64_t(p.T) * p.heads;
  launch(head_norm_rope_kernel, dim3(unsigned((items + 7) / 8)), dim3(256), 0, p);
}

void drafter_embed(const Tensor& ids, const Tensor& codes, const Tensor& scales, double ws2, const Tensor& x) {
  MG_CHECK_CUDA(ids); MG_CHECK_CUDA(codes); MG_CHECK_CUDA(scales); MG_CHECK_CUDA(x);
  MG_CHECK_DT(ids, at::kInt);
  const int T = int(ids.numel()), H = int(x.size(1));
  TORCH_CHECK(codes.size(1) * 2 == H && x.size(0) == T, "drafter_embed: shapes");
  launch(drafter_embed_kernel, dim3(T), dim3(256), 0, ptr<const int32_t>(ids), ptr<const uint8_t>(codes),
         ptr<const uint8_t>(scales), H, float(ws2), ptr<float>(x));
}

// drafter r2: with a scratch (fp32 >= B C 2 k, C = the 2-D grid's chunks) and k <= 16, the two-stage kernels
// (topk_part / topk_merge, same output); MG_DR2_TOPK=0 (default MG_DRAFTER_R2) or no scratch: topk_rows_kernel
void topk_rows(const Tensor& logits, int64_t k, const Tensor& vals, const Tensor& ids, const OptT& scratch) {
  MG_CHECK_CUDA(logits); MG_CHECK_CUDA(vals); MG_CHECK_CUDA(ids);
  MG_CHECK_DT(ids, at::kLong);
  const int B = int(logits.size(0)), V = int(logits.size(1));
  TORCH_CHECK(k >= 1 && k <= 32 && vals.numel() == int64_t(B) * k && ids.numel() == int64_t(B) * k, "topk_rows: k <= 32");
  if (scratch.has_value() && k <= 16 && V >= k && env_int("MG_DR2_TOPK", env_int("MG_DRAFTER_R2", 1))) {
    MG_CHECK_CUDA((*scratch));
    const int C = std::max(1, std::min(64, V / 1024)), cs = (V + C - 1) / C, C2 = (V + cs - 1) / cs;
    if (cs <= TK_THREADS * TK_EPT && C2 * k <= TK_THREADS * TK_EPT &&
        scratch->numel() * scratch->element_size() >= int64_t(B) * C2 * 2 * k * 4) {
      uint32_t* part = reinterpret_cast<uint32_t*>(scratch->data_ptr());
      launch(topk_part_kernel, dim3(C2, B), dim3(TK_THREADS), 0, ptr<const float>(logits), V, int(k), C2, cs, part);
      launch(topk_merge_kernel, dim3(B), dim3(TK_THREADS), 0, static_cast<const uint32_t*>(part), int(k), C2,
             ptr<float>(vals), ptr<int64_t>(ids));
      return;
    }
  }
  launch(topk_rows_kernel, dim3(B), dim3(SMP_THREADS), 0, ptr<const float>(logits), V, int(k), ptr<float>(vals),
         ptr<int64_t>(ids));
}

// drafter r2: x0 int64 [B / 15] given -> pred_ids is not read: row b's predecessors are x0[b / 15] (a request's first
// row) or row b - 1's candidates (the old path's two copies into pred_ids)
void codebook_scores(const Tensor& u, const Tensor& g, const Tensor& pred_cb, const Tensor& succ_cb,
                     const Tensor& pred_ids, const Tensor& cand_ids, const Tensor& S, const OptT& x0) {
  for (const Tensor* t : {&u, &g, &pred_cb, &succ_cb, &pred_ids, &cand_ids, &S}) MG_CHECK_CUDA(*t);
  MG_CHECK_DT(pred_cb, at::kBFloat16); MG_CHECK_DT(succ_cb, at::kBFloat16);
  MG_CHECK_DT(pred_ids, at::kLong); MG_CHECK_DT(cand_ids, at::kLong);
  const int B = int(u.size(0)), R = int(g.size(1));
  TORCH_CHECK(u.size(1) == 16 && pred_ids.numel() == int64_t(B) * 16 && cand_ids.numel() == int64_t(B) * 16 &&
                  pred_cb.size(1) == R && succ_cb.size(1) == R && S.numel() == int64_t(B) * 256, "codebook_scores");
  if (x0.has_value()) {
    MG_CHECK_CUDA((*x0));
    MG_CHECK_DT((*x0), at::kLong);
    TORCH_CHECK(B % 15 == 0 && x0->numel() >= B / 15 && x0->stride(-1) == 1, "codebook_scores: x0 [B / 15] (15 rows a request)");
    launch(codebook_scores2_kernel, dim3(B), dim3(256), 0, ptr<const float>(u), ptr<const float>(g),
           ptr<const __nv_bfloat16>(pred_cb), ptr<const __nv_bfloat16>(succ_cb), ptr<const int64_t>(*x0),
           ptr<const int64_t>(cand_ids), R, ptr<float>(S));
    return;
  }
  launch(codebook_scores_kernel, dim3(B), dim3(256), 0, ptr<const float>(u), ptr<const float>(g),
         ptr<const __nv_bfloat16>(pred_cb), ptr<const __nv_bfloat16>(succ_cb), ptr<const int64_t>(pred_ids),
         ptr<const int64_t>(cand_ids), R, ptr<float>(S));
}

void swiglu_bf16(const Tensor& gu, const Tensor& m) {
  MG_CHECK_CUDA(gu); MG_CHECK_CUDA(m);
  MG_CHECK_DT(gu, at::kFloat); MG_CHECK_DT(m, at::kBFloat16);
  const int T = int(gu.size(0)), F = int(gu.size(1) / 2);
  TORCH_CHECK(gu.size(1) == 2 * F && m.numel() == int64_t(T) * F, "swiglu_bf16: gu [T, 2F] -> m [T, F]");
  const int64_t total = int64_t(T) * F;
  launch(swiglu_bf16_kernel, dim3(unsigned(std::min<int64_t>((total + 255) / 256, 65535))), dim3(256), 0,
         ptr<const float>(gu), T, F, ptr<__nv_bfloat16>(m));
}

// drafter r2: the round's draft selection (model.Cuda._walk_run's torch ops) in one kernel: S fp32 [A, 15, 16, 16],
// cand int64 [A, 15, 16], seed / step int64 [A], temperature fp32 [A] -> ids int64 [A, 15], conf fp32 [A, 15], Z
// (tree spec) fp32 [A, 15, 16, 16]
void drafter_walk(const Tensor& S, const Tensor& cand, const Tensor& seed, const Tensor& step, const Tensor& temp,
                  const Tensor& ids, const Tensor& conf, const OptT& Z) {
  for (const Tensor* t : {&S, &cand, &seed, &step, &temp, &ids, &conf}) MG_CHECK_CUDA(*t);
  MG_CHECK_DT(S, at::kFloat); MG_CHECK_DT(cand, at::kLong); MG_CHECK_DT(seed, at::kLong); MG_CHECK_DT(step, at::kLong);
  MG_CHECK_DT(temp, at::kFloat); MG_CHECK_DT(ids, at::kLong); MG_CHECK_DT(conf, at::kFloat);
  const int A = int(ids.size(0));
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 15 && ids.is_contiguous() && conf.numel() == A * 15 &&
                  conf.is_contiguous() && S.numel() == int64_t(A) * 15 * 256 && S.is_contiguous() &&
                  cand.numel() == int64_t(A) * 15 * 16 && cand.is_contiguous() && seed.numel() == A &&
                  step.numel() == A && temp.numel() == A && seed.stride(-1) == 1 && step.stride(-1) == 1 &&
                  temp.stride(-1) == 1,
              "drafter_walk: S [A, 15, 16, 16], cand [A, 15, 16], seed / step / temp [A] -> ids / conf [A, 15]");
  if (Z.has_value()) {
    MG_CHECK_CUDA((*Z));
    MG_CHECK_DT((*Z), at::kFloat);
    TORCH_CHECK(Z->numel() == S.numel() && Z->is_contiguous(), "drafter_walk: Z like S");
  }
  launch(drafter_walk_kernel, dim3(A), dim3(32), 0, ptr<const float>(S), ptr<const int64_t>(cand),
         ptr<const int64_t>(seed), ptr<const int64_t>(step), ptr<const float>(temp), ptr<int64_t>(ids),
         ptr<float>(conf), optr<float>(Z));
}

// drafter r2: res = first ? x : x + res, h = bf16(prenorm(res, gain)), hf = float(h) (kref.drafter_residual_norm)
void drafter_resnorm(const Tensor& x, const Tensor& res, const Tensor& gain, double eps, int64_t first, const Tensor& h,
                     const OptT& hf) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(res); MG_CHECK_CUDA(gain); MG_CHECK_CUDA(h);
  MG_CHECK_DT(x, at::kFloat); MG_CHECK_DT(res, at::kFloat); MG_CHECK_DT(gain, at::kFloat); MG_CHECK_DT(h, at::kBFloat16);
  const int T = int(x.size(0)), H = int(x.size(1));
  TORCH_CHECK(x.is_contiguous() && res.is_contiguous() && h.is_contiguous() && res.numel() == int64_t(T) * H &&
                  h.numel() == int64_t(T) * H && gain.numel() == H, "drafter_resnorm: x / res / h [T, H], gain [H]");
  if (hf.has_value()) {
    MG_CHECK_CUDA((*hf));
    MG_CHECK_DT((*hf), at::kFloat);
    TORCH_CHECK(hf->is_contiguous() && hf->numel() == int64_t(T) * H, "drafter_resnorm: hf [T, H]");
  }
  const float* xp = ptr<const float>(x);
  float* rp = ptr<float>(res);
  const float* gp = ptr<const float>(gain);
  __nv_bfloat16* hp = ptr<__nv_bfloat16>(h);
  float* fp = optr<float>(hf);
  const int f = first ? 1 : 0;
  switch (H) {
    case 6656: launch(drafter_resnorm_kernel<26>, dim3(T), dim3(256), 0, xp, rp, gp, float(eps), f, hp, fp); break;
    case 1536: launch(drafter_resnorm_kernel<6>, dim3(T), dim3(256), 0, xp, rp, gp, float(eps), f, hp, fp); break;
    case 512: launch(drafter_resnorm_kernel<2>, dim3(T), dim3(256), 0, xp, rp, gp, float(eps), f, hp, fp); break;
    case 256: launch(drafter_resnorm_kernel<1>, dim3(T), dim3(256), 0, xp, rp, gp, float(eps), f, hp, fp); break;
    default: TORCH_CHECK(false, "drafter_resnorm: row width ", H, " not compiled (H = 256 * EPT)");
  }
}

// drafter r2: the round's q|k|v epilogue in one launch, written straight into the attention's 17-row groups
void drafter_qkv_post(const Tensor& qkv, const Tensor& qn, const Tensor& kn, double eps, const Tensor& inv,
                      const Tensor& pos, int64_t nq, int64_t nkv, const Tensor& qa, const Tensor& ka, const Tensor& va) {
  for (const Tensor* t : {&qkv, &qn, &kn, &inv, &pos, &qa, &ka, &va}) MG_CHECK_CUDA(*t);
  MG_CHECK_DT(qkv, at::kFloat); MG_CHECK_DT(pos, at::kInt);
  MG_CHECK_DT(qa, at::kBFloat16); MG_CHECK_DT(ka, at::kBFloat16); MG_CHECK_DT(va, at::kBFloat16);
  const int n = int(qkv.size(0));
  TORCH_CHECK(n % 16 == 0 && qkv.is_contiguous() && qkv.size(1) == (nq + 2 * nkv) * 128 && pos.numel() >= n &&
                  qa.is_contiguous() && ka.is_contiguous() && va.is_contiguous() &&
                  qa.numel() >= int64_t(n / 16 * 17) * nq * 128 && ka.numel() >= int64_t(n / 16 * 17) * nkv * 128 &&
                  va.numel() >= int64_t(n / 16 * 17) * nkv * 128 && qn.numel() == 128 && kn.numel() == 128,
              "drafter_qkv_post: qkv fp32 [n (16-row groups), (nq + 2 nkv) 128] -> q / k / v [n / 16 * 17, heads, 128]");
  QkvPostArgs p{};
  p.qkv = ptr<const float>(qkv); p.n = n; p.nq = int(nq); p.nkv = int(nkv);
  p.qn = ptr<const float>(qn); p.kn = ptr<const float>(kn); p.eps = float(eps); p.inv = ptr<const float>(inv);
  p.pos = ptr<const int32_t>(pos);
  p.qa = ptr<__nv_bfloat16>(qa); p.ka = ptr<__nv_bfloat16>(ka); p.va = ptr<__nv_bfloat16>(va);
  const int64_t items = int64_t(n) * (nq + 2 * nkv);
  launch(drafter_qkv_post_kernel, dim3(unsigned((items + 7) / 8)), dim3(256), 0, p);
}

}  // namespace mg
