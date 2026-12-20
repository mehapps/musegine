// Launchers for the #11 drafter pieces.
#include "drafter.cuh"
#include "ops.h"

namespace mg {

void drafter_conv(const Tensor& y, const Tensor& delta, const Tensor& base, const Tensor& out) {
  MG_CHECK_CUDA(y); MG_CHECK_CUDA(out);
  TORCH_CHECK(delta.is_cuda() && base.is_cuda(), "drafter_conv: CUDA tensors");
  MG_CHECK_DT(y, at::kFloat); MG_CHECK_DT(delta, at::kFloat); MG_CHECK_DT(base, at::kFloat);
  const int n = int(y.size(0)), H = int(y.size(1)), group = 16, rows = 16;
  TORCH_CHECK(n % rows == 0 && delta.dim() == 3 && delta.size(0) == n && delta.size(1) == 2 &&
                  delta.size(2) == H / group && base.dim() == 2 && base.size(0) == 2 && base.size(1) == H,
              "drafter_conv: y [n (whole 16-row blocks), H], delta [n, 2, H/16], base [2, H]");
  const int64_t total = int64_t(n) * H;
  launch(drafter_conv_kernel, dim3(unsigned(std::min<int64_t>((total + 255) / 256, 65535))), dim3(256), 0,
         ptr<const float>(y), ptr<const float>(delta), delta.stride(0), delta.stride(1), delta.stride(2),
         ptr<const float>(base), base.stride(0), base.stride(1), n, H, group, rows, ptr<float>(out));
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

void topk_rows(const Tensor& logits, int64_t k, const Tensor& vals, const Tensor& ids) {
  MG_CHECK_CUDA(logits); MG_CHECK_CUDA(vals); MG_CHECK_CUDA(ids);
  MG_CHECK_DT(ids, at::kLong);
  const int B = int(logits.size(0)), V = int(logits.size(1));
  TORCH_CHECK(k >= 1 && k <= 32 && vals.numel() == int64_t(B) * k && ids.numel() == int64_t(B) * k, "topk_rows: k <= 32");
  launch(topk_rows_kernel, dim3(B), dim3(SMP_THREADS), 0, ptr<const float>(logits), V, int(k), ptr<float>(vals),
         ptr<int64_t>(ids));
}

void codebook_scores(const Tensor& u, const Tensor& g, const Tensor& pred_cb, const Tensor& succ_cb,
                     const Tensor& pred_ids, const Tensor& cand_ids, const Tensor& S) {
  for (const Tensor* t : {&u, &g, &pred_cb, &succ_cb, &pred_ids, &cand_ids, &S}) MG_CHECK_CUDA(*t);
  MG_CHECK_DT(pred_cb, at::kBFloat16); MG_CHECK_DT(succ_cb, at::kBFloat16);
  MG_CHECK_DT(pred_ids, at::kLong); MG_CHECK_DT(cand_ids, at::kLong);
  const int B = int(u.size(0)), R = int(g.size(1));
  TORCH_CHECK(u.size(1) == 16 && pred_ids.numel() == int64_t(B) * 16 && cand_ids.numel() == int64_t(B) * 16 &&
                  pred_cb.size(1) == R && succ_cb.size(1) == R && S.numel() == int64_t(B) * 256, "codebook_scores");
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

}  // namespace mg
