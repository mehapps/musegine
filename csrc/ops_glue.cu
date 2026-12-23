// Launchers for #5 glue, #2a epilogue + #12 KV writes and copies.
#include "glue.cuh"
#include "ops.h"

namespace mg {

namespace {

// rows of H = 256 * EPT: text 6656 (26), ViT 1536 (6)
template <template <int> class F, typename... A>
void by_ept(int H, A&&... a) {
  switch (H) {
    case 6656: F<26>::run(std::forward<A>(a)...); break;
    case 1536: F<6>::run(std::forward<A>(a)...); break;
    case 256: F<1>::run(std::forward<A>(a)...); break;  // tiny test model
    case 512: F<2>::run(std::forward<A>(a)...); break;
    default: TORCH_CHECK(false, "row width ", H, " not compiled (H = 256 * EPT)");
  }
}

template <int EPT>
struct EmbedL {
  static void run(int T, const int32_t* ids, const uint8_t* c, const uint8_t* s, float ws2, float eps, float* x) {
    launch(embed_rows_kernel<EPT>, dim3(T), dim3(256), 0, ids, c, s, ws2, eps, x);
  }
};

template <int EPT>
struct PrenormL {
  static void run(int T, int mode, const float* x, const float* g, float eps, NormOut o) {
    if (mode == 1) launch(prenorm_kernel<EPT, 1>, dim3(T), dim3(256), 0, x, g, eps, o);
    else if (mode == 2) launch(prenorm_kernel<EPT, 2>, dim3(T), dim3(256), 0, x, g, eps, o);
    else launch(prenorm_kernel<EPT, 3>, dim3(T), dim3(256), 0, x, g, eps, o);
  }
};

template <int EPT>
struct PostL {
  static void run(int T, int next, const PostArgs& p) {
    if (env_int("MG_GLUE_V1", 0)) {  // perf round 1 rollback: the old kernel
      if (next == 0) launch(post_edit_residual_kernel<EPT, 0>, dim3(T), dim3(256), 0, p);
      else if (next == 1) launch(post_edit_residual_kernel<EPT, 1>, dim3(T), dim3(256), 0, p);
      else launch(post_edit_residual_kernel<EPT, 2>, dim3(T), dim3(256), 0, p);
      return;
    }
    if (next == 0) launch(post_edit_residual_v2_kernel<EPT, 0>, dim3(T), dim3(256), 0, p);
    else if (next == 1) launch(post_edit_residual_v2_kernel<EPT, 1>, dim3(T), dim3(256), 0, p);
    else launch(post_edit_residual_v2_kernel<EPT, 2>, dim3(T), dim3(256), 0, p);
  }
};

// perf round 1: CTAs per row for the row-splittable glue at decode sizes (T <= 32); v1 (MG_GLUE_V1=1): 1
int glue_y(int T, int want) { return env_int("MG_GLUE_V1", 0) || T > 32 ? 1 : want; }
bool pdl_early() { return !env_int("MG_GLUE_V1", 0) && env_int("MG_PDL_EARLY", 1); }

NormOut norm_out_args(int64_t mode, const OptT& h, const OptT& codes, const OptT& scales, const OptT& gs, int64_t T,
                      int64_t H) {
  NormOut o{};
  if (mode == 1) {
    TORCH_CHECK(h.has_value() && h->scalar_type() == at::kBFloat16 && h->numel() == T * H, "norm: h bf16 [T, H]");
    o.h = optr<__nv_bfloat16>(h);
  } else if (mode == 2) {
    TORCH_CHECK(codes.has_value() && scales.has_value() && gs.has_value(), "norm: codes / scales / gs");
    TORCH_CHECK(codes->numel() == T * H / 2 && scales->numel() == T * H / 16 && gs->numel() == T, "norm: quant shapes");
    o.codes = optr<uint8_t>(codes);
    o.scales = optr<uint8_t>(scales);
    o.gs = optr<float>(gs);
    // decode r5: block-per-thread act-quant (same bytes); its 8-byte code stores need an aligned codes tensor
    o.qblk = env_int("MG_GLUE_QBLK", 1) && reinterpret_cast<uintptr_t>(o.codes) % 8 == 0;
  } else if (mode == 3) {
    TORCH_CHECK(h.has_value() && h->scalar_type() == at::kFloat && h->numel() == T * H, "norm: h fp32 [T, H]");
    o.hf = optr<float>(h);
  }
  return o;
}

}  // namespace

void embed_rows(const Tensor& ids, const Tensor& codes, const Tensor& scales, double ws2, double eps, const Tensor& x) {
  MG_CHECK_CUDA(ids); MG_CHECK_CUDA(codes); MG_CHECK_CUDA(scales); MG_CHECK_CUDA(x);
  MG_CHECK_DT(ids, at::kInt);
  MG_CHECK_DT(x, at::kFloat);
  const int T = int(ids.numel()), H = int(x.size(1));
  TORCH_CHECK(codes.size(1) * 2 == H && x.size(0) == T, "embed_rows: shapes");
  by_ept<EmbedL>(H, T, ptr<const int32_t>(ids), ptr<const uint8_t>(codes), ptr<const uint8_t>(scales), float(ws2),
                 float(eps), ptr<float>(x));
}

// mode 1: bf16 h (kref.prenorm), 2: NVFP4 act-quant (kref.prenorm_quant), 3: fp32 h (weightless norms with gain 1)
void prenorm(const Tensor& x, const Tensor& gain, double eps, int64_t mode, const OptT& h, const OptT& codes,
             const OptT& scales, const OptT& gs) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(gain);
  MG_CHECK_DT(x, at::kFloat);
  const int T = int(x.size(0)), H = int(x.size(1));
  TORCH_CHECK(gain.numel() == H && mode >= 1 && mode <= 3, "prenorm: gain [H], mode 1..3");
  NormOut o = norm_out_args(mode, h, codes, scales, gs, T, H);
  by_ept<PrenormL>(H, T, int(mode), ptr<const float>(x), ptr<const float>(gain), float(eps), o);
}

void post_edit_residual(const Tensor& x, const Tensor& y, const OptT& v, const OptT& cparts, double s,
                        const Tensor& gain, double eps, const OptT& z, int64_t next, const OptT& gain2, double eps2,
                        const OptT& h, const OptT& codes, const OptT& scales, const OptT& gs) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(y); MG_CHECK_CUDA(gain);
  MG_CHECK_DT(x, at::kFloat);
  MG_CHECK_DT(y, at::kFloat);
  const int T = int(x.size(0)), H = int(x.size(1));
  TORCH_CHECK(y.sizes() == x.sizes() && gain.numel() == H && H % PART == 0, "post_edit_residual: shapes");
  TORCH_CHECK(next >= 0 && next <= 2, "post_edit_residual: next 0..2");
  PostArgs p{};
  p.x = ptr<float>(x); p.y = ptr<const float>(y); p.v = optr<const float>(v); p.cparts = optr<const float>(cparts);
  p.s = float(s); p.gain = ptr<const float>(gain); p.eps = float(eps); p.z = optr<float>(z);
  if (cparts.has_value()) TORCH_CHECK(cparts->numel() == int64_t(T) * (H / PART), "post_edit_residual: cparts [T, H/128]");
  if (next) {
    TORCH_CHECK(gain2.has_value() && gain2->numel() == H, "post_edit_residual: gain2 [H]");
    p.gain2 = optr<const float>(gain2);
    p.eps2 = float(eps2);
    p.next = norm_out_args(next, h, codes, scales, gs, T, H);
  }
  p.early = pdl_early();
  p.xpre = env_int("MG_POST_XPRE", 1);  // decode r5 (glue.cuh post_edit_residual_v2_kernel: x before the PDL wait)
  by_ept<PostL>(H, T, int(next), p);
}

void edit_partials(const Tensor& y, const Tensor& v, const Tensor& parts) {
  MG_CHECK_CUDA(y); MG_CHECK_CUDA(v); MG_CHECK_CUDA(parts);
  const int T = int(y.size(0)), H = int(y.size(1));
  TORCH_CHECK(H % PART == 0 && parts.numel() == int64_t(T) * (H / PART), "edit_partials: shapes");
  launch(edit_partials_kernel, dim3(T, H / PART), dim3(32), 0, ptr<const float>(y), ptr<const float>(v), H,
         ptr<float>(parts));
}

void down_act_quant(const Tensor& m, const Tensor& amax, const Tensor& codes, const Tensor& scales, const Tensor& gs) {
  MG_CHECK_CUDA(m); MG_CHECK_CUDA(amax); MG_CHECK_CUDA(codes); MG_CHECK_CUDA(scales); MG_CHECK_CUDA(gs);
  MG_CHECK_DT(m, at::kBFloat16);
  const int T = int(m.size(0)), F = int(m.size(1));
  TORCH_CHECK(F % PART == 0 && amax.numel() == int64_t(T) * (F / PART) && codes.numel() == int64_t(T) * F / 2 &&
                  scales.numel() == int64_t(T) * F / 16 && gs.numel() == T, "down_act_quant: shapes");
  const int Y = glue_y(T, (F / 16 + 255) / 256);
  launch(down_act_quant_kernel, dim3(T, Y), dim3(256), 0, ptr<const __nv_bfloat16>(m), ptr<const float>(amax), F,
         ptr<uint8_t>(codes), ptr<uint8_t>(scales), ptr<float>(gs), int(pdl_early()));
}

QkvgArgs qkvg_args(const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv,
                   const Tensor& pos, const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate,
                   const OptT& ring, int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs,
                   const OptT& tbl, int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr,
                   const OptT& v_scr, const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs) {
  MG_CHECK_CUDA(acc); MG_CHECK_CUDA(pos); MG_CHECK_CUDA(q); MG_CHECK_CUDA(gate);
  MG_CHECK_DT(acc, at::kFloat);
  MG_CHECK_DT(pos, at::kInt);
  const int T = int(acc.size(0));
  TORCH_CHECK(acc.size(1) == (2 * nh + 2 * nkv) * 128, "qkvg_post: acc [T, (2 nh + 2 nkv) 128]");
  QkvgArgs p{};
  p.acc = ptr<const float>(acc); p.T = T; p.nh = int(nh); p.nkv = int(nkv); p.qk_scale = float(qk_scale);
  p.eps = float(eps); p.inv = optr<const float>(inv); p.pos = ptr<const int32_t>(pos);
  p.row_slot = optr<const int32_t>(row_slot); p.row_flags = optr<const int32_t>(row_flags);
  p.q = ptr<__nv_bfloat16>(q); p.gate = ptr<__nv_bfloat16>(gate);
  if (ring.has_value()) {  // [S, R, SW, 2, nkv, 128]
    TORCH_CHECK(ring->dim() == 6 && row_slot.has_value(), "qkvg_post: ring [S, R, SW, 2, nkv, 128] + row_slot");
    p.ring = optr<__nv_bfloat16>(ring); p.R = int(ring->size(1)); p.SW = int(ring->size(2)); p.layer = int(layer);
  }
  if (pk.has_value()) {  // pool [slots, G, nkv, 64], or layer-major [pages, G, 256, nkv, 64] (decode attn r7)
    TORCH_CHECK(pks.has_value() && pv.has_value() && pvs.has_value() && tbl.has_value() && row_slot.has_value(),
                "qkvg_post: pages need pk / pks / pv / pvs / tbl / row_slot");
    MG_CHECK_DT(*tbl, at::kInt);
    p.pk = optr<uint8_t>(pk); p.pks = optr<uint8_t>(pks); p.pv = optr<uint8_t>(pv); p.pvs = optr<uint8_t>(pvs);
    p.tbl = optr<const int32_t>(tbl); p.tbl_stride = int(tbl->size(1));
    p.lmaj = pk->dim() == 5;
    TORCH_CHECK(!p.lmaj || pk->size(2) == PAGE, "qkvg_post: layer-major pool [pages, G, 256, nkv, 64]");
    p.G = int(p.lmaj ? pk->size(1) : pk->size(pk->dim() - 3));
    p.glayer = int(glayer);
  }
  p.k_out = optr<float>(k_out); p.v_out = optr<float>(v_out);
  p.k_scr = optr<__nv_bfloat16>(k_scr); p.v_scr = optr<__nv_bfloat16>(v_scr);
  p.kq_out = optr<uint8_t>(kq); p.kqs_out = optr<uint8_t>(kqs); p.vq_out = optr<uint8_t>(vq); p.vqs_out = optr<uint8_t>(vqs);
  p.early = pdl_early();
  return p;
}

void qkvg_post(const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv,
               const Tensor& pos, const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate,
               const OptT& ring, int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs,
               const OptT& tbl, int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr,
               const OptT& v_scr, const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs) {
  const QkvgArgs p = qkvg_args(acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate, ring, layer, pk, pks,
                               pv, pvs, tbl, glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs);
  launch(qkvg_post_kernel, dim3(p.T, glue_y(p.T, int((nh + 2 * nkv + 7) / 8))), dim3(256), 0, p);
}

void scratch_to_ring(const Tensor& k_scr, const Tensor& v_scr, const Tensor& pos, const Tensor& row_slot,
                     const Tensor& row_flags, const Tensor& ring, int64_t layer) {
  MG_CHECK_CUDA(k_scr); MG_CHECK_CUDA(v_scr); MG_CHECK_CUDA(pos); MG_CHECK_CUDA(row_slot); MG_CHECK_CUDA(row_flags);
  MG_CHECK_CUDA(ring);
  TORCH_CHECK(ring.dim() == 6 && k_scr.dim() == 3 && k_scr.size(2) == 128 && ring.size(4) == k_scr.size(1) &&
                  k_scr.sizes() == v_scr.sizes(), "scratch_to_ring: scratch [T, nkv, 128], ring [S, R, SW, 2, nkv, 128]");
  const int T = int(k_scr.size(0));
  launch(scratch_to_ring_kernel, dim3(T), dim3(128), 0, ptr<const __nv_bfloat16>(k_scr), ptr<const __nv_bfloat16>(v_scr),
         ptr<const int32_t>(pos), ptr<const int32_t>(row_slot), ptr<const int32_t>(row_flags), int(k_scr.size(1)),
         ptr<__nv_bfloat16>(ring), int(ring.size(1)), int(ring.size(2)), int(layer));
}

void kv_quant_rows(const Tensor& k, const Tensor& v, const Tensor& kc, const Tensor& ks, const Tensor& vc,
                   const Tensor& vs) {
  MG_CHECK_CUDA(k); MG_CHECK_CUDA(v);
  TORCH_CHECK(k.size(-1) == 128 && k.sizes() == v.sizes(), "kv_quant_rows: k / v [T, nkv, 128]");
  const int64_t rh = k.numel() / 128;
  launch(kv_quant_rows_kernel, dim3(unsigned(rh), 2), dim3(32), 0, ptr<const float>(k), ptr<const float>(v),
         int(k.size(1)), ptr<uint8_t>(kc), ptr<uint8_t>(ks), ptr<uint8_t>(vc), ptr<uint8_t>(vs));
}

// ring [R, ...row] <-> win [rows, ...row]; dir 0: snapshot (ring -> win), 1: restore
void ring_window_copy(const Tensor& ring, const Tensor& win, int64_t P, int64_t dir) {
  MG_CHECK_CUDA(ring); MG_CHECK_CUDA(win);
  const int R = int(ring.size(0)), rows = int(win.size(0));
  const int64_t rb = ring.numel() / R * ring.element_size();
  TORCH_CHECK(win.numel() / std::max(rows, 1) * win.element_size() == rb && rb % 16 == 0 && rows <= P, "ring_window_copy");
  launch(ring_window_copy_kernel, dim3(rows), dim3(256), 0, ptr<uint8_t>(ring), ptr<uint8_t>(win), P, rows, R, rb,
         int(dir));
}

}  // namespace mg
