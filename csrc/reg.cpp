// torch.ops.musegine.*: every op returns nothing and writes into caller-provided tensors (ARCHITECTURE §3.1).
#include "ops.h"

TORCH_LIBRARY(musegine, m) {
  m.def("repack(Tensor src, Tensor(a!) dst, int kind, int K, int map, int half) -> ()", &mg::repack);
  m.def("gemm_w4a4(Tensor w, Tensor ws, Tensor a, Tensor a_s, Tensor gs, float ws2, int epi, Tensor(a!) out, "
        "Tensor(b!)? amax, int variant) -> ()", &mg::gemm_w4a4);
  m.def("gemm_w4a16(Tensor w, Tensor ws, Tensor x, float ws2, float softcap, int epi, Tensor? bias, Tensor(a!) out, "
        "int variant) -> ()", &mg::gemm_w4a16);
  m.def("qkvg_gemm(Tensor w, Tensor ws, Tensor x, float ws2, int variant, Tensor(a!) acc, int nh, int nkv, "
        "float qk_scale, float eps, Tensor? inv, Tensor pos, Tensor? row_slot, Tensor? row_flags, Tensor(b!) q, "
        "Tensor(c!) gate, Tensor(d!)? ring, int layer, Tensor(e!)? pk, Tensor(f!)? pks, Tensor(g!)? pv, "
        "Tensor(h!)? pvs, Tensor? tbl, int glayer, Tensor(i!)? k_out, Tensor(j!)? v_out, Tensor(k!)? k_scr, "
        "Tensor(l!)? v_scr, Tensor(m!)? kq, Tensor(n!)? kqs, Tensor(o!)? vq, Tensor(p!)? vqs) -> ()", &mg::qkvg_gemm);
  m.def("xpf_link(Tensor w, Tensor? nw, Tensor? nws, int K, int a4, int mb, int tail, int own_mb) -> ()",
        &mg::xpf_link);
  m.def("xpf_clear() -> ()", &mg::xpf_clear);
  m.def("scale4_link(Tensor w, Tensor ws, Tensor? rec, Tensor? base, int a4, int K) -> ()", &mg::scale4_link);
  m.def("scale4_clear() -> ()", &mg::scale4_clear);
  m.def("scale4_check(Tensor rec, Tensor base, Tensor ws, int a4, int K, Tensor(a!) bad) -> ()", &mg::scale4_check);
  m.def("act_quant8(Tensor x, Tensor(a!) x8, Tensor(b!) gs) -> ()", &mg::act_quant8);
  m.def("gemm_w4a16_x8(Tensor w, Tensor ws, Tensor x8, Tensor gs, float ws2, int wsh, Tensor(a!) out) -> ()",
        &mg::gemm_w4a16_x8);
  m.def("embed_rows(Tensor ids, Tensor codes, Tensor scales, float ws2, float eps, Tensor(a!) x) -> ()", &mg::embed_rows);
  m.def("prenorm(Tensor x, Tensor gain, float eps, int mode, Tensor(a!)? h, Tensor(b!)? codes, Tensor(c!)? scales, "
        "Tensor(d!)? gs) -> ()", &mg::prenorm);
  m.def("post_edit_residual(Tensor(a!) x, Tensor y, Tensor? v, Tensor? cparts, float s, Tensor gain, float eps, "
        "Tensor(b!)? z, int next, Tensor? gain2, float eps2, Tensor(c!)? h, Tensor(d!)? codes, Tensor(e!)? scales, "
        "Tensor(f!)? gs) -> ()", &mg::post_edit_residual);
  m.def("edit_partials(Tensor y, Tensor v, Tensor(a!) parts) -> ()", &mg::edit_partials);
  m.def("down_act_quant(Tensor m, Tensor amax, Tensor(a!) codes, Tensor(b!) scales, Tensor(c!) gs) -> ()",
        &mg::down_act_quant);
  m.def("qkvg_post(Tensor acc, int nh, int nkv, float qk_scale, float eps, Tensor? inv, Tensor pos, Tensor? row_slot, "
        "Tensor? row_flags, Tensor(a!) q, Tensor(b!) gate, Tensor(c!)? ring, int layer, Tensor(d!)? pk, "
        "Tensor(e!)? pks, Tensor(f!)? pv, Tensor(g!)? pvs, Tensor? tbl, int glayer, Tensor(h!)? k_out, "
        "Tensor(i!)? v_out, Tensor(j!)? k_scr, Tensor(k!)? v_scr, Tensor(l!)? kq, Tensor(m!)? kqs, Tensor(n!)? vq, "
        "Tensor(o!)? vqs) -> ()", &mg::qkvg_post);
  m.def("scratch_to_ring(Tensor k_scr, Tensor v_scr, Tensor pos, Tensor row_slot, Tensor row_flags, Tensor(a!) ring, "
        "int layer) -> ()", &mg::scratch_to_ring);
  m.def("kv_quant_rows(Tensor k, Tensor v, Tensor(a!) kc, Tensor(b!) ks, Tensor(c!) vc, Tensor(d!) vs) -> ()",
        &mg::kv_quant_rows);
  m.def("ring_window_copy(Tensor(a!) ring, Tensor(b!) win, int P, int dir) -> ()", &mg::ring_window_copy);
  m.def("attention(Tensor q, Tensor? gate, Tensor(a!) out, Tensor? pos, Tensor? row_slot, Tensor cta, int nkv, "
        "float scale, int window, int G, int kind, Tensor? pk, Tensor? pks, Tensor? pv, Tensor? pvs, Tensor? tbl, "
        "int glayer, Tensor? ring, int layer, Tensor? k_scr, Tensor? v_scr, Tensor? kg, Tensor? vg, Tensor? idx, "
        "Tensor(b!)? part_o, Tensor(c!)? part_ml, Tensor? row_cta, Tensor(d!)? row_ws, int coop2_from, "
        "Tensor? tmask=None, Tensor? kvs=None) -> ()",
        &mg::attention);
  m.def("kv_summary(Tensor pk, Tensor pks, Tensor ids, Tensor(a!) km) -> ()", &mg::kv_summary);
  m.def("sparse_select(Tensor q, Tensor desc, Tensor(a!) tbl, Tensor km, int glayer, Tensor(b!) qv, Tensor(c!) hmax, "
        "Tensor(d!) sc, int inrow) -> ()", &mg::sparse_select);
  m.def("mma_peak(Tensor(a!) out, int kind, int iters) -> ()", &mg::mma_peak);
  m.def("attn_prof(Tensor(a!) out, bool reset) -> ()", &mg::attn_prof);
  m.def("sample(Tensor(a!) logits, Tensor temp, Tensor top_p, Tensor top_k, Tensor min_p, Tensor rep, Tensor freq, "
        "Tensor pres, Tensor seed, Tensor step, Tensor? bias, Tensor? counts, Tensor? seen, Tensor? bits, "
        "Tensor? ban, Tensor? lp_k, Tensor(b!) token, Tensor(c!)? thr, Tensor(d!)? lp_tok, Tensor(e!)? lp_ids, "
        "Tensor(f!)? lp_val, Tensor(g!)? ws=None, int mode=0) -> ()", &mg::sample);
  m.def("dequant_mxfp8(Tensor w, Tensor e8, Tensor(a!) out) -> ()", &mg::dequant_mxfp8);
  m.def("dequant_nvfp4(Tensor c, Tensor s, Tensor(a!) out) -> ()", &mg::dequant_nvfp4);
  m.def("vit_gemm(Tensor a, Tensor b, Tensor? bias, float ws2, int epi, Tensor(a!)? out, Tensor(b!)? out_bf) -> ()",
        &mg::vit_gemm);
  m.def("patch_embed(Tensor px, Tensor w, Tensor table, Tensor idx, Tensor wt, int hw, Tensor(a!) out) -> ()",
        &mg::patch_embed);
  m.def("layer_norm(Tensor x, Tensor w, Tensor b, float eps, Tensor(a!)? out, Tensor(b!)? out_bf) -> ()",
        &mg::layer_norm);
  m.def("vit_qkv_post(Tensor qkv, Tensor cos_t, Tensor sin_t, int hw, Tensor(a!) q, Tensor(b!) k, Tensor(c!) v) -> ()",
        &mg::vit_qkv_post);
  m.def("video_pool(Tensor x, int t, int h, int w, Tensor(a!) out) -> ()", &mg::video_pool);
  m.def("pixel_shuffle(Tensor x, int t, int h, int w, Tensor(a!) out) -> ()", &mg::pixel_shuffle);
  m.def("drafter_conv(Tensor y, Tensor delta, Tensor base, Tensor(a!)? out, Tensor(b!)? out_bf=None) -> ()",
        &mg::drafter_conv);
  m.def("head_norm_rope(Tensor x, Tensor? w, float eps, Tensor? inv, Tensor pos, Tensor(a!)? out, Tensor(b!)? out_f, "
        "Tensor(c!)? ring, int layer, int kv, Tensor? row_slot) -> ()", &mg::head_norm_rope);
  m.def("drafter_embed(Tensor ids, Tensor codes, Tensor scales, float ws2, Tensor(a!) x) -> ()", &mg::drafter_embed);
  m.def("swiglu_bf16(Tensor gu, Tensor(a!) m) -> ()", &mg::swiglu_bf16);
  m.def("topk_rows(Tensor logits, int k, Tensor(a!) vals, Tensor(b!) ids, Tensor(c!)? scratch=None) -> ()",
        &mg::topk_rows);
  m.def("codebook_scores(Tensor u, Tensor g, Tensor pred_cb, Tensor succ_cb, Tensor pred_ids, Tensor cand_ids, "
        "Tensor(a!) S, Tensor? x0=None) -> ()", &mg::codebook_scores);
  m.def("drafter_walk(Tensor S, Tensor cand, Tensor seed, Tensor step, Tensor temp, Tensor(a!) ids, Tensor(b!) conf, "
        "Tensor(c!)? Z) -> ()", &mg::drafter_walk);
  m.def("drafter_resnorm(Tensor x, Tensor(a!) res, Tensor gain, float eps, int first, Tensor(b!) h, Tensor(c!)? hf) -> ()",
        &mg::drafter_resnorm);
  m.def("drafter_qkv_post(Tensor qkv, Tensor qn, Tensor kn, float eps, Tensor inv, Tensor pos, int nq, int nkv, "
        "Tensor(a!) qa, Tensor(b!) ka, Tensor(c!) va) -> ()", &mg::drafter_qkv_post);
  // decode megakernel (ops_mega.cu, MG_MEGA): records (CPU rec tensor, each op's own arguments) + the step
  m.def("mega_rec_gemm_w4a16(Tensor(z!) rec, int i, Tensor w, Tensor ws, Tensor x, float ws2, float softcap, int epi, "
        "Tensor? bias, Tensor out, int variant) -> ()", &mg::mega_rec_gemm_w4a16);
  m.def("mega_rec_gemm_w4a4(Tensor(z!) rec, int i, Tensor w, Tensor ws, Tensor a, Tensor a_s, Tensor gs, float ws2, "
        "int epi, Tensor out, Tensor? amax, int variant) -> ()", &mg::mega_rec_gemm_w4a4);
  m.def("mega_rec_qkvg_post(Tensor(z!) rec, int i, Tensor acc, int nh, int nkv, float qk_scale, float eps, Tensor? inv, "
        "Tensor pos, Tensor? row_slot, Tensor? row_flags, Tensor q, Tensor gate, Tensor? ring, int layer, Tensor? pk, "
        "Tensor? pks, Tensor? pv, Tensor? pvs, Tensor? tbl, int glayer, Tensor? k_out, Tensor? v_out, Tensor? k_scr, "
        "Tensor? v_scr, Tensor? kq, Tensor? kqs, Tensor? vq, Tensor? vqs) -> ()", &mg::mega_rec_qkvg_post);
  m.def("mega_rec_attention(Tensor(z!) rec, int i, int part, Tensor q, Tensor? gate, Tensor out, Tensor? pos, "
        "Tensor? row_slot, Tensor cta, int nkv, float scale, int window, int G, int kind, Tensor? pk, Tensor? pks, "
        "Tensor? pv, Tensor? pvs, Tensor? tbl, int glayer, Tensor? ring, int layer, Tensor? k_scr, Tensor? v_scr, "
        "Tensor? kg, Tensor? vg, Tensor? idx, Tensor? part_o, Tensor? part_ml, Tensor? row_cta, Tensor? row_ws, "
        "int coop2_from, Tensor? tmask=None, Tensor? kvs=None) -> ()", &mg::mega_rec_attention);
  m.def("mega_rec_post_edit_residual(Tensor(z!) rec, int i, Tensor x, Tensor y, Tensor? v, Tensor? cparts, float s, "
        "Tensor gain, float eps, Tensor? z, int next, Tensor? gain2, float eps2, Tensor? h, Tensor? codes, "
        "Tensor? scales, Tensor? gs) -> ()", &mg::mega_rec_post_edit_residual);
  m.def("mega_rec_down_act_quant(Tensor(z!) rec, int i, Tensor m, Tensor amax, Tensor codes, Tensor scales, "
        "Tensor gs) -> ()", &mg::mega_rec_down_act_quant);
  m.def("mega_rec_head_norm_rope(Tensor(z!) rec, int i, Tensor x, Tensor? w, float eps, Tensor? inv, Tensor pos, "
        "Tensor? out, Tensor? out_f, Tensor? ring, int layer, int kv, Tensor? row_slot) -> ()",
        &mg::mega_rec_head_norm_rope);
  m.def("mega_step(Tensor tab, Tensor rec, Tensor rec_host, Tensor(a!) ws, int n, int nctas, int zero_bytes, "
        "int l2ahead, Tensor? trace=None, Tensor(b!)? prof=None, Tensor? tasks=None) -> ()",
        &mg::mega_step);
}
