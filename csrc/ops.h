// Host side of the extension: launch helper (PDL through cudaLaunchKernelEx on the current stream), argument
// checks, and the op declarations registered in reg.cpp. Ops never allocate: every output and workspace is passed in.
#pragma once
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdlib>
#include <optional>

namespace mg {

using at::Tensor;
using OptT = std::optional<at::Tensor>;

inline bool pdl_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MG_PDL");
    return !(e && e[0] == '0');
  }();
  return on;
}

// perf round 1 rollback switches: read at every launch (not cached), so a micro-bench can flip them between calls in
// one process; a CUDA graph keeps the variant it captured. MG_GLUE_V1=1 old glue kernels, MG_ATTN_COOP=0 old decode
// attention, MG_L2_PF_MB=0 no GEMM L2 prefetch, MG_PDL_EARLY=0 late launch_dependents in glue / attention.
// perf round 2: MG_ATTN_PREFILL_V2=0 old direct-mode attention, MG_ATTN_COOP=1 round 1 coop decode attention,
// MG_L2_PF_DEEP_MB (0: the GEMM_PF_DEEP variant bit falls back to MG_L2_PF_MB), MG_PDL_EARLY=2 the coop attention /
// combine release their dependents before their PDL wait instead of after it (1). perf round 3: MG_PDL_EARLY and
// MG_L2_PF_DEEP_MB defaults back to round 1 (1, 0: measured no gain); MG_ATTN_COOP=3 (default) coop / coop2 per row
// by the op's coop2_from, 2 coop2 only, 1 coop only.
// decode r4: MG_GEMM_WS=0 the old W4A16 decode kernel for the GEMM_WS variant bit, MG_PDL_EARLY_COMB=1 the decode
// combine releases o_proj after its PDL wait (default 2: before it).
// fp8 prefill attention (default off, KL-gated): MG_ATTN_FP8=1 the global prefill rows' QK^T and P V in e4m3, 2 P V only.
// cold prefill: MG_ATTN_FP8X (mode 1 with a kvs table) 3 ping-pong (default), 0-17 the variants listed in
// ops_attn.cu run_prefill8x (7 / 8 / 10 / 13 / 16 / 17 their own numerics); MG_KV8_MB its e4m3 K / V scratch (default 64).
inline int env_int(const char* name, int def) {
  const char* e = std::getenv(name);
  return e && *e ? std::atoi(e) : def;
}

template <typename... KArgs, typename... Args>
void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, Args&&... args) {
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl_enabled() ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, std::forward<Args>(args)...));
}

// opt a kernel into > 48 KB of dynamic shared memory, once per call site (and per enclosing template instance)
#define MG_ALLOW_SMEM(kern, bytes)                                                                              \
  do {                                                                                                          \
    static const bool once_ = [] {                                                                              \
      C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kern),                                   \
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (bytes)));               \
      return true;                                                                                              \
    }();                                                                                                        \
    (void)once_;                                                                                                \
  } while (0)

// perf round 2: ask for the largest shared-memory carveout (kernels sized for two CTAs per SM)
#define MG_PREFER_SMEM(kern)                                                                                    \
  do {                                                                                                          \
    static const bool once_ = [] {                                                                              \
      C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kern),                                   \
                                          cudaFuncAttributePreferredSharedMemoryCarveout, 100));                \
      return true;                                                                                              \
    }();                                                                                                        \
    (void)once_;                                                                                                \
  } while (0)

#define MG_CHECK_CUDA(t) TORCH_CHECK((t).is_cuda() && (t).is_contiguous(), #t " must be a contiguous CUDA tensor")
#define MG_CHECK_DT(t, dt) TORCH_CHECK((t).scalar_type() == (dt), #t " has the wrong dtype")

template <typename T>
inline T* ptr(const Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}
template <typename T>
inline T* optr(const OptT& t) {
  return t.has_value() ? reinterpret_cast<T*>(t->data_ptr()) : nullptr;
}

// ---- ops (signatures match the schemas in reg.cpp)
void repack(const Tensor& src, const Tensor& dst, int64_t kind, int64_t K, int64_t map, int64_t half);
void xpf_link(const Tensor& w, const OptT& nw, const OptT& nws, int64_t K, int64_t a4, int64_t mb, int64_t tail,
              int64_t own_mb);  // decode r6 (MG_XPF)
void xpf_clear();
// scale4 (ops_gemm.cu via scale4_ops.cuh): compact block scales for the decode GEMMs (MG_SCALE4)
void scale4_link(const Tensor& w, const Tensor& ws, const OptT& rec, const OptT& base, int64_t a4, int64_t K);
void scale4_clear();
void scale4_check(const Tensor& rec, const Tensor& base, const Tensor& ws, int64_t a4, int64_t K, const Tensor& bad);
void gemm_w4a4(const Tensor& w, const Tensor& ws, const Tensor& a, const Tensor& as, const Tensor& gs, double ws2,
               int64_t epi, const Tensor& out, const OptT& amax, int64_t variant);
void gemm_w4a16(const Tensor& w, const Tensor& ws, const Tensor& x, double ws2, double softcap, int64_t epi,
                const OptT& bias, const Tensor& out, int64_t variant);
void act_quant8(const Tensor& x, const Tensor& x8, const Tensor& gs);
void qkvg_gemm(const Tensor& w, const Tensor& ws, const Tensor& x, double ws2, int64_t variant, const Tensor& acc,
               int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv, const Tensor& pos,
               const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate, const OptT& ring,
               int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl,
               int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr, const OptT& v_scr,
               const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs);
void gemm_w4a16_x8(const Tensor& w, const Tensor& ws, const Tensor& x8, const Tensor& gs, double ws2, int64_t wsh,
                   const Tensor& out);

void embed_rows(const Tensor& ids, const Tensor& codes, const Tensor& scales, double ws2, double eps, const Tensor& x);
void prenorm(const Tensor& x, const Tensor& gain, double eps, int64_t mode, const OptT& h, const OptT& codes,
             const OptT& scales, const OptT& gs);
void post_edit_residual(const Tensor& x, const Tensor& y, const OptT& v, const OptT& cparts, double s,
                        const Tensor& gain, double eps, const OptT& z, int64_t next, const OptT& gain2, double eps2,
                        const OptT& h, const OptT& codes, const OptT& scales, const OptT& gs);
void edit_partials(const Tensor& y, const Tensor& v, const Tensor& parts);
void down_act_quant(const Tensor& m, const Tensor& amax, const Tensor& codes, const Tensor& scales, const Tensor& gs);
void qkvg_post(const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv,
               const Tensor& pos, const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate,
               const OptT& ring, int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs,
               const OptT& tbl, int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr,
               const OptT& v_scr, const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs);
void scratch_to_ring(const Tensor& k_scr, const Tensor& v_scr, const Tensor& pos, const Tensor& row_slot,
                     const Tensor& row_flags, const Tensor& ring, int64_t layer);
void kv_quant_rows(const Tensor& k, const Tensor& v, const Tensor& kc, const Tensor& ks, const Tensor& vc,
                   const Tensor& vs);
void ring_window_copy(const Tensor& ring, const Tensor& win, int64_t P, int64_t dir);

void mma_peak(const Tensor& out, int64_t kind, int64_t iters);
void attn_prof(const Tensor& out, bool reset);
void attention(const Tensor& q, const OptT& gate, const Tensor& out, const OptT& pos, const OptT& row_slot,
               const Tensor& cta, int64_t nkv, double scale, int64_t window, int64_t G, int64_t kind,
               const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer,
               const OptT& ring, int64_t layer, const OptT& k_scr, const OptT& v_scr, const OptT& kg,
               const OptT& vg, const OptT& idx, const OptT& part_o, const OptT& part_ml, const OptT& row_cta,
               const OptT& row_ws, int64_t coop2_from,
               const OptT& tmask, const OptT& kvs);
// sparse global attention (ops_sparse.cu, MG_SPARSE): per-page key summaries; a layer's page selection -> virtual tables
void kv_summary(const Tensor& pk, const Tensor& pks, const Tensor& ids, const Tensor& km);
void sparse_select(const Tensor& q, const Tensor& desc, const Tensor& tbl, const Tensor& km, int64_t glayer,
                   const Tensor& qv, const Tensor& hmax, const Tensor& sc, int64_t inrow);

void sample(const Tensor& logits, const Tensor& temp, const Tensor& top_p, const Tensor& top_k, const Tensor& min_p,
            const Tensor& rep, const Tensor& freq, const Tensor& pres, const Tensor& seed, const Tensor& step,
            const OptT& bias, const OptT& counts, const OptT& seen, const OptT& bits, const OptT& ban,
            const OptT& lp_k, const Tensor& token, const OptT& thr, const OptT& lp_tok, const OptT& lp_ids,
            const OptT& lp_val, const OptT& ws, int64_t mode);

void dequant_mxfp8(const Tensor& w, const Tensor& e8, const Tensor& out);
void dequant_nvfp4(const Tensor& c, const Tensor& s, const Tensor& out);
void vit_gemm(const Tensor& a, const Tensor& b, const OptT& bias, double ws2, int64_t epi, const OptT& out,
              const OptT& out_bf);
void patch_embed(const Tensor& px, const Tensor& w, const Tensor& table, const Tensor& idx, const Tensor& wt,
                 int64_t hw, const Tensor& out);
void layer_norm(const Tensor& x, const Tensor& w, const Tensor& b, double eps, const OptT& out, const OptT& out_bf);
void vit_qkv_post(const Tensor& qkv, const Tensor& cos_t, const Tensor& sin_t, int64_t hw, const Tensor& q,
                  const Tensor& k, const Tensor& v);
void video_pool(const Tensor& x, int64_t t, int64_t h, int64_t w, const Tensor& out);
void pixel_shuffle(const Tensor& x, int64_t t, int64_t h, int64_t w, const Tensor& out);

void drafter_conv(const Tensor& y, const Tensor& delta, const Tensor& base, const OptT& out, const OptT& out_bf);
void head_norm_rope(const Tensor& x, const OptT& w, double eps, const OptT& inv, const Tensor& pos, const OptT& out,
                    const OptT& out_f, const OptT& ring, int64_t layer, int64_t kv, const OptT& row_slot);
void drafter_embed(const Tensor& ids, const Tensor& codes, const Tensor& scales, double ws2, const Tensor& x);
void swiglu_bf16(const Tensor& gu, const Tensor& m);
void topk_rows(const Tensor& logits, int64_t k, const Tensor& vals, const Tensor& ids, const OptT& scratch);
void codebook_scores(const Tensor& u, const Tensor& g, const Tensor& pred_cb, const Tensor& succ_cb,
                     const Tensor& pred_ids, const Tensor& cand_ids, const Tensor& S, const OptT& x0);
// drafter r2 (ARCHITECTURE §8 "drafter r2")
void drafter_walk(const Tensor& S, const Tensor& cand, const Tensor& seed, const Tensor& step, const Tensor& temp,
                  const Tensor& ids, const Tensor& conf, const OptT& Z);
void drafter_resnorm(const Tensor& x, const Tensor& res, const Tensor& gain, double eps, int64_t first, const Tensor& h,
                     const OptT& hf);
void drafter_qkv_post(const Tensor& qkv, const Tensor& qn, const Tensor& kn, double eps, const Tensor& inv,
                      const Tensor& pos, int64_t nq, int64_t nkv, const Tensor& qa, const Tensor& ka, const Tensor& va);

// decode megakernel (ops_mega.cu, MG_MEGA): per-instruction records with each op's own arguments, then the step
void mega_rec_gemm_w4a16(const Tensor& rec, int64_t idx, const Tensor& w, const Tensor& ws, const Tensor& x, double ws2,
                         double softcap, int64_t epi, const OptT& bias, const Tensor& out, int64_t variant);
void mega_rec_gemm_w4a4(const Tensor& rec, int64_t idx, const Tensor& w, const Tensor& ws, const Tensor& a,
                        const Tensor& as, const Tensor& gs, double ws2, int64_t epi, const Tensor& out,
                        const OptT& amax, int64_t variant);
void mega_rec_qkvg_post(const Tensor& rec, int64_t idx, const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale,
                        double eps, const OptT& inv, const Tensor& pos, const OptT& row_slot, const OptT& row_flags,
                        const Tensor& q, const Tensor& gate, const OptT& ring, int64_t layer, const OptT& pk,
                        const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer,
                        const OptT& k_out, const OptT& v_out, const OptT& k_scr, const OptT& v_scr, const OptT& kq,
                        const OptT& kqs, const OptT& vq, const OptT& vqs);
void mega_rec_attention(const Tensor& rec, int64_t idx, int64_t part, const Tensor& q, const OptT& gate,
                        const Tensor& out, const OptT& pos, const OptT& row_slot, const Tensor& cta, int64_t nkv,
                        double scale, int64_t window, int64_t G, int64_t kind, const OptT& pk, const OptT& pks,
                        const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer, const OptT& ring,
                        int64_t layer, const OptT& k_scr, const OptT& v_scr, const OptT& kg, const OptT& vg,
                        const OptT& idx_, const OptT& part_o, const OptT& part_ml, const OptT& row_cta,
                        const OptT& row_ws, int64_t coop2_from, const OptT& tmask, const OptT& kvs);
void mega_rec_post_edit_residual(const Tensor& rec, int64_t idx, const Tensor& x, const Tensor& y, const OptT& v,
                                 const OptT& cparts, double s, const Tensor& gain, double eps, const OptT& z,
                                 int64_t next, const OptT& gain2, double eps2, const OptT& h, const OptT& codes,
                                 const OptT& scales, const OptT& gs);
void mega_rec_down_act_quant(const Tensor& rec, int64_t idx, const Tensor& m, const Tensor& amax, const Tensor& codes,
                             const Tensor& scales, const Tensor& gs);
void mega_rec_head_norm_rope(const Tensor& rec, int64_t idx, const Tensor& x, const OptT& w, double eps, const OptT& inv,
                             const Tensor& pos, const OptT& out, const OptT& out_f, const OptT& ring, int64_t layer,
                             int64_t kv, const OptT& row_slot);
void mega_step(const Tensor& tab, const Tensor& rec, const Tensor& rec_host, const Tensor& ws, int64_t n, int64_t nctas,
               int64_t zero_bytes, int64_t l2ahead, const OptT& trace, const OptT& prof, const OptT& tasks);

}  // namespace mg
