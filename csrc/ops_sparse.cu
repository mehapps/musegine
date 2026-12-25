// Launchers for sparse global attention (sparse.cuh; ARCHITECTURE §6 "sparse global attention").
#include "ops.h"
#include "sparse.cuh"

namespace mg {

// km bf16 [pages, Gl, 2, 2, 128] (0 = min, 1 = max); ids int32 [M, 2] = (page, valid slots); pk / pks the pool's K
// codes / scales (layer-major 5-d or token-major 4-d, as attention takes them). Graph-safe (no host reads).
void kv_summary(const Tensor& pk, const Tensor& pks, const Tensor& ids, const Tensor& km) {
  MG_CHECK_CUDA(pk); MG_CHECK_CUDA(pks); MG_CHECK_CUDA(ids); MG_CHECK_CUDA(km);
  MG_CHECK_DT(ids, at::kInt);
  MG_CHECK_DT(km, at::kBFloat16);
  const bool lm = pk.dim() == 5;
  const int Gl = int(pk.size(1)), nkv = int(pk.size(pk.dim() - 2));
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 2 && pk.size(-1) == 64 && pks.size(-1) == 8 && nkv == 2 &&
                  km.dim() == 5 && km.size(1) == Gl && km.size(2) == nkv && km.size(3) == 2 && km.size(4) == SP_HD,
              "kv_summary: ids [M, 2], pool K [.., 2, 64] / [.., 2, 8], km [pages, Gl, 2, 2, 128]");
  launch(kv_summary_kernel, dim3(unsigned(ids.size(0)), Gl, nkv), dim3(SP_HD), 0, ptr<const uint8_t>(pk),
         ptr<const uint8_t>(pks), ptr<const int32_t>(ids), ptr<__nv_bfloat16>(km), Gl, nkv, int(lm));
}

// One global layer's selection for a descriptor block desc int32 [nu + 1, SD] (sparse.py): pooled queries, two score
// passes over the candidates, the pick that writes each unit's virtual table row into tbl. q bf16 [T, 32, 128];
// qv fp32 [>= slots, 32, 128], hmax int32 [>= slots, 32] (zero before the first call; the pick leaves it zero), sc fp32
// [>= the block's candidates]; <= SP_NCMAX candidates a unit (model.py checks). inrow: every unit is one row with one
// pooled query (decode blocks): no pool launch. Graph-safe: the score kernels read the tile count from desc.
void sparse_select(const Tensor& q, const Tensor& desc, const Tensor& tbl, const Tensor& km, int64_t glayer,
                   const Tensor& qv, const Tensor& hmax, const Tensor& sc, int64_t inrow) {
  MG_CHECK_CUDA(q); MG_CHECK_CUDA(desc); MG_CHECK_CUDA(tbl); MG_CHECK_CUDA(km); MG_CHECK_CUDA(qv);
  MG_CHECK_CUDA(hmax); MG_CHECK_CUDA(sc);
  MG_CHECK_DT(q, at::kBFloat16); MG_CHECK_DT(desc, at::kInt); MG_CHECK_DT(tbl, at::kInt);
  MG_CHECK_DT(km, at::kBFloat16); MG_CHECK_DT(qv, at::kFloat); MG_CHECK_DT(hmax, at::kInt); MG_CHECK_DT(sc, at::kFloat);
  TORCH_CHECK(q.dim() == 3 && q.size(1) == SP_NH && q.size(2) == SP_HD && desc.dim() == 2 && desc.size(1) == SD &&
                  desc.size(0) >= 1 && km.dim() == 5 && km.size(2) == 2 && km.size(3) == 2 && km.size(4) == SP_HD &&
                  tbl.dim() == 2,
              "sparse_select: q [T, 32, 128], desc [nu + 1, 12], km [pages, Gl, 2, 2, 128], tbl [rows, pages]");
  SparseArgs p{};
  p.q = ptr<const __nv_bfloat16>(q);
  p.desc = ptr<const int32_t>(desc);
  p.nu = int(desc.size(0) - 1);
  p.tbl = ptr<int32_t>(tbl);
  p.tbl_stride = int(tbl.size(1));
  p.km = ptr<const __nv_bfloat16>(km);
  p.Gl = int(km.size(1));
  p.gl = int(glayer);
  p.nkv = 2;
  p.qv = ptr<float>(qv);
  p.hmax = reinterpret_cast<unsigned*>(hmax.data_ptr());
  p.sc = ptr<float>(sc);
  p.inrow = int(inrow != 0);
  if (p.nu == 0) return;
  static const int ctas = [] {
    int dev = 0, sms = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return 4 * sms;
  }();
  if (!p.inrow) launch(sparse_pool_kernel, dim3(p.nu, SP_NH, SP_SUBMAX), dim3(SP_HD), 0, p);
  launch(sparse_score_kernel<false>, dim3(ctas), dim3(256), 0, p);
  launch(sparse_score_kernel<true>, dim3(ctas), dim3(256), 0, p);
  launch(sparse_pick_kernel, dim3(p.nu, 2), dim3(1024), 0, p);
}

}  // namespace mg
