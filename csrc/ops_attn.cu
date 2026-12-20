// Launchers for #3 / #4 / #8 / ViT attention and the decode combine.
#include "attn.cuh"
#include "ops.h"
#include "smem.h"

namespace mg {

namespace {
template <int D, int QM, int KS, int HPG>
void run_attn(AttnArgs p, int ncta, int heads_y, int jz, const int32_t* row_cta, int T, int nh, int64_t c2from = 0) {
  const bool direct = p.part_o == nullptr;
  constexpr bool CAN_COOP = D == 128 && QM == QM_GQA && HPG == 16 && KS != KS_GATHER;
  if constexpr (CAN_COOP) {
    // perf round 2: direct mode (prefill chunks, eager rows) on 8-warp CTAs with the row states in row_ws (same
    // outputs); MG_ATTN_PREFILL_V2=0 (or no row_ws) keeps attn_kernel
    if (direct && p.row_ws != nullptr && !p.block && env_int("MG_ATTN_PREFILL_V2", 1)) {
      MG_ALLOW_SMEM(attn_prefill_kernel<KS>, PfSmem<128>::BYTES);
      launch(attn_prefill_kernel<KS>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), PfSmem<128>::BYTES, p);
      return;
    }
    // perf round 1: decode CTAs of one row each (W = 1 buckets) take the cooperative kernel (same partials);
    // perf round 2: the NVFP4-page variant at two CTAs per SM (coop2). perf round 3: MG_ATTN_COOP=3 (default) picks
    // per row on the device: rows with context (keys) >= c2from run coop2, the others coop (c2from comes from
    // data/attn_variants.json per bucket, so a captured graph stays right for every context it replays). The
    // partials are equal bit for bit, so the split never changes results. 2: coop2 only, 1: coop only, 0 attn_kernel
    const int coop = env_int("MG_ATTN_COOP", 3);
    if (!direct && T == ncta && p.k_scr == nullptr && !p.block && coop) {
      constexpr int KS2 = KS == KS_PAGES ? KS_PAGES : KS_RING;
      TORCH_CHECK(int64_t(p.G) * SPLIT / PAGE + 1 <= COOP_PGMAX, "attention coop: key group spans too many pages");
      // no row of this call reaches c2from (J groups bound its keys): coop alone; c2from <= 1: coop2 alone
      const int64_t cmax = int64_t(p.J) * p.G * SPLIT;
      const bool run2 = KS2 == KS_PAGES && (coop == 2 || (coop >= 3 && c2from <= cmax));
      const bool run1 = KS2 != KS_PAGES || coop == 1 || (coop >= 3 && c2from > 1);
      if (run1) {
        AttnArgs p1 = p;
        p1.csel = run2 ? int(c2from) : 0;  // (c2from <= cmax < 2^31 when both run)
        MG_ALLOW_SMEM(attn_coop_kernel<KS2>, CoopSmem<KS2>::BYTES);
        launch(attn_coop_kernel<KS2>, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), CoopSmem<KS2>::BYTES, p1);
      }
      if constexpr (KS2 == KS_PAGES) {
        if (run2) {
          AttnArgs p2 = p;
          p2.csel = run1 ? -int(c2from) : 0;
          MG_ALLOW_SMEM(attn_coop2_kernel, Coop2Smem::BYTES);
          MG_PREFER_SMEM(attn_coop2_kernel);
          launch(attn_coop2_kernel, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), Coop2Smem::BYTES, p2);
        }
      }
      launch(attn_combine_kernel<D>, dim3(T, nh), dim3(D), 0, p, row_cta);
      return;
    }
  }
  const int sm = attn_smem(D, direct || KS == KS_RING);  // (decode on the ring: second K / V buffer)
  MG_ALLOW_SMEM((attn_kernel<D, QM, KS, HPG>), attn_smem(D, true));
  launch(attn_kernel<D, QM, KS, HPG>, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), sm, p);
  if (!direct) launch(attn_combine_kernel<D>, dim3(T, nh), dim3(D), 0, p, row_cta);
}
}  // namespace

// kind 0: global (NVFP4 pages, head_dim 128, GQA rows), 1: sliding (bf16 ring [+ prefill scratch]), 2: ViT (bf16
// gathered rows, head_dim 96, bidirectional), 3: DFlash-2 drafter (ring + block scratch, 4 q heads per kv head,
// block rows visible to every row). cta int32 [ncta, 4] = (row begin, row end, seq / set begin, end).
// part_o / part_ml given: decode mode (one CTA per key group, slot = blockIdx.z < J) + the combine kernel.
// coop2_from (perf round 3, kind 0 decode rows of W = 1 buckets): rows with >= this many keys run coop2.
// row_ws (perf round 2, direct mode, kinds 0 / 1): fp32 scratch >= T nh (D + 2) floats for the 8-warp prefill
// kernel's row states (model.py passes the dead q|k|v|gate GEMM output); None keeps attn_kernel.
void attention(const Tensor& q, const OptT& gate, const Tensor& out, const OptT& pos, const OptT& row_slot,
               const Tensor& cta, int64_t nkv, double scale, int64_t window, int64_t G, int64_t kind,
               const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer,
               const OptT& ring, int64_t layer, const OptT& k_scr, const OptT& v_scr, const OptT& kg,
               const OptT& vg, const OptT& idx, const OptT& part_o, const OptT& part_ml, const OptT& row_cta,
               const OptT& row_ws, int64_t coop2_from) {
  MG_CHECK_CUDA(q); MG_CHECK_CUDA(out); MG_CHECK_CUDA(cta);
  MG_CHECK_DT(q, at::kBFloat16);
  MG_CHECK_DT(out, at::kBFloat16);
  MG_CHECK_DT(cta, at::kInt);
  TORCH_CHECK(cta.dim() == 2 && cta.size(1) == 4, "attention: cta [ncta, 4]");
  const int nh = int(q.size(1)), D = int(q.size(2)), T = int(q.size(0)), ncta = int(cta.size(0));
  AttnArgs p{};
  p.q = ptr<const __nv_bfloat16>(q); p.gate = optr<const __nv_bfloat16>(gate); p.out = ptr<__nv_bfloat16>(out);
  p.nh = nh; p.nkv = int(nkv); p.scale = float(scale); p.window = int(window); p.G = int(G);
  p.pos = optr<const int32_t>(pos); p.row_slot = optr<const int32_t>(row_slot);
  p.cta = reinterpret_cast<const int4*>(cta.data_ptr());
  // (coop kernels and combine only) MG_PDL_EARLY: 1 (default) right after the PDL wait, 2 before it (perf round 2,
  // measured no gain: round 3 restored 1), 0 at the end
  p.early = env_int("MG_ATTN_COOP", 3) ? std::min(std::max(env_int("MG_PDL_EARLY", 1), 0), 2) : 0;
  if (row_ws.has_value()) {
    MG_CHECK_CUDA((*row_ws));
    MG_CHECK_DT((*row_ws), at::kFloat);
    TORCH_CHECK(!part_o.has_value() && (kind == 0 || kind == 1) && row_ws->numel() >= int64_t(T) * nh * (D + 2),
                "attention: row_ws is direct-mode scratch (global / sliding), >= T nh (D + 2) floats");
    p.row_ws = optr<float>(row_ws);
  }
  int jz = 1;
  if (part_o.has_value()) {
    TORCH_CHECK(part_ml.has_value() && row_cta.has_value() && kind != 2, "attention: decode mode needs part_ml, row_cta");
    TORCH_CHECK(part_o->dim() == 4 && part_o->size(0) == T && part_o->size(1) == nh && part_o->size(3) == D,
                "attention: part_o [T, nh, J, D]");
    p.part_o = optr<float>(part_o); p.part_ml = optr<float>(part_ml); p.J = int(part_o->size(2)); jz = p.J;
  }
  if (kind == 0) {
    TORCH_CHECK(D == 128 && nh == 16 * nkv && pos.has_value() && row_slot.has_value(), "attention global: shapes");
    TORCH_CHECK(pk.has_value() && pks.has_value() && pv.has_value() && pvs.has_value() && tbl.has_value(), "pages");
    p.pk = optr<const uint8_t>(pk); p.pks = optr<const uint8_t>(pks); p.pv = optr<const uint8_t>(pv);
    p.pvs = optr<const uint8_t>(pvs); p.tbl = optr<const int32_t>(tbl); p.tbl_stride = int(tbl->size(1));
    p.Gl = int(pk->size(pk->dim() - 3)); p.glayer = int(glayer);
    run_attn<128, QM_GQA, KS_PAGES, 16>(p, ncta, int(nkv), jz, optr<const int32_t>(row_cta), T, nh,
                                         std::max<int64_t>(coop2_from, 0));
  } else if (kind == 1 || kind == 3) {
    TORCH_CHECK(D == 128 && (nh == 16 * nkv || nh == 4 * nkv) && pos.has_value() && row_slot.has_value() &&
                ring.has_value(), "attention sliding / drafter: shapes (16 or 4 q heads per kv head)");
    p.ring = optr<const __nv_bfloat16>(ring); p.R = int(ring->size(1)); p.SW = int(ring->size(2)); p.layer = int(layer);
    p.k_scr = optr<const __nv_bfloat16>(k_scr); p.v_scr = optr<const __nv_bfloat16>(v_scr);
    p.block = kind == 3 ? 1 : 0;
    if (nh == 16 * nkv) run_attn<128, QM_GQA, KS_RING, 16>(p, ncta, int(nkv), jz, optr<const int32_t>(row_cta), T, nh);
    else run_attn<128, QM_GQA, KS_RING, 4>(p, ncta, int(nkv), jz, optr<const int32_t>(row_cta), T, nh);
  } else {
    TORCH_CHECK(D == 96 && kg.has_value() && vg.has_value() && idx.has_value(), "attention ViT: shapes");
    p.nkv = nh;
    p.kg = optr<const __nv_bfloat16>(kg); p.vg = optr<const __nv_bfloat16>(vg); p.idx = optr<const int32_t>(idx);
    run_attn<96, QM_TOK, KS_GATHER, 1>(p, ncta, nh, 1, nullptr, T, nh);
  }
}

}  // namespace mg
