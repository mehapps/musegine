// Host side of the decode megakernel (mega.cuh, ARCHITECTURE §6 "decode megakernel"). mega.py records a decode
// bucket's op calls (model.Cuda._run through a recording ops object), turns them into an instruction table, and
// calls one mega_rec_<op> per instruction with that op's own arguments: each builds the record the op's launcher
// would have passed its kernel (same checks / fields), into a CPU byte tensor that mega.py copies to the device once.
// mega_step zeroes the counters (+ the SwiGLU amax partials) and launches the kernel cooperatively (all CTAs resident:
// they wait on each other), on the current stream, so a CUDA graph captures it.
#include <algorithm>
#include <cstring>

#include "mega.cuh"
#include "ops.h"

namespace mg {

QkvgArgs qkvg_args(const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale, double eps, const OptT& inv,
                   const Tensor& pos, const OptT& row_slot, const OptT& row_flags, const Tensor& q, const Tensor& gate,
                   const OptT& ring, int64_t layer, const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs,
                   const OptT& tbl, int64_t glayer, const OptT& k_out, const OptT& v_out, const OptT& k_scr,
                   const OptT& v_scr, const OptT& kq, const OptT& kqs, const OptT& vq, const OptT& vqs);  // ops_glue.cu

namespace {

MegaRec* rec_at(const Tensor& rec, int64_t idx, int kind) {
  TORCH_CHECK(rec.device().is_cpu() && rec.scalar_type() == at::kByte && rec.is_contiguous() && rec.dim() == 2 &&
                  rec.size(1) == MEGA_REC, "mega: rec is a CPU uint8 [n, ", MEGA_REC, "] tensor");
  TORCH_CHECK(idx >= 0 && idx < rec.size(0), "mega: record index out of range");
  auto* r = reinterpret_cast<MegaRec*>(rec.data_ptr<uint8_t>() + idx * MEGA_REC);
  std::memset(static_cast<void*>(r), 0, MEGA_REC);
  r->kind = kind;
  return r;
}

// ops_glue.cu norm_out_args (anonymous there), restated
NormOut norm_out_of(int64_t mode, const OptT& h, const OptT& codes, const OptT& scales, const OptT& gs, int64_t T,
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
    o.qblk = env_int("MG_GLUE_QBLK", 1) && reinterpret_cast<uintptr_t>(o.codes) % 8 == 0;
  }
  return o;
}

void check_x16(const Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "mega: ", what, " must be a contiguous 16-byte aligned CUDA tensor");
}

}  // namespace

void mega_rec_gemm_w4a16(const Tensor& rec, int64_t idx, const Tensor& w, const Tensor& ws, const Tensor& x, double ws2,
                         double softcap, int64_t epi, const OptT& bias, const Tensor& out, int64_t variant) {
  (void)variant;
  check_x16(w, "w"); check_x16(ws, "ws"); check_x16(x, "x"); MG_CHECK_CUDA(out);
  MG_CHECK_DT(x, at::kBFloat16);
  const int T = int(x.size(0)), K = int(x.size(1));
  TORCH_CHECK(T == 1 && K % (64 * MEGA_CH_STEPS) == 0, "mega gemm_w4a16: one row, K % 512");
  const int N = int(ws.numel() * 16 / K);
  TORCH_CHECK(N % 16 == 0 && w.numel() == int64_t(N) * K / 2 && out.numel() == N, "mega gemm_w4a16: shapes");
  TORCH_CHECK((epi == EPI_PLAIN || epi == EPI_SOFTCAP) && !bias.has_value(), "mega gemm_w4a16: epi PLAIN | SOFTCAP");
  MegaRec* r = rec_at(rec, idx, MK_GEMV_A16);
  r->g.w = ptr<const uint8_t>(w); r->g.ws = ptr<const uint8_t>(ws); r->g.a = x.data_ptr(); r->g.out = out.data_ptr();
  r->g.N = N; r->g.K = K; r->g.epi = int(epi); r->g.ws2 = float(ws2); r->g.softcap = float(softcap);
}

void mega_rec_gemm_w4a4(const Tensor& rec, int64_t idx, const Tensor& w, const Tensor& ws, const Tensor& a,
                        const Tensor& as, const Tensor& gs, double ws2, int64_t epi, const Tensor& out,
                        const OptT& amax, int64_t variant) {
  (void)variant;
  check_x16(w, "w"); check_x16(ws, "ws"); check_x16(a, "a"); check_x16(as, "a_s"); MG_CHECK_CUDA(gs); MG_CHECK_CUDA(out);
  const int T = int(a.size(0)), K = int(a.size(1)) * 2;
  TORCH_CHECK(T == 1 && K % (64 * MEGA_CH_STEPS) == 0 && as.numel() == K / 16 && gs.numel() == 1,
              "mega gemm_w4a4: one row, K % 512");
  const int N = int(ws.numel() * 16 / K);
  TORCH_CHECK(N % 256 == 0 && w.numel() == int64_t(N) * K / 2, "mega gemm_w4a4: shapes");
  MegaRec* r = rec_at(rec, idx, MK_GEMV_A4);
  if (epi == EPI_SWIGLU) {
    TORCH_CHECK(amax.has_value() && amax->is_cuda() && amax->numel() == N / 2 / PART && out.numel() == N / 2,
                "mega gemm_w4a4: SwiGLU m [1, N/2], amax [1, N/256]");
    r->g.amax = optr<float>(amax);
  } else {
    TORCH_CHECK(epi == EPI_PLAIN && out.numel() == N, "mega gemm_w4a4: epi PLAIN | SWIGLU");
  }
  r->g.w = ptr<const uint8_t>(w); r->g.ws = ptr<const uint8_t>(ws); r->g.a = a.data_ptr();
  r->g.as = ptr<const uint8_t>(as); r->g.gs = ptr<const float>(gs); r->g.out = out.data_ptr();
  r->g.N = N; r->g.K = K; r->g.epi = int(epi); r->g.ws2 = float(ws2);
}

void mega_rec_qkvg_post(const Tensor& rec, int64_t idx, const Tensor& acc, int64_t nh, int64_t nkv, double qk_scale,
                        double eps, const OptT& inv, const Tensor& pos, const OptT& row_slot, const OptT& row_flags,
                        const Tensor& q, const Tensor& gate, const OptT& ring, int64_t layer, const OptT& pk,
                        const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer,
                        const OptT& k_out, const OptT& v_out, const OptT& k_scr, const OptT& v_scr, const OptT& kq,
                        const OptT& kqs, const OptT& vq, const OptT& vqs) {
  const QkvgArgs p = qkvg_args(acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate, ring, layer, pk,
                               pks, pv, pvs, tbl, glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs);
  TORCH_CHECK(p.T == 1 && p.row_flags != nullptr && p.k_scr == nullptr, "mega qkvg_post: one decode row");
  MegaRec* r = rec_at(rec, idx, MK_QPOST);
  r->q = p;
  r->q.early = 0;
}

void mega_rec_attention(const Tensor& rec, int64_t idx, int64_t part, const Tensor& q, const OptT& gate,
                        const Tensor& out, const OptT& pos, const OptT& row_slot, const Tensor& cta, int64_t nkv,
                        double scale, int64_t window, int64_t G, int64_t kind, const OptT& pk, const OptT& pks,
                        const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer, const OptT& ring,
                        int64_t layer, const OptT& k_scr, const OptT& v_scr, const OptT& kg, const OptT& vg,
                        const OptT& idx_, const OptT& part_o, const OptT& part_ml, const OptT& row_cta,
                        const OptT& row_ws, int64_t coop2_from, const OptT& tmask, const OptT& kvs) {
  (void)kg; (void)vg; (void)idx_; (void)coop2_from;
  MG_CHECK_CUDA(q); MG_CHECK_CUDA(out); MG_CHECK_CUDA(cta);
  MG_CHECK_DT(q, at::kBFloat16);
  MG_CHECK_DT(cta, at::kInt);
  const int nh = int(q.size(1)), D = int(q.size(2)), T = int(q.size(0)), ncta = int(cta.size(0));
  // the launcher's decode path for W = 1 rows (ops_attn.cu run_attn: coop3 for pages, coop for the ring, then the
  // combine kernel); anything else stays on the graph path
  TORCH_CHECK(D == 128 && nh == 16 * nkv && T == ncta && T >= 1 && (kind == 0 || kind == 1) && part_o.has_value() &&
                  part_ml.has_value() && row_cta.has_value() && pos.has_value() && row_slot.has_value() &&
                  !k_scr.has_value() && !v_scr.has_value() && !tmask.has_value() && !row_ws.has_value() &&
                  !kvs.has_value() && env_int("MG_ATTN_COOP", 4) == 4,
              "mega attention: decode rows of one CTA each on the coop kernels (MG_ATTN_COOP=4)");
  TORCH_CHECK(part_o->dim() == 4 && part_o->size(0) == T && part_o->size(1) == nh && part_o->size(3) == D,
              "mega attention: part_o [T, nh, J, D]");
  AttnArgs p{};
  p.q = ptr<const __nv_bfloat16>(q); p.gate = optr<const __nv_bfloat16>(gate); p.out = ptr<__nv_bfloat16>(out);
  p.nh = nh; p.nkv = int(nkv); p.scale = float(scale); p.window = int(window); p.G = int(G);
  p.pos = optr<const int32_t>(pos); p.row_slot = optr<const int32_t>(row_slot);
  p.cta = reinterpret_cast<const int4*>(cta.data_ptr());
  p.part_o = optr<float>(part_o); p.part_ml = optr<float>(part_ml); p.J = int(part_o->size(2));
  if (kind == 0) {
    TORCH_CHECK(pk.has_value() && pks.has_value() && pv.has_value() && pvs.has_value() && tbl.has_value(), "pages");
    p.pk = optr<const uint8_t>(pk); p.pks = optr<const uint8_t>(pks); p.pv = optr<const uint8_t>(pv);
    p.pvs = optr<const uint8_t>(pvs); p.tbl = optr<const int32_t>(tbl); p.tbl_stride = int(tbl->size(1));
    p.lmaj = pk->dim() == 5;
    TORCH_CHECK(!p.lmaj || pk->size(2) == PAGE, "mega attention: layer-major pool [pages, G, 256, nkv, 64]");
    p.Gl = int(p.lmaj ? pk->size(1) : pk->size(pk->dim() - 3)); p.glayer = int(glayer);
    TORCH_CHECK(ncta <= C3_MAXR && p.G <= C3_SLOTS && int64_t(p.G) * SPLIT / PAGE + 1 <= COOP_PGMAX,
                "mega attention: coop3 limits");
    p.ncta = ncta;  // (coop3: the rows of the call)
  } else {
    TORCH_CHECK(ring.has_value() && ring->dim() == 6, "mega attention: ring [S, R, SW, 2, nkv, 128]");
    p.ring = optr<const __nv_bfloat16>(ring); p.R = int(ring->size(1)); p.SW = int(ring->size(2)); p.layer = int(layer);
  }
  MegaRec* r = rec_at(rec, idx, part == 0 ? (kind == 0 ? MK_ATTN_C3 : MK_ATTN_RING) : MK_COMB);
  r->at.a = p;  // (early, csel, vsel, fcomb, block = 0)
  r->at.row_cta = optr<const int32_t>(row_cta);
}

void mega_rec_post_edit_residual(const Tensor& rec, int64_t idx, const Tensor& x, const Tensor& y, const OptT& v,
                                 const OptT& cparts, double s, const Tensor& gain, double eps, const OptT& z,
                                 int64_t next, const OptT& gain2, double eps2, const OptT& h, const OptT& codes,
                                 const OptT& scales, const OptT& gs) {
  MG_CHECK_CUDA(x); MG_CHECK_CUDA(y); MG_CHECK_CUDA(gain);
  MG_CHECK_DT(x, at::kFloat);
  MG_CHECK_DT(y, at::kFloat);
  const int T = int(x.size(0)), H = int(x.size(1));
  TORCH_CHECK(T == 1 && H == 6656 && y.sizes() == x.sizes() && gain.numel() == H && (next == 1 || next == 2) &&
                  gain2.has_value() && gain2->numel() == H, "mega post_edit_residual: one 6656-wide row, next 1 | 2");
  PostArgs p{};
  p.x = ptr<float>(x); p.y = ptr<const float>(y); p.v = optr<const float>(v); p.cparts = optr<const float>(cparts);
  p.s = float(s); p.gain = ptr<const float>(gain); p.eps = float(eps); p.z = optr<float>(z);
  if (cparts.has_value()) TORCH_CHECK(cparts->numel() == int64_t(T) * (H / PART), "post_edit_residual: cparts [T, H/128]");
  p.gain2 = optr<const float>(gain2);
  p.eps2 = float(eps2);
  p.next = norm_out_of(next, h, codes, scales, gs, T, H);
  MegaRec* r = rec_at(rec, idx, MK_POST);
  r->po = p;
  r->next = int(next);
}

void mega_rec_down_act_quant(const Tensor& rec, int64_t idx, const Tensor& m, const Tensor& amax, const Tensor& codes,
                             const Tensor& scales, const Tensor& gs) {
  MG_CHECK_CUDA(m); MG_CHECK_CUDA(amax); MG_CHECK_CUDA(codes); MG_CHECK_CUDA(scales); MG_CHECK_CUDA(gs);
  MG_CHECK_DT(m, at::kBFloat16);
  const int T = int(m.size(0)), F = int(m.size(1));
  TORCH_CHECK(T == 1 && F % PART == 0 && amax.numel() == F / PART && codes.numel() == F / 2 && scales.numel() == F / 16 &&
                  gs.numel() == 1 && reinterpret_cast<uintptr_t>(codes.data_ptr()) % 8 == 0, "mega down_act_quant: shapes");
  MegaRec* r = rec_at(rec, idx, MK_DAQ);
  r->dq.m = ptr<const __nv_bfloat16>(m); r->dq.amax = ptr<const float>(amax); r->dq.F = F;
  r->dq.codes = ptr<uint8_t>(codes); r->dq.scales = ptr<uint8_t>(scales); r->dq.gs = ptr<float>(gs);
}

void mega_rec_head_norm_rope(const Tensor& rec, int64_t idx, const Tensor& x, const OptT& w, double eps, const OptT& inv,
                             const Tensor& pos, const OptT& out, const OptT& out_f, const OptT& ring, int64_t layer,
                             int64_t kv, const OptT& row_slot) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(2) == 128 && x.stride(2) == 1 && x.stride(1) == 128,
              "head_norm_rope: x [T, heads, 128] (rows may be strided)");
  MG_CHECK_DT(x, at::kFloat);
  MegaRec* r = rec_at(rec, idx, MK_TAP);
  HeadArgs& p = r->hd;  // (ops_drafter.cu head_norm_rope, restated)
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
}

// tab int32 [n, MF_NF] and rec uint8 [n, MEGA_REC] on the device; ws int32 whose first zero_bytes are zeroed first
// (the n counters, then the per-layer SwiGLU amax partials mega.py points the gate|up records at)
// rec_host: the same records on the host; the attention ones (in table order) also go into the kernel parameters
void mega_step(const Tensor& tab, const Tensor& rec, const Tensor& rec_host, const Tensor& ws, int64_t n, int64_t nctas,
               int64_t zero_bytes, int64_t l2ahead, const OptT& trace, const OptT& prof, const OptT& tasks) {
  MG_CHECK_CUDA(tab); MG_CHECK_CUDA(rec); MG_CHECK_CUDA(ws);
  TORCH_CHECK(rec_host.device().is_cpu() && rec_host.numel() == rec.numel() && rec_host.is_contiguous(),
              "mega_step: rec_host = the records on the host");
  MG_CHECK_DT(tab, at::kInt);
  TORCH_CHECK(tab.numel() >= n * MF_NF && rec.numel() >= n * MEGA_REC && ws.numel() * 4 >= zero_bytes &&
                  zero_bytes >= n * 4 && n >= 1, "mega_step: table / records / workspace sizes");
  static const int sms = [] {
    int dev = 0, s = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s;
  }();
  TORCH_CHECK(nctas >= 1 && nctas <= sms, "mega_step: one CTA per SM at most (", sms, " SMs)");
  MG_ALLOW_SMEM(mega_kernel, MEGA_DYN);
  MG_PREFER_SMEM(mega_kernel);
  static const int occ = [] {
    int o = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, mega_kernel, MEGA_THREADS, MEGA_DYN));
    return o;
  }();
  TORCH_CHECK(occ >= 1, "mega_step: the kernel does not fit an SM");
  static const bool smem_ok = [] {  // static + dynamic shared memory within the device's opt-in limit
    int dev = 0, optin = 0;
    cudaFuncAttributes fa{};
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, mega_kernel));
    return int(fa.sharedSizeBytes) + MEGA_DYN <= optin && fa.localSizeBytes == 0 && fa.numRegs <= 255;
  }();
  TORCH_CHECK(smem_ok, "mega_step: shared memory / local memory / registers out of the kernel's limits");
  auto st = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(ws.data_ptr(), 0, size_t(zero_bytes), st));
  static MegaParams P;  // (32 KB: not on the stack; the launch copies it)
  std::memset(static_cast<void*>(&P), 0, sizeof(P));
  P.tab = ptr<const int32_t>(tab);
  P.rec = ptr<const uint8_t>(rec);
  P.cnt = ptr<int>(ws);
  P.n = int(n);
  P.l2ahead = int(std::max<int64_t>(l2ahead, 0));
  P.hang = (long long)(std::max(env_int("MG_MEGA_HANG_S", 8), 1)) * 2'000'000'000ll;  // (~2 GHz of SM clocks)
  P.trace = nullptr;
  P.prof = nullptr;
  TORCH_CHECK(tasks.has_value() && tasks->is_cuda() && tasks->scalar_type() == at::kShort && tasks->is_contiguous() &&
                  tasks->numel() == int64_t(nctas) * (1 + MEGA_TMAX), "mega_step: tasks int16 [nctas, 1 + ", MEGA_TMAX, "]");
  P.tasks = ptr<const int16_t>(*tasks);
  if (prof.has_value()) {  // MG_MEGA_PROF: device int64 [nctas, MEGA_NPROF]
    MG_CHECK_CUDA((*prof));
    TORCH_CHECK(prof->scalar_type() == at::kLong && prof->numel() >= int64_t(nctas) * MEGA_NPROF,
                "mega_step: prof is a CUDA int64 [nctas, ", MEGA_NPROF, "] tensor");
    P.prof = optr<long long>(prof);
  }
  if (trace.has_value()) {  // MG_MEGA_TRACE: pinned host int32 [>= 4 nctas], read by the host after a fault
    TORCH_CHECK(trace->device().is_cpu() && trace->is_pinned() && trace->scalar_type() == at::kInt &&
                    trace->numel() >= 4 * nctas, "mega_step: trace is a pinned CPU int32 [4 nctas] tensor");
    void* d = nullptr;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&d, trace->data_ptr(), 0));
    P.trace = static_cast<volatile int*>(d);
  }
  int na = 0;
  for (int64_t i = 0; i < n; ++i) {
    const auto* r = reinterpret_cast<const MegaRec*>(rec_host.data_ptr<uint8_t>() + i * MEGA_REC);
    if (r->kind == MK_ATTN_RING || r->kind == MK_ATTN_C3) {
      TORCH_CHECK(na < MEGA_PATTN, "mega_step: more than ", MEGA_PATTN, " attention instructions");
      P.attn[na++] = r->at.a;
    }
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(nctas));
  cfg.blockDim = dim3(MEGA_THREADS);
  cfg.dynamicSmemBytes = MEGA_DYN;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;  // every CTA resident: they wait on each other's counters
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mega_kernel, P));
}

}  // namespace mg
