// Launchers for #3 / #4 / #8 / ViT attention and the decode combine.
#include <ATen/ops/empty.h>

#include "attn.cuh"
#include "ops.h"
#include "smem.h"

namespace mg {

namespace {
// cold prefill: fp8 prefill attention v2 (MG_ATTN_FP8X 3 = ping-pong warpgroups, attn_prefill8pp_kernel (cold
// prefill r2, default); 4 = + interleaved turns, 5 = + o rescale skip (r3); 6 = bulk-copy loads (r7, same bits);
// 7 = bulk loads + f16-accumulate QK^T + exp2 softmax (r7: its own numerics, kref.attn_prefill_fp8 fast); 8 = as 7
// with QK^T in s8 -> s32 (r7b, kref.attn_prefill_fp8 i8); 9 = 6 + V transposed + lean softmax (r8, == 3 bit for
// bit), 10 = 7 + V transposed (r8, == 7 bit for bit), 11 / 12 = 9 / 10 with each split's fold deferred behind the
// next softmax (r8, == 3 / == 7); 13 = 10 + f16-accumulate P V per sub-chunk (r9, kref fast_pv: own numerics);
// 14 = 10 + the o rescale deferred into the next turn, 15 = 14 + the split fold there too (r10, == 7 bit for bit);
// 16 = 10 + half the softmax exps as an FMA polynomial + conditional o rescale, 17 = 10 + the polynomial only (r12,
// kref fast + poly / cr: own numerics); a fallback, like every variant's, is
// attn_prefill8_kernel's numerics;
// 2 = attn_prefill8x_kernel pipelined, 1 = two stages; 0 = attn_prefill8_kernel). The e4m3 K / V scratch (MG_KV8_MB,
// default 64) comes from the caching allocator; keys go in pieces of P (a multiple of the 4,096-key group) per sequence, each piece = kv8_fill + one
// attention launch, the row states carrying over in row_ws. Same bits as attn_prefill8_kernel<true>, so it falls
// back to that kernel (false) when the scratch can't hold one group per sequence, can't be allocated, or the stream
// is capturing.
// r12 (MG_ATTN_KSPLIT, default 1; 0 = the unsplit launches): with variants 3 / 10 a call whose CTAs fill the GPU
// poorly (a short chunk at long context: an agent turn's suffix, a prompt's tail chunk, 1 CTA per SM) splits each CTA
// row block's key groups over S CTAs (index.h gp_splits / gp_lo): attn_prefill8pp_kernel GP leaves the group states
// in a scratch (MG_KV8_MB too; pieces shrink to what it holds) and attn_gfold8_kernel folds them into row_ws per
// piece; same bits. MG_ATTN_KSPLIT_S forces S (tests).
// 18 = 10 on three warpgroups (cold prefill r13, == 10 bit for bit; 12-row CTAs from model.py, its key-split calls
// run 10's).
bool run_prefill8x(AttnArgs p, int ncta, int heads_y, int T) {
  const int v = env_int("MG_ATTN_FP8X", 3);
  if (v < 1 || v > 18) return false;
  cudaStreamCaptureStatus cap;
  C10_CUDA_CHECK(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(), &cap));
  if (cap != cudaStreamCaptureStatusNone) return false;
  const int64_t GK = int64_t(p.G) * SPLIT, per_key = int64_t(p.kv8_n) * p.nkv * 256;  // K + V bytes per key
  int64_t keys = 0;
  for (int j = 0; j < p.kv8_n; ++j) keys = std::max<int64_t>(keys, p.kv8_keys[j]);
  const int64_t cap_b = int64_t(std::max(env_int("MG_KV8_MB", 64), 0)) << 20;
  int64_t P = std::min((keys + GK - 1) / GK * GK, cap_b / per_key / GK * GK);
  if (P < GK || keys >= (int64_t(1) << 30)) return false;
  const bool prof = env_int("MG_ATTN_PROF", 0) != 0;  // (cold prefill r4: the clock()-instrumented ping-pong, v = 3 / 7 to 15)
  int S = 1;
  // r12b: the group states' scratch cap, MG_KSPLIT_MB (default = MG_KV8_MB): larger lets 512-1,500-row calls split
  const int64_t gcap = int64_t(std::max(env_int("MG_KSPLIT_MB", int(cap_b >> 20)), 0)) << 20;
  if ((v == 3 || v == 10 || v == 16 || v == 18) && !prof && env_int("MG_ATTN_KSPLIT", 1)) {
    static const int slots = [] {
      int dev = 0, sms = 0, occ = 0;
      C10_CUDA_CHECK(cudaGetDevice(&dev));
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
      MG_ALLOW_SMEM(attn_prefill8pp_kernel<88 | 8192>, Pf8xSmem::BYTES);
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_prefill8pp_kernel<88 | 8192>,
                                                                   PF_WARPS * 32, Pf8xSmem::BYTES));
      return std::max(occ, 1) * sms;
    }();
    const int64_t gmax = std::min<int64_t>(P / GK, gcap / (int64_t(T) * p.nkv * GP_STATE * 4));
    const int ng = int((keys + GK - 1) / GK), sf = env_int("MG_ATTN_KSPLIT_S", 0);
    S = sf > 0 ? int(std::min<int64_t>(sf, gmax)) : gp_splits(ncta * heads_y, slots, ng, int(gmax), T, p.nkv);
  }
  at::Tensor gps;
  if (S > 1) {
    try {  // (the cap, as the kv8 scratch: one size for the caching allocator)
      gps = at::empty({gcap}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
      P = std::min(P, gcap / (int64_t(T) * p.nkv * GP_STATE * 4) * GK);
      p.gpart = reinterpret_cast<float*>(gps.data_ptr<uint8_t>());
      p.gp_n = int(P / GK);
      p.gp_s = S;
    } catch (const c10::OutOfMemoryError&) {
      S = 1;
    }
  }
  at::Tensor scr;
  try {
    // (always the cap: one size, so the caching allocator reuses one block; P x per_key <= cap_b. Sizes in 2 MB
    // steps with the context kept ~1 GiB more reserved in the engine windows since v2: cold 2.6 vs fp8 3.54 GiB free)
    scr = at::empty({cap_b}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
  } catch (const c10::OutOfMemoryError&) {
    return false;
  }
  p.kv8 = scr.data_ptr<uint8_t>();
  p.kv8_P = int(P);
  MG_ALLOW_SMEM(attn_prefill8x_kernel<true>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8x_kernel<false>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<0>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<1>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<3>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<4>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<8>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<24>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<28>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<40>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<44>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<200>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<204>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<88>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<92>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<456>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<460>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<344>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<348>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<600>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<604>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<1112>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<1116>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<3160>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<3164>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<8192>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<88 | 8192>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<49240>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<49244>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<49240 | 8192>, Pf8xSmem::BYTES);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<16472>, Pf8xSmem::BYTES);
  // r13 (18): the 12 warps' group states per SM slot in a scratch; %smid indexes it, so one CTA per SM is required
  // (registers give it; checked once). Without either: 10's kernel (same bits, it loops over a 12-row CTA's rows).
  at::Tensor tri;
  bool v18 = v == 18 && S == 1;
  if (v18) {
    static const bool one = [] {
      int occ = 0;
      MG_ALLOW_SMEM(attn_prefill8pp_kernel<88 | 65536>, Pf8xSmem::TRI_BYTES);
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_prefill8pp_kernel<88 | 65536>, 12 * 32,
                                                                   Pf8xSmem::TRI_BYTES));
      return occ == 1;
    }();
    v18 = one;
    if (v18) {
      try {
        tri = at::empty({int64_t(TRI_SLOTS) * 12 * GP_STATE}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
        p.gpart = tri.data_ptr<float>();
      } catch (const c10::OutOfMemoryError&) {
        v18 = false;
      }
    }
  }
  for (int64_t k0 = 0; k0 < keys; k0 += P) {
    p.kv8_k0 = int(k0);
    const dim3 fg(unsigned((std::min(P, keys - k0) + ATT_KC - 1) / ATT_KC), p.kv8_n, p.nkv);
    if (v == 10 || v >= 12) launch(kv8_fill_kernel<true, 1, true>, fg, dim3(256), 0, p);
    else if (v == 9 || v == 11) launch(kv8_fill_kernel<true, 0, true>, fg, dim3(256), 0, p);
    else if (v == 8) launch(kv8_fill_kernel<true, 2>, fg, dim3(256), 0, p);
    else if (v == 7) launch(kv8_fill_kernel<true, 1>, fg, dim3(256), 0, p);
    else if (v == 6) launch(kv8_fill_kernel<true, 0>, fg, dim3(256), 0, p);
    else launch(kv8_fill_kernel<false, 0>, fg, dim3(256), 0, p);
    if (S > 1) {  // r12: S key splits per CTA row block, then the ordered fold of the piece's group states
      if (v == 16) {
        launch(attn_prefill8pp_kernel<49240 | 8192>, dim3(ncta, heads_y, S), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
        launch(attn_gfold8_kernel<true>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), 0, p);
      } else if (v == 10 || v == 18) {
        launch(attn_prefill8pp_kernel<88 | 8192>, dim3(ncta, heads_y, S), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
        launch(attn_gfold8_kernel<true>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), 0, p);
      } else {
        launch(attn_prefill8pp_kernel<8192>, dim3(ncta, heads_y, S), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
        launch(attn_gfold8_kernel<false>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), 0, p);
      }
      continue;
    }
    if (v18) launch(attn_prefill8pp_kernel<88 | 65536>, dim3(ncta, heads_y), dim3(12 * 32), Pf8xSmem::TRI_BYTES, p);
    else if (v == 18) launch(attn_prefill8pp_kernel<88>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 16) launch(attn_prefill8pp_kernel<49244>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 16) launch(attn_prefill8pp_kernel<49240>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 17) launch(attn_prefill8pp_kernel<16472>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 14) launch(attn_prefill8pp_kernel<1116>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 15) launch(attn_prefill8pp_kernel<3164>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 14) launch(attn_prefill8pp_kernel<1112>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 15) launch(attn_prefill8pp_kernel<3160>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 3) launch(attn_prefill8pp_kernel<4>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 7) launch(attn_prefill8pp_kernel<28>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 8) launch(attn_prefill8pp_kernel<44>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 13) launch(attn_prefill8pp_kernel<604>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 13) launch(attn_prefill8pp_kernel<600>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 11) launch(attn_prefill8pp_kernel<460>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 12) launch(attn_prefill8pp_kernel<348>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 12) launch(attn_prefill8pp_kernel<344>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 11) launch(attn_prefill8pp_kernel<456>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 9) launch(attn_prefill8pp_kernel<204>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (prof && v == 10) launch(attn_prefill8pp_kernel<92>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 10) launch(attn_prefill8pp_kernel<88>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 9) launch(attn_prefill8pp_kernel<200>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 8) launch(attn_prefill8pp_kernel<40>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 7) launch(attn_prefill8pp_kernel<24>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 6) launch(attn_prefill8pp_kernel<8>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 5) launch(attn_prefill8pp_kernel<3>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 4) launch(attn_prefill8pp_kernel<1>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 3) launch(attn_prefill8pp_kernel<0>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else if (v == 2) launch(attn_prefill8x_kernel<true>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
    else launch(attn_prefill8x_kernel<false>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
  }
  return true;  // (scr goes back to the caching allocator on the current stream: the launches above are ordered first)
}

// cold prefill r11 (MG_ATTN_SLIDE8=1, default off: new numerics, kref.attn_prefill_fp8(fast, window, G = 1)): a
// sliding layer's direct-mode rows on the fp8 ping-pong kernel (prod variant 10 + SL). Per sequence one piece of
// whole 512-key splits from first_key(pos0, window) down to a split boundary to its last key (eager groups are
// contiguous rows from 0 with contiguous positions, model.py _fill), filled from the ring / chunk scratch by
// kv8_ring_fill_kernel. false (the bf16 PF kernel runs) when capturing, or the piece doesn't fit MG_KV8_MB.
bool run_slide8(AttnArgs p, int ncta, int heads_y, int T) {
  cudaStreamCaptureStatus cap;
  C10_CUDA_CHECK(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(), &cap));
  if (cap != cudaStreamCaptureStatusNone || p.window <= 0 || p.G != 1) return false;
  int64_t P = 0;
  for (int j = 0; j < p.kv8_n; ++j) {
    const int64_t r1 = j + 1 < p.kv8_n ? p.kv8_row[j + 1] : T, rows = r1 - p.kv8_row[j];
    TORCH_CHECK(rows >= 1 && p.kv8_keys[j] >= rows && (j > 0 || p.kv8_row[0] == 0),
                "attention sliding fp8: kvs must list contiguous row groups from row 0");
    const int64_t s0 = first_key(p.kv8_keys[j] - rows, p.window) / SPLIT * SPLIT;
    p.kv8_s0[j] = int(s0);
    P = std::max<int64_t>(P, (p.kv8_keys[j] - s0 + SPLIT - 1) / SPLIT * SPLIT);
  }
  const int64_t cap_b = int64_t(std::max(env_int("MG_KV8_MB", 64), 0)) << 20;
  if (P * p.kv8_n * p.nkv * 256 > cap_b) return false;
  at::Tensor scr;
  try {  // (the cap, as run_prefill8x: one size for the caching allocator)
    scr = at::empty({cap_b}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
  } catch (const c10::OutOfMemoryError&) {
    return false;
  }
  p.kv8 = scr.data_ptr<uint8_t>();
  p.kv8_P = int(P);
  p.kv8_k0 = 0;
  launch(kv8_ring_fill_kernel, dim3(unsigned(P / ATT_KC), p.kv8_n, p.nkv), dim3(256), 0, p);
  MG_ALLOW_SMEM(attn_prefill8pp_kernel<4184>, Pf8xSmem::BYTES);
  launch(attn_prefill8pp_kernel<4184>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8xSmem::BYTES, p);
  return true;
}

// decode attn r6: attn_coop3_kernel on gridDim.x persistent CTAs = 2 per SM (the occupancy the 45 KB / <= 255
// registers allow, capped at C3_PMAX; MG_ATTN_COOP3_P overrides). The tree instantiation only with masks.
template <bool TREE, bool PROF, bool B2, bool R14 = false>
void launch_coop3_t(const AttnArgs& p) {
  MG_ALLOW_SMEM((attn_coop3_kernel<TREE, PROF, B2, R14>), Coop3Smem::BYTES);
  MG_PREFER_SMEM((attn_coop3_kernel<TREE, PROF, B2, R14>));
  static const int full = [] {
    int dev = 0, sms = 0, occ = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_coop3_kernel<TREE, PROF, B2, R14>,
                                                                 ATT_WARPS * 32, Coop3Smem::BYTES));
    return std::min(C3_PMAX, std::max(occ, 1) * sms);
  }();
  const int pe = env_int("MG_ATTN_COOP3_P", 0);
  launch(attn_coop3_kernel<TREE, PROF, B2, R14>, dim3(pe > 0 ? std::min(pe, C3_PMAX) : full), dim3(ATT_WARPS * 32),
         Coop3Smem::BYTES, p);
}
// r13: MG_ATTN_COOP3_B2 (default 0: window r13 measured it x0.82-0.95 vs r6) the 2-barrier body, 0 the r6 body; same partials;
// r14: MG_ATTN_COOP3_R14=1 the r14 body (own-warp stages, K fragments from registers, hardware cvt dequant)
template <bool PROF>
void launch_coop3(const AttnArgs& p) {
  const bool b2 = env_int("MG_ATTN_COOP3_B2", 0) != 0;
  if (env_int("MG_ATTN_COOP3_R14", 1) != 0) {  // decode attn r14 (attn.cuh R14): same partials, wins over B2  window dattn14: default on (1M B=4 step 22.56 -> 20.36 ms)
    if (p.tmask != nullptr) launch_coop3_t<true, PROF, false, true>(p);
    else launch_coop3_t<false, PROF, false, true>(p);
    return;
  }
  if (p.tmask != nullptr) b2 ? launch_coop3_t<true, PROF, true>(p) : launch_coop3_t<true, PROF, false>(p);
  else b2 ? launch_coop3_t<false, PROF, true>(p) : launch_coop3_t<false, PROF, false>(p);
}

template <int D, int QM, int KS, int HPG>
void run_attn(AttnArgs p, int ncta, int heads_y, int jz, const int32_t* row_cta, int T, int nh, int64_t c2from = 0,
              int64_t vfrom = 0) {
  const bool direct = p.part_o == nullptr;
  constexpr bool CAN_COOP = D == 128 && QM == QM_GQA && HPG == 16 && KS != KS_GATHER;
  if constexpr (CAN_COOP) {
    // perf round 2: direct mode (prefill chunks, eager rows) on 8-warp CTAs with the row states in row_ws (same
    // outputs); MG_ATTN_PREFILL_V2=0 (or no row_ws) keeps attn_kernel
    if (direct && p.row_ws != nullptr && !p.block && env_int("MG_ATTN_PREFILL_V2", 1)) {
      // fp8 prefill attention (default off): MG_ATTN_FP8=1 QK^T and P V in e4m3, 2 P V only; global layers only
      if constexpr (KS == KS_PAGES) {
        const int f8 = env_int("MG_ATTN_FP8", 0);
        if (f8 == 1 || f8 == 2) {
          TORCH_CHECK(p.window == 0, "attention fp8: global layers (no window)");
          if (f8 == 1 && p.kv8_n > 0 && run_prefill8x(p, ncta, heads_y, T)) return;
          if (f8 == 1) {
            MG_ALLOW_SMEM(attn_prefill8_kernel<true>, Pf8Smem<true>::BYTES);
            launch(attn_prefill8_kernel<true>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8Smem<true>::BYTES, p);
          } else {
            MG_ALLOW_SMEM(attn_prefill8_kernel<false>, Pf8Smem<false>::BYTES);
            launch(attn_prefill8_kernel<false>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), Pf8Smem<false>::BYTES, p);
          }
          return;
        }
      }
      // cold prefill r3: sliding layers stream K / V by cp.async (MG_ATTN_RING_PF, default 1; same outputs)
      if constexpr (KS == KS_RING) {
        if (HPG == 16 && p.kv8_n > 0 && env_int("MG_ATTN_SLIDE8", 0) == 1 && run_slide8(p, ncta, heads_y, T)) return;
        if (p.G == 1 && env_int("MG_ATTN_RING_PF", 1) && env_int("MG_ATTN_PROF", 0)) {  // (cold prefill r4: instrumented)
          MG_ALLOW_SMEM((attn_prefill_kernel<KS, false, true, true>), PfSmem<128>::BYTES);
          launch(attn_prefill_kernel<KS, false, true, true>, dim3(ncta, heads_y), dim3(PF_WARPS * 32),
                 PfSmem<128>::BYTES, p);
          return;
        }
        if (p.G == 1 && env_int("MG_ATTN_RING_PF", 1)) {  // (PF keeps the row state in smem: one split a group)
          MG_ALLOW_SMEM((attn_prefill_kernel<KS, false, true>), PfSmem<128>::BYTES);
          launch(attn_prefill_kernel<KS, false, true>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), PfSmem<128>::BYTES, p);
          return;
        }
      }
      MG_ALLOW_SMEM(attn_prefill_kernel<KS>, PfSmem<128>::BYTES);
      launch(attn_prefill_kernel<KS>, dim3(ncta, heads_y), dim3(PF_WARPS * 32), PfSmem<128>::BYTES, p);
      return;
    }
    // perf round 1: decode CTAs of one row each (W = 1 buckets) take the cooperative kernel (same partials);
    // perf round 2: the NVFP4-page variant at two CTAs per SM (coop2). perf round 3: MG_ATTN_COOP=3 (default) picks
    // per row on the device: rows with context (keys) >= c2from run coop2, the others coop (c2from comes from
    // data/attn_variants.json per bucket, so a captured graph stays right for every context it replays). The
    // partials are equal bit for bit, so the split never changes results. 2: coop2 only, 1: coop only, 0 attn_kernel
    // decode attn r6: MG_ATTN_COOP=4 (default) runs the persistent split-unit kernel (attn_coop3_kernel) in coop2's
    // place, for every row from MG_ATTN_COOP3_FROM keys (default 1: all; rows below go to coop), same partials;
    // MG_ATTN_COOP3_P overrides its CTA count (tests). Above C3_MAXR rows a call keeps mode 3.
    const int coop = env_int("MG_ATTN_COOP", 4);
    if (!direct && T == ncta && p.k_scr == nullptr && !p.block && coop) {
      constexpr int KS2 = KS == KS_PAGES ? KS_PAGES : KS_RING;
      TORCH_CHECK(int64_t(p.G) * SPLIT / PAGE + 1 <= COOP_PGMAX, "attention coop: key group spans too many pages");
      const bool c3 = KS2 == KS_PAGES && coop == 4 && ncta <= C3_MAXR && p.G <= C3_SLOTS;  // (<= 7 later splits a group)
      const int mode = coop == 4 && !c3 ? 3 : coop;
      if (c3) c2from = std::max(env_int("MG_ATTN_COOP3_FROM", 1), 1);
      // no row of this call reaches c2from (J groups bound its keys): coop alone; c2from <= 1: coop2 alone
      const int64_t cmax = int64_t(p.J) * p.G * SPLIT;
      const bool run2 = KS2 == KS_PAGES && (mode == 2 || (mode >= 3 && c2from <= cmax));
      const bool run1 = KS2 != KS_PAGES || mode == 1 || (mode >= 3 && c2from > 1);
      // spec perf: verify rows (8-entry groups of one request) at context >= vfrom on the 8-warp verify kernel
      const bool runv = KS2 == KS_PAGES && vfrom > 0 && ncta >= 8 && env_int("MG_VERIFY_MMA", 1);
      if (runv) {
        p.vsel = int(std::min<int64_t>(vfrom, INT32_MAX));
        p.ncta = ncta;
      }
      // decode r5: the combine inside the coop kernels (attn.cuh coop_finish), not with the verify kernel in the call
      // (ring rows fold in one round: J <= 8, the sliding layers' J_SLIDING = 6)
      p.fcomb = !runv && !(c3 && run2) && env_int("MG_ATTN_FCOMB", 0) && int64_t(T) * p.nkv <= FCOMB_MAX && (KS2 == KS_PAGES || p.J <= 8);
      if (run1) {
        AttnArgs p1 = p;
        p1.csel = run2 ? int(c2from) : 0;  // (c2from <= cmax < 2^31 when both run)
        if (p.tmask != nullptr) {  // tree spec: the remapping instantiation only for steps that carry masks
          MG_ALLOW_SMEM((attn_coop_kernel<KS2, true>), CoopSmem<KS2>::BYTES);
          launch(attn_coop_kernel<KS2, true>, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), CoopSmem<KS2>::BYTES, p1);
        } else {
          MG_ALLOW_SMEM(attn_coop_kernel<KS2>, CoopSmem<KS2>::BYTES);
          launch(attn_coop_kernel<KS2>, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), CoopSmem<KS2>::BYTES, p1);
        }
      }
      if constexpr (KS2 == KS_PAGES) {
        if (run2 && c3) {
          AttnArgs p3 = p;
          p3.csel = run1 ? -int(c2from) : 0;
          p3.ncta = ncta;
          if (env_int("MG_ATTN_PROF", 0)) launch_coop3<true>(p3);
          else launch_coop3<false>(p3);
        } else if (run2) {
          AttnArgs p2 = p;
          p2.csel = run1 ? -int(c2from) : 0;
          if (p.tmask != nullptr) {
            MG_ALLOW_SMEM(attn_coop2_kernel<true>, Coop2Smem::BYTES);
            MG_PREFER_SMEM(attn_coop2_kernel<true>);
            launch(attn_coop2_kernel<true>, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), Coop2Smem::BYTES, p2);
          } else {
            MG_ALLOW_SMEM(attn_coop2_kernel<false>, Coop2Smem::BYTES);
            MG_PREFER_SMEM(attn_coop2_kernel<false>);
            launch(attn_coop2_kernel<false>, dim3(ncta, heads_y, jz), dim3(ATT_WARPS * 32), Coop2Smem::BYTES, p2);
          }
        }
        if (runv) {
          MG_ALLOW_SMEM((attn_prefill_kernel<KS_PAGES, true>), PfSmem<128>::BYTES);
          launch(attn_prefill_kernel<KS_PAGES, true>, dim3(ncta / 8, heads_y, jz), dim3(PF_WARPS * 32),
                 PfSmem<128>::BYTES, p);
        }
      }
      // decode r4: MG_PDL_EARLY_COMB (default 2) releases the o_proj GEMM before the combine's PDL wait, so its CTAs
      // are resident during the attention (warp-specialized kernel: codes, the first stages' fragments and its L2
      // prefetch before its own wait); 1 = MG_PDL_EARLY's after-the-wait release. Safe as perf round 2's early == 2.
      if (p.fcomb) return;
      AttnArgs pc = p;
      if (p.early) pc.early = std::min(std::max(env_int("MG_PDL_EARLY_COMB", 1), 1), 2);
      launch(attn_combine_kernel<D>, dim3(T, nh), dim3(D), 0, pc, row_cta);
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
// kvs (cold prefill, direct-mode kind 0 with row_ws): CPU int32 [n <= 4, 2] = (first row, keys) per sequence of the
// call, for the fp8 v2 kernel's e4m3 K / V scratch (MG_ATTN_FP8=1); None keeps attn_prefill8_kernel.
// row_ws (perf round 2, direct mode, kinds 0 / 1): fp32 scratch >= T nh (D + 2) floats for the 8-warp prefill
// kernel's row states (model.py passes the dead q|k|v|gate GEMM output); None keeps attn_kernel.
void attention(const Tensor& q, const OptT& gate, const Tensor& out, const OptT& pos, const OptT& row_slot,
               const Tensor& cta, int64_t nkv, double scale, int64_t window, int64_t G, int64_t kind,
               const OptT& pk, const OptT& pks, const OptT& pv, const OptT& pvs, const OptT& tbl, int64_t glayer,
               const OptT& ring, int64_t layer, const OptT& k_scr, const OptT& v_scr, const OptT& kg,
               const OptT& vg, const OptT& idx, const OptT& part_o, const OptT& part_ml, const OptT& row_cta,
               const OptT& row_ws, int64_t coop2_from, const OptT& tmask, const OptT& kvs) {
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
  if (tmask.has_value()) {  // tree spec: per-row ancestor masks (decode rows on the coop / coop2 kernels only)
    MG_CHECK_CUDA((*tmask));
    MG_CHECK_DT((*tmask), at::kLong);  // (spec r8: 64-bit masks, 64-row trees)
    TORCH_CHECK(tmask->numel() == T && part_o.has_value() && (kind == 0 || kind == 1) && T == ncta &&
                    !k_scr.has_value() && env_int("MG_ATTN_COOP", 4) != 0,
                "attention: tmask needs decode rows with one CTA each on the coop kernels");
    p.tmask = optr<const int64_t>(tmask);
  }
  // (coop kernels and combine only) MG_PDL_EARLY: 1 (default) right after the PDL wait, 2 before it (perf round 2,
  // measured no gain: round 3 restored 1), 0 at the end
  p.early = env_int("MG_ATTN_COOP", 4) ? std::min(std::max(env_int("MG_PDL_EARLY", 1), 0), 2) : 0;
  if (row_ws.has_value()) {
    MG_CHECK_CUDA((*row_ws));
    MG_CHECK_DT((*row_ws), at::kFloat);
    TORCH_CHECK(!part_o.has_value() && (kind == 0 || kind == 1) && row_ws->numel() >= int64_t(T) * nh * (D + 2),
                "attention: row_ws is direct-mode scratch (global / sliding), >= T nh (D + 2) floats");
    p.row_ws = optr<float>(row_ws);
  }
  if (kvs.has_value()) {  // cold prefill (fp8 v2): host table of the call's sequences (row begin, keys)
    TORCH_CHECK(kvs->device().is_cpu() && kvs->scalar_type() == at::kInt && kvs->dim() == 2 && kvs->size(1) == 2 &&
                    kvs->size(0) >= 1 && kvs->size(0) <= 4 && kvs->is_contiguous() && (kind == 0 || kind == 1) &&
                    row_ws.has_value() && !part_o.has_value(),
                "attention: kvs is a CPU int32 [1..4, 2] table of direct-mode global / sliding rows");
    const int32_t* k = kvs->data_ptr<int32_t>();
    p.kv8_n = int(kvs->size(0));
    for (int j = 0; j < p.kv8_n; ++j) {
      TORCH_CHECK(k[2 * j + 1] >= 1, "attention: kvs keys >= 1");
      p.kv8_row[j] = k[2 * j];
      p.kv8_keys[j] = k[2 * j + 1];
    }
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
    p.lmaj = pk->dim() == 5;  // decode attn r7: layer-major pool [pages, G, 256, nkv, 64] (index.h kv_row)
    TORCH_CHECK(!p.lmaj || pk->size(2) == PAGE, "attention: layer-major pool [pages, G, 256, nkv, 64]");
    p.Gl = int(p.lmaj ? pk->size(1) : pk->size(pk->dim() - 3)); p.glayer = int(glayer);
    // coop2_from: bits 0-31 the coop / coop2 crossover (keys), bits 32+ (spec perf) the context from which verify
    // rows (8-entry groups of one request in a per-row table) run on the 8-warp verify kernel, 0 off
    const int64_t c2 = std::max<int64_t>(coop2_from, 0);
    run_attn<128, QM_GQA, KS_PAGES, 16>(p, ncta, int(nkv), jz, optr<const int32_t>(row_cta), T, nh, c2 & 0xffffffffLL,
                                         c2 >> 32);
  } else if (kind == 1 || kind == 3) {
    TORCH_CHECK(D == 128 && (nh == 16 * nkv || nh == 4 * nkv) && pos.has_value() && row_slot.has_value() &&
                ring.has_value(), "attention sliding / drafter: shapes (16 or 4 q heads per kv head)");
    p.ring = optr<const __nv_bfloat16>(ring); p.R = int(ring->size(1)); p.SW = int(ring->size(2)); p.layer = int(layer);
    p.k_scr = optr<const __nv_bfloat16>(k_scr); p.v_scr = optr<const __nv_bfloat16>(v_scr);
    // drafter r2 (MG_DR2_ATTN, default MG_DRAFTER_R2 = 1): 2 = rows before cta z (the anchor row) only set the key range
    p.block = kind == 3 ? (env_int("MG_DR2_ATTN", env_int("MG_DRAFTER_R2", 1)) ? 2 : 1) : 0;
    if (nh == 16 * nkv) run_attn<128, QM_GQA, KS_RING, 16>(p, ncta, int(nkv), jz, optr<const int32_t>(row_cta), T, nh);
    else run_attn<128, QM_GQA, KS_RING, 4>(p, ncta, int(nkv), jz, optr<const int32_t>(row_cta), T, nh);
  } else {
    TORCH_CHECK(D == 96 && kg.has_value() && vg.has_value() && idx.has_value(), "attention ViT: shapes");
    p.nkv = nh;
    p.kg = optr<const __nv_bfloat16>(kg); p.vg = optr<const __nv_bfloat16>(vg); p.idx = optr<const int32_t>(idx);
    run_attn<96, QM_TOK, KS_GATHER, 1>(p, ncta, nh, 1, nullptr, T, nh);
  }
}

// cold prefill r4: the MG_ATTN_PROF kernels' per-phase cycle sums, int64 out [2, 8] (attn.cuh g_attn_prof; row 0 the
// fp8 ping-pong, row 1 the sliding prefill kernel, column 7 sub-chunks), then zeroed when reset
void attn_prof(const Tensor& out, bool reset) {
  MG_CHECK_CUDA(out);
  const int rows = int(out.numel() / PROF_PH);  // (decode attn r6: row 2 = the coop3 decode kernel; [2, 8] still works)
  TORCH_CHECK(out.scalar_type() == at::kLong && (rows == 2 || rows == 3) && out.numel() == rows * PROF_PH &&
                  out.is_contiguous(), "attn_prof: int64 [2 or 3, 8]");
  auto st = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemcpyFromSymbolAsync(out.data_ptr(), g_attn_prof, sizeof(unsigned long long) * rows * PROF_PH, 0,
                                           cudaMemcpyDeviceToDevice, st));
  if (reset) {
    void* a = nullptr;
    C10_CUDA_CHECK(cudaGetSymbolAddress(&a, g_attn_prof));
    C10_CUDA_CHECK(cudaMemsetAsync(a, 0, sizeof(unsigned long long) * 3 * PROF_PH, st));
  }
}

}  // namespace mg
