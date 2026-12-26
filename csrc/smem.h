// Dynamic shared memory per kernel variant (bytes), shared by the launchers (static_assert against the SM120 limit)
// and the build gate's table. Plain C++.
#pragma once

namespace mg {

constexpr int SMEM_LIMIT = 101376;  // max dynamic + static shared memory per block on SM120

constexpr int w4a4_prefill_smem(int rt, int warps, int stages) {
  return stages * (rt * warps * 512 + rt * warps * 64 + 64 * 48 + 64 * 4);
}
// prefill perf r2 (gemm.cuh w4a4_prefill2): WM x RT row tiles, 64 WN tokens, transposed activation scales
constexpr int w4a4_prefill2_smem(int wm, int wn, int rt, int stages) {
  return stages * (rt * wm * 576 + 64 * wn * 48 + 8 * (8 * wn + 4) * 4);
}
// prefill perf r3: v2mb = v2 stages + full / empty mbarriers + the SwiGLU amax partials (gemm.cuh w4a4_prefill2mb)
constexpr int w4a4_prefill2mb_smem(int wm, int wn, int rt, int stages) {
  return w4a4_prefill2_smem(wm, wn, rt, stages) + 2 * stages * 8 + wn * wm * 8 * 8 * 4;
}
// e4m3-activation W4A16 prefill (gemm.cuh w4a16_prefill8): warps row tiles (codes + 256 B scale unit), 128 x 64 B rows
constexpr int w4a16_prefill8_smem(int warps, int stages) { return stages * (warps * 512 + warps * 256 + 128 * 64); }
constexpr int w4a16_prefill_smem(int rt, int warps, int stages) {
  return stages * (rt * warps * 512 + rt * warps * 256 + 64 * 144);
}
// K and V sub-chunk (64 keys x 256 B each) + the group state (+ the row state in direct mode), 4 warps x 16 rows
constexpr int attn_smem(int d, bool direct) { return 2 * 64 * 256 + (direct ? 2 : 1) * 4 * 16 * (d + 2) * 4; }
// perf round 2: prefill attention on 8 warps (attn.cuh PfSmem): K | V sub-chunk + 8 group states (row states in
// global); cooperative decode attention v2 (Coop2Smem): 3 raw NVFP4 stages + one bf16 K-or-V buffer + p + row max +
// page-table slice, <= half the SM's 100 KB (two CTAs per SM, each with its 1 KB reserve)
constexpr int attn_prefill_smem() { return 2 * 64 * 256 + 8 * 16 * (128 + 2) * 4; }
// fp8 prefill attention (attn.cuh Pf8Smem): e4m3 K (QK8) or bf16 K, e4m3 V, + 8 group states
constexpr int attn_prefill8_smem(bool qk8) { return 64 * (qk8 ? 128 : 256) + 64 * 128 + 8 * 16 * (128 + 2) * 4; }
// cold prefill: fp8 prefill attention v2 (attn.cuh Pf8xSmem): e4m3 K and V, two stages each, + 8 group states
constexpr int attn_prefill8x_smem() { return 4 * 64 * 128 + 8 * 16 * (128 + 2) * 4; }
constexpr int attn_coop2_smem() { return 3 * (2 * 64 * 64 + 2 * 64 * 8) + 64 * 256 + 16 * 72 * 4 + 4 * 16 * 4 + 64 * 4; }
// decode attn r6 (attn.cuh Coop3Smem): coop2's raw stages + bf16 K-or-V buffer + row max (p lives in its stage's K
// codes) + the per-row unit prefix sums (256 rows + 1) + the last-arriver flag; two CTAs per SM
constexpr int attn_coop3_smem() { return 3 * (2 * 64 * 64 + 2 * 64 * 8) + 64 * 256 + 4 * 16 * 4 + (256 + 2) * 4 + 16 * 64 * 4; }
constexpr int vit_gemm_smem() { return 3 * 128 * 80 * 2; }
// decode r4 (gemm.cuh w4a16_decode_ws): per k-step the A fragments (4 x 32 lanes x 16 B) + the x words (NT x 1 KB);
// WS_ST = 2 stages of WS_P = 4 steps; four CTAs per SM at NT = 1, three at NT = 2 (each with its 1 KB reserve)
constexpr int w4a16_ws_step_bytes(int nt) { return 2048 + 1024 * nt; }
constexpr int w4a16_ws_smem(int nt) { return 2 * 4 * w4a16_ws_step_bytes(nt); }
// perf round 1 coop decode attention (attn.cuh CoopSmem): ring 3 bf16 K | V stages; pages 4 raw NVFP4 stages + one
// bf16 K | V buffer + the page-table slice; + the per-warp row max
constexpr int attn_coop_smem(bool pages) {
  return pages ? 4 * (2 * 64 * 64 + 2 * 64 * 8) + 2 * 64 * 256 + 4 * 16 * 4 + 64 * 4 : 3 * 2 * 64 * 256 + 4 * 16 * 4;
}

static_assert(w4a4_prefill_smem(2, 8, 4) <= SMEM_LIMIT, "w4a4 prefill smem");
static_assert(w4a4_prefill2_smem(4, 2, 4, 6) <= SMEM_LIMIT, "w4a4 prefill v2 smem");
static_assert(w4a16_prefill_smem(1, 8, 3) <= SMEM_LIMIT, "w4a16 prefill smem");
static_assert(w4a4_prefill2mb_smem(4, 2, 4, 5) <= SMEM_LIMIT, "w4a4 prefill v2mb smem");
static_assert(w4a4_prefill2mb_smem(4, 2, 4, 6) <= SMEM_LIMIT, "w4a4 prefill v2p smem (prefill perf r4)");
static_assert(attn_smem(128, true) <= SMEM_LIMIT, "attention smem");
static_assert(attn_smem(96, true) <= SMEM_LIMIT, "attention smem");
static_assert(vit_gemm_smem() <= SMEM_LIMIT, "vit gemm smem");
static_assert(attn_prefill_smem() <= SMEM_LIMIT, "prefill attention smem");
static_assert(attn_prefill8_smem(false) <= SMEM_LIMIT, "fp8 prefill attention smem");
static_assert(attn_prefill8x_smem() <= SMEM_LIMIT, "fp8 prefill attention v2 smem");
static_assert(2 * (attn_coop2_smem() + 1024) <= 102400, "coop2 attention: two CTAs per SM");
static_assert(2 * (attn_coop3_smem() + 1024) <= 102400, "coop3 attention: two CTAs per SM");
static_assert(4 * (w4a16_ws_smem(1) + 1024) <= 102400 && 3 * (w4a16_ws_smem(2) + 1024) <= 102400, "w4a16 ws smem");
static_assert(attn_coop_smem(true) <= SMEM_LIMIT && attn_coop_smem(false) <= SMEM_LIMIT, "coop attention smem");

}  // namespace mg
