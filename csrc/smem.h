// Dynamic shared memory per kernel variant (bytes), shared by the launchers (static_assert against the SM120 limit)
// and the build gate's table. Plain C++.
#pragma once

namespace mg {

constexpr int SMEM_LIMIT = 101376;  // max dynamic + static shared memory per block on SM120

constexpr int w4a4_prefill_smem(int rt, int warps, int stages) {
  return stages * (rt * warps * 512 + rt * warps * 64 + 64 * 48 + 64 * 4);
}
constexpr int w4a16_prefill_smem(int rt, int warps, int stages) {
  return stages * (rt * warps * 512 + rt * warps * 256 + 64 * 144);
}
// K and V sub-chunk (64 keys x 256 B each) + the group state (+ the row state in direct mode), 4 warps x 16 rows
constexpr int attn_smem(int d, bool direct) { return 2 * 64 * 256 + (direct ? 2 : 1) * 4 * 16 * (d + 2) * 4; }
constexpr int vit_gemm_smem() { return 3 * 128 * 80 * 2; }

static_assert(w4a4_prefill_smem(2, 8, 4) <= SMEM_LIMIT, "w4a4 prefill smem");
static_assert(w4a16_prefill_smem(1, 8, 3) <= SMEM_LIMIT, "w4a16 prefill smem");
static_assert(attn_smem(128, true) <= SMEM_LIMIT, "attention smem");
static_assert(attn_smem(96, true) <= SMEM_LIMIT, "attention smem");
static_assert(vit_gemm_smem() <= SMEM_LIMIT, "vit gemm smem");

}  // namespace mg
