// Decode megakernel (ARCHITECTURE §6 "decode megakernel"): the host / device contract of the instruction table and
// the index math both sides compute (which CTA owns which tiles / virtual blocks, the order a CTA's weight chunks go
// through its shared-memory ring). Plain C++ (index.h's MG_HD), so csrc/mega_host_test.cpp and mega.py's mirror
// check it without a GPU.
#pragma once
#include "index.h"

namespace mg {

constexpr int MEGA_TASK_WARPS = 8;                      // every warp runs tasks (GEMV consumers, glue, attention);
constexpr int MEGA_THREADS = MEGA_TASK_WARPS * 32;      // thread 0 also issues the weight chunks (mega.cuh)
constexpr int MEGA_CH_STEPS = 8;                        // k-steps (64 k each) per ring chunk
constexpr int MEGA_CH_CODES = MEGA_CH_STEPS * 512;      // a 16-row tile's codes for 8 k-steps
constexpr int MEGA_CH_BYTES = MEGA_CH_CODES + 512;      // + its scales (W4A4: 8 x 64 B; W4A16: 2 units of 256 B)
constexpr int MEGA_MAXDEP = 4;
constexpr int MEGA_REC = 512;                           // bytes per instruction record (ops_mega.cu static_asserts)
constexpr int MEGA_TMAX = 512;                          // tasks (instructions with work) per CTA (mega.py checks)

// instruction kinds
enum MegaKind : int {
  MK_GEMV_A16 = 1,  // W4A16 decode GEMV (q|k|v|gate, o_proj, lm_head): tiles of 16 rows over all of K
  MK_GEMV_A4 = 2,   // W4A4 decode GEMV (gate|up + SwiGLU, down)
  MK_QPOST = 3,     // qkvg_post_kernel's body
  MK_ATTN_RING = 4, // attn_coop_kernel<KS_RING>'s body (sliding decode attention partials)
  MK_ATTN_C3 = 5,   // attn_coop3_kernel's body (global decode attention partials)
  MK_COMB = 6,      // attn_combine_kernel<128>'s body
  MK_POST = 7,      // post_edit_residual_v2's arithmetic (mega.cuh mega_post)
  MK_DAQ = 8,       // down_act_quant_kernel's body
  MK_TAP = 9,       // head_norm_rope_kernel's body (the drafter's bf16 taps)
};

// int32 table row [MEGA_NF] per instruction, built by mega.py
enum MegaField : int {
  MF_KIND = 0,
  MF_ITEMS = 1,  // GEMV: 16-row tiles; others: virtual blocks gx gy gz
  MF_CTA0 = 2,   // first CTA of the instruction's CTA range
  MF_NCTA = 3,   // CTAs in the range (GEMV: tiles split over them; others: virtual block v on CTA cta0 + v)
  MF_NEED = 4,   // task completions that finish the instruction (= CTAs with work: GEMV min(items, ncta), else items)
  MF_DEP0 = 5,   // MEGA_MAXDEP instruction indices this one waits for (-1: none)
  MF_GX = 9,
  MF_GY = 10,
  MF_GZ = 11,
  MF_NTH = 12,   // threads of the virtual block (multiple of 32, <= 256)
  MF_EXCL = 13,  // 1: the body uses the dynamic shared memory the weight ring lives in (attention)
  MF_KS = 14,    // GEMV: k-steps of 64 (K / 64)
  MF_PSLOT = 15, // attention bodies: the slot of their AttnArgs in the kernel parameters (mega.cuh MegaParams)
  MF_NEED0 = 16, // MEGA_MAXDEP: the need of each dependency (its row's MF_NEED), so a wait reads one row
  MF_NF = 24,
};

// GEMV tiles [*lo, *hi) of CTA c: items split evenly (contiguous) over CTAs [cta0, cta0 + ncta)
MG_HD void mega_range(int items, int cta0, int ncta, int c, int* lo, int* hi) {
  const int r = c - cta0;
  if (r < 0 || r >= ncta) {
    *lo = *hi = 0;
    return;
  }
  *lo = int(int64_t(items) * r / ncta);
  *hi = int(int64_t(items) * (r + 1) / ncta);
}

// the ring order of a CTA's nt tiles x nc chunks: tiles in waves of MEGA_TASK_WARPS (tile i -> warp i % 8), and in a
// wave chunk k of every tile before chunk k + 1, so the 8 warps' chains advance together. -> chunk sequence number
// relative to the instruction's first chunk on this CTA.
MG_HD int mega_seq(int nt, int nc, int i, int k) {
  const int v = i / MEGA_TASK_WARPS, w = i % MEGA_TASK_WARPS;
  const int nw = nt - MEGA_TASK_WARPS * v < MEGA_TASK_WARPS ? nt - MEGA_TASK_WARPS * v : MEGA_TASK_WARPS;
  return v * MEGA_TASK_WARPS * nc + k * nw + w;
}

// virtual block v -> (x, y, z) of a gx x gy x gz grid (x fastest)
MG_HD void mega_vblock(int v, int gx, int gy, int* x, int* y, int* z) {
  *x = v % gx;
  *y = (v / gx) % gy;
  *z = v / (gx * gy);
}

// byte offsets of chunk k of tile rt (ks k-steps): codes in the repacked tile order (index.h, 512 B a step), scales
// W4A4 64 B a step, W4A16 one 256 B unit per 4 steps
MG_HD int64_t mega_codes_off(int64_t rt, int ks, int k) { return (rt * ks + int64_t(k) * MEGA_CH_STEPS) * 512; }
MG_HD int64_t mega_scales_off(int64_t rt, int ks, int k, bool a4) {
  return a4 ? (rt * ks + int64_t(k) * MEGA_CH_STEPS) * 64 : (rt * (ks / 4) + int64_t(k) * (MEGA_CH_STEPS / 4)) * 256;
}

}  // namespace mg
