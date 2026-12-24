// Host checks of the decode megakernel's index math (mega_plan.h), compiled as plain C++ (tests/test_mega.py):
//   mega_host_test check            self-checks (exit 1 on a failure)
//   mega_host_test dump             the ranges / sequences mega.py mirrors, one line each, for the Python cross-check
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "mega_plan.h"

using namespace mg;

static int fails = 0;
#define CHECK(c, ...)                         \
  do {                                        \
    if (!(c)) {                               \
      std::fprintf(stderr, "FAIL: " __VA_ARGS__); \
      std::fprintf(stderr, "\n");             \
      ++fails;                                \
    }                                         \
  } while (0)

// every tile of an op on exactly one CTA, contiguous, in CTA order; CTAs with work = min(items, ncta) (MF_NEED)
static void check_range(int items, int cta0, int ncta, int ctas) {
  int next = 0, with = 0;
  for (int c = 0; c < ctas; ++c) {
    int lo, hi;
    mega_range(items, cta0, ncta, c, &lo, &hi);
    if (c < cta0 || c >= cta0 + ncta) {
      CHECK(lo == hi, "range: CTA %d outside [%d, %d) has tiles", c, cta0, cta0 + ncta);
      continue;
    }
    if (hi > lo) {
      CHECK(lo == next, "range: items %d ncta %d CTA %d starts at %d, expected %d", items, ncta, c, lo, next);
      next = hi;
      ++with;
    }
    CHECK(hi - lo <= (items + ncta - 1) / ncta && hi - lo >= items / ncta, "range: unbalanced (%d tiles)", hi - lo);
  }
  CHECK(next == items, "range: items %d ncta %d covered %d", items, ncta, next);
  CHECK(with == (items < ncta ? items : ncta), "range: %d CTAs with work, need %d", with, items < ncta ? items : ncta);
}

// the ring order is a bijection onto [0, nt nc); a tile's chunks ascend; a wave's chunk k precedes its chunk k + 1;
// each warp's tiles (i = w, w + 8, ...) are consumed in ascending sequence
static void check_seq(int nt, int nc) {
  std::vector<int> seen(size_t(nt) * nc, 0);
  for (int i = 0; i < nt; ++i)
    for (int k = 0; k < nc; ++k) {
      const int s = mega_seq(nt, nc, i, k);
      CHECK(s >= 0 && s < nt * nc, "seq: (%d, %d) of %d x %d -> %d", i, k, nt, nc, s);
      if (s >= 0 && s < nt * nc) ++seen[s];
      if (k > 0) CHECK(s > mega_seq(nt, nc, i, k - 1), "seq: tile %d chunk %d not after %d", i, k, k - 1);
      if (i >= MEGA_TASK_WARPS && k == 0)
        CHECK(s > mega_seq(nt, nc, i - MEGA_TASK_WARPS, nc - 1), "seq: warp's next tile before its previous");
      const int v = i / MEGA_TASK_WARPS;
      for (int j = v * MEGA_TASK_WARPS; j < nt && j < (v + 1) * MEGA_TASK_WARPS; ++j)
        if (k + 1 < nc) CHECK(s < mega_seq(nt, nc, j, k + 1), "seq: wave order");
    }
  for (int s = 0; s < nt * nc; ++s) CHECK(seen[s] == 1, "seq: %d hit %d times (%d x %d)", s, seen[s], nt, nc);
}

// chunk byte offsets: a tile's chunks tile its codes / scales exactly (W4A4 64 B a step, W4A16 256 B per 4 steps)
static void check_offsets(int ks) {
  for (int a4 = 0; a4 < 2; ++a4)
    for (int64_t rt = 0; rt < 3; ++rt) {
      const int nc = ks / MEGA_CH_STEPS;
      for (int k = 0; k < nc; ++k) {
        CHECK(mega_codes_off(rt, ks, k) == (rt * ks + int64_t(k) * 8) * 512, "codes offset");
        const int64_t so = mega_scales_off(rt, ks, k, a4 != 0);
        const int64_t want = a4 ? (rt * ks + int64_t(k) * 8) * 64 : (rt * (ks / 4) + int64_t(k) * 2) * 256;
        CHECK(so == want && so % 16 == 0, "scales offset");
        if (k + 1 < nc)
          CHECK(mega_scales_off(rt, ks, k + 1, a4 != 0) - so == MEGA_CH_BYTES - MEGA_CH_CODES, "scales chunk stride");
      }
      // the last chunk ends where the next tile's first begins
      CHECK(mega_codes_off(rt, ks, nc - 1) + MEGA_CH_CODES == mega_codes_off(rt + 1, ks, 0), "codes tile end");
      CHECK(mega_scales_off(rt, ks, nc - 1, a4 != 0) + 512 == mega_scales_off(rt + 1, ks, 0, a4 != 0), "scales tile end");
    }
}

static void check_vblock() {
  for (int gx = 1; gx <= 5; ++gx)
    for (int gy = 1; gy <= 4; ++gy)
      for (int gz = 1; gz <= 6; ++gz) {
        std::vector<int> seen(size_t(gx) * gy * gz, 0);
        for (int v = 0; v < gx * gy * gz; ++v) {
          int x, y, z;
          mega_vblock(v, gx, gy, &x, &y, &z);
          CHECK(x < gx && y < gy && z < gz, "vblock range");
          ++seen[(size_t(z) * gy + y) * gx + x];
        }
        for (int s : seen) CHECK(s == 1, "vblock bijection");
      }
}

int main(int argc, char** argv) {
  if (argc >= 2 && !std::strcmp(argv[1], "dump")) {
    const int cases[][3] = {{544, 0, 170}, {416, 0, 170}, {2496, 0, 170}, {12628, 0, 170}, {5, 3, 7}, {96, 0, 13}};
    for (auto& cs : cases)
      for (int c = 0; c < 172; ++c) {
        int lo, hi;
        mega_range(cs[0], cs[1], cs[2], c, &lo, &hi);
        std::printf("range %d %d %d %d %d %d\n", cs[0], cs[1], cs[2], c, lo, hi);
      }
    const int seqs[][2] = {{3, 13}, {15, 13}, {2, 39}, {75, 13}, {9, 8}};
    for (auto& sq : seqs)
      for (int i = 0; i < sq[0]; ++i)
        for (int k = 0; k < sq[1]; ++k) std::printf("seq %d %d %d %d %d\n", sq[0], sq[1], i, k, mega_seq(sq[0], sq[1], i, k));
    return 0;
  }
  for (int items : {1, 5, 16, 96, 416, 544, 2496, 12628})
    for (int ncta : {1, 3, 13, 64, 170})
      for (int cta0 : {0, 2}) check_range(items, cta0, ncta, cta0 + ncta + 3);
  for (int nt : {1, 2, 3, 7, 8, 9, 15, 16, 17, 75})
    for (int nc : {1, 2, 8, 13, 39}) check_seq(nt, nc);
  for (int ks : {64, 104, 312}) check_offsets(ks);  // o / q|k|v|gate, gate|up, lm_head / down
  check_vblock();
  static_assert(MEGA_CH_BYTES % 16 == 0 && MEGA_CH_CODES == MEGA_CH_STEPS * 512, "chunk layout");
  static_assert(MEGA_THREADS == 256 && MEGA_TASK_WARPS * 32 == MEGA_THREADS, "one CTA of 8 task warps");
  if (fails) {
    std::fprintf(stderr, "%d failures\n", fails);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
