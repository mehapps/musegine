#!/usr/bin/env bash
# Spec perf on the GPU (ARCHITECTURE §8 "spec perf" / "tree spec"), round 4: tree speculation.
# 1. kernel cases: the tree verify cases (tmask rows == the W = 1 decode of each row's path, bit for bit: global on
#    coop / coop2 / their split / with the verify kernel on, sliding across a ring wrap; linear masks == no tmask)
#    and the decode-attention / qkvg_post regressions (the coop kernels and qkvg_post changed);
# 2. window B's spec step (spec on == off greedy + seeded per category, batched B = 2..8 == alone, a 128k prompt;
#    per-round accounting, MG_SPEC_STATS=1) with trees of 15 nodes (the default), then linear drafts (MG_TREE=0) and
#    31-node trees (MG_TREE=31) for the comparison; concurrency (batched == alone, spec off / on) with the default.
# Needs the extension rebuilt (python setup.py build_ext --inplace, CPU: csrc changed). Run it through
# ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
$py tests/gpu_kernels.py -k "attn tree verify" "attn global decode" "attn sliding decode" "qkvg_post" 2>&1 \
  | tee logs/window_spec4_kernels.log
MG_TREE=15 MG_SPEC_STATS=1 MG_B_STEPS=concurrency,spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec4_tree15.log
MG_TREE=0 MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec4_linear.log
MG_TREE=31 MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec4_tree31.log
grep -h "tok/s (target\|tok/s aggregate\|context: spec on\|FAIL\|passed in" logs/window_spec4_*.log || true
