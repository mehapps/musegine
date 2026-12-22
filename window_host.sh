#!/usr/bin/env bash
# Host + tools spec on the GPU (ARCHITECTURE §8 "host + tools spec"): window B's concurrency and spec steps with the
# per-step host phases (MG_STEP_STATS=1: propose / prep / launch / stage / wait / feed / extend / poll + scheduler gap,
# per (prefill riding along, B)) and the per-round spec accounting (MG_SPEC_STATS=1).
#   concurrency: B = 1 / 2 / 4 / 8 aggregate (rate(): includes the other requests' staggered 2k prefills) and the
#                steady decode rate (steps with all B decoding), batched == alone spec off / on;
#   spec:        code / prose / tools / reasoning + the constrained cases call (forced tool call) and json
#                (json_schema): spec on == off greedy + seeded (grammar requests now verify trees over their grammar
#                states, with jump-forward drafts), batched B = 2..8, a 128k prompt.
# Round 2 found decode verify buckets (T = 64 / 128) slow on GEMM v2; ops_gemm.cu now picks v1 + OCC2 below MG_GEMM_V2_FROM_* rows (r3).
# avoids the 256 x 128-tile prefill v2 GEMM (window host: spec B4 458 -> 388, B8 566 -> 514). No csrc change; rebuild
# first anyway if csrc changed since the last build (python setup.py build_ext --inplace). Run it through ../qwengine/deploy/window.sh (~6 min + load).
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
MG_SPEC_STATS=1 MG_STEP_STATS=1 MG_B_STEPS=concurrency,spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_host_b.log
grep -h "tok/s (target\|tok/s aggregate\|grammar on\|context: spec on\|dec B=\|FAIL\|passed in" logs/window_host_b.log || true
