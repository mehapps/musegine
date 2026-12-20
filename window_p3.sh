#!/usr/bin/env bash
# Perf round 3 on the GPU: kernel matrix (stop at the first failure; adds the coop / coop2 per-row split == coop),
# bench (round 1 / 2 sections, then round 3: coop vs coop2 sweep -> data/attn_variants.json, prefill 2,040 vs 2,048
# rows, PDL early / deep prefetch vs the round 3 defaults), engine profile (reads the new table; prefill at both chunk
# sizes), then the window A engine steps with 2,040-row chunks (chunked == whole: same tokens / KL as 2,048).
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
cp -n data/gpu_profile.json data/gpu_profile_p2.json 2>/dev/null || true
cp -n logs/gpu_profile.log logs/gpu_profile_p2.log 2>/dev/null || true
$py tests/gpu_kernels.py --dump logs/window_p3_dump 2>&1 | tee logs/window_p3_kernels.log
$py tests/gpu_kernels.py --bench 2>&1 | tee logs/window_p3_bench.log
$py tests/gpu_profile.py 2>&1 | tee logs/gpu_profile.log
MG_CHUNK=2040 $py tests/gpu_window_a_engine.py 2>&1 | tee logs/window_a_engine.log
