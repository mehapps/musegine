#!/usr/bin/env bash
# Perf round 1 on the GPU: kernel matrix (stop at the first failure), old vs new bench, engine profile (new, then
# the old baseline's decode step), then the window A engine steps. Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
$py tests/gpu_kernels.py --dump logs/window_p1_dump 2>&1 | tee logs/window_p1_kernels.log
$py tests/gpu_kernels.py --bench 2>&1 | tee logs/window_p1_bench.log
$py tests/gpu_profile.py 2>&1 | tee logs/gpu_profile.log
$py tests/gpu_profile.py --old -k decode 2>&1 | tee logs/gpu_profile_old.log
$py tests/gpu_window_a_engine.py 2>&1 | tee logs/window_a_engine.log
