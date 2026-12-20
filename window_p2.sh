#!/usr/bin/env bash
# Perf round 2 on the GPU: kernel matrix (stop at the first failure; adds prefill v2 == v1, chunked == whole on v2,
# coop2 == coop1), old vs new bench (round 1 section, then round 1 vs round 2 with prefill TFLOPS and the deep
# prefetch sweep), engine profile (new, then round 1 = every round 2 switch off), then the window A engine steps.
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
$py tests/gpu_kernels.py --dump logs/window_p2_dump 2>&1 | tee logs/window_p2_kernels.log
$py tests/gpu_kernels.py --bench 2>&1 | tee logs/window_p2_bench.log
$py tests/gpu_profile.py 2>&1 | tee logs/gpu_profile.log
$py tests/gpu_profile.py --r1 -k decode prefill 2>&1 | tee logs/gpu_profile_r1.log
$py tests/gpu_window_a_engine.py 2>&1 | tee logs/window_a_engine.log
