#!/usr/bin/env bash
# Prefill perf on the GPU (ARCHITECTURE §6 "prefill perf": MG_GEMM_RASTER token-major grid, MG_GEMM_OCC2 two CTAs
# per SM): GEMM kernel matrix (every switch == default bit for bit, prefill rows == decode alone; stop on failure),
# --bench-gemm (gu / down / q|k|v|gate / o at 2,040 rows: old vs new vs occ2, TFLOPS, == old; prints the suggested
# MG_GEMM_OCC2), the profiler's prefill step (2,048 / 2,040 rows at 0 / 32k / 128k; the previous profile kept as
# data/gpu_profile_pf0.json), then the window A engine steps with 2,040-row chunks. Needs the extension built first
# (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
cp -n data/gpu_profile.json data/gpu_profile_pf0.json 2>/dev/null || true
cp -n logs/gpu_profile.log logs/gpu_profile_pf0.log 2>/dev/null || true
$py tests/gpu_kernels.py -k w4a4 w4a16 --dump logs/window_pf_dump 2>&1 | tee logs/window_pf_kernels.log
$py tests/gpu_kernels.py --bench-gemm 2>&1 | tee logs/window_pf_bench.log
MG_GEMM_OCC2=3 $py tests/gpu_profile.py -k prefill 2>&1 | tee logs/gpu_profile_occ2.log
$py tests/gpu_profile.py -k prefill 2>&1 | tee logs/gpu_profile.log
MG_CHUNK=2040 $py tests/gpu_window_a_engine.py 2>&1 | tee logs/window_a_engine.log
