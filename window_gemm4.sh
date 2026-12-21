#!/usr/bin/env bash
# Prefill perf r2 on the GPU (ARCHITECTURE §6 "prefill perf r2": w4a4_prefill2, 256-row x 128-token CTA tiles,
# MG_GEMM_V2 1 = 4 stages, 2 = 6 stages, 0 = the v1 kernels): the W4A4 GEMM matrix (every switch incl. v2 == default
# bit for bit, prefill rows == decode alone; stops on failure), --bench-gemm (old / new / occ2 / v2 / v2s6 us and
# TFLOPS, each == old; prints the suggested MG_GEMM_V2), the profiler's prefill chunks with that v2 and prod's
# attention (fp8 v2; -> data/gpu_profile_gemm4.json, data/gpu_profile.json kept), then the window A engine steps with
# 2,040-row chunks and that v2. Needs the extension built first (python setup.py build_ext --inplace, CPU). ~20 min.
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
$py tests/gpu_kernels.py -k w4a4 --dump logs/window_gemm4_dump 2>&1 | tee logs/window_gemm4_kernels.log
$py tests/gpu_kernels.py --bench-gemm 2>&1 | tee logs/window_gemm4_bench.log
v2=$($py -c "import json; print(json.load(open('data/gpu_bench_gemm.json')).get('suggested_v2', 0))")
echo "MG_GEMM_V2=$v2"
if [ "$v2" = 0 ]; then echo 'v2 not faster than occ2: stopping before the profile / engine steps'; exit 0; fi
export MG_GEMM_V2=$v2
cp data/gpu_profile.json logs/gpu_profile_before_gemm4.json
MG_ATTN_FP8=1 MG_ATTN_FP8X=1 $py tests/gpu_profile.py -k prefill 2>&1 | tee logs/gpu_profile_gemm4.log || true
mv data/gpu_profile.json data/gpu_profile_gemm4.json
cp logs/gpu_profile_before_gemm4.json data/gpu_profile.json
MG_CHUNK=2040 $py tests/gpu_window_a_engine.py 2>&1 | tee logs/window_gemm4_engine.log
