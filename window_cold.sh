#!/usr/bin/env bash
# Cold prefill on the GPU (ARCHITECTURE §6 "cold prefill"): the fp8 attention matrix (v2 == the first fp8 kernel bit
# for bit: whole, chunked, two sequences in one call, 4,096-key pieces), --bench-cold (MMA peaks per kind; fp8 v1 vs
# v2 / v2 pipelined TFLOPS at 0 / 32k / 128k / 256k / 512k; picks MG_ATTN_FP8X), the profiler's prefill chunks with
# fp8 on (-> data/gpu_profile_cold.json; data/gpu_profile.json kept), the 2 x 256k needles end to end, then cold
# prompts through the engine: TTFT at 64k / 256k / 512k / ~1M with fp8 v2, and 64k / 256k with the first fp8 kernel
# (-> data/window_cold.json). v2's bits equal v1's, so the fp8 accuracy gates (window_fp8.sh) need no re-run.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). ~35 min. Run it through
# ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
$py tests/gpu_kernels.py -k fp8 --dump logs/window_cold_dump 2>&1 | tee logs/window_cold_kernels.log \
  || echo 'fp8 matrix FAILED (see log); the bench only picks v2 variants that equal v1'
$py tests/gpu_kernels.py --bench-cold 2>&1 | tee logs/window_cold_bench.log || true
x=$($py -c "import json; print(json.load(open('data/gpu_bench_cold.json')).get('suggested_fp8x', 0))" || echo 0)
echo "MG_ATTN_FP8X=$x"
export MG_ATTN_FP8=1 MG_ATTN_FP8X=$x
cp data/gpu_profile.json logs/gpu_profile_before_cold.json
$py tests/gpu_profile.py -k prefill 2>&1 | tee logs/gpu_profile_cold.log || true
mv data/gpu_profile.json data/gpu_profile_cold.json
cp logs/gpu_profile_before_cold.json data/gpu_profile.json
$py tests/gpu_window_a_engine.py -k needle --keep-going --out data/window_cold_engine.json 2>&1 \
  | tee logs/window_cold_engine.log || true
MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 | tee logs/window_cold_e2e.log || true
MG_ATTN_FP8X=0 MG_COLD_SIZES=65536,262144 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 \
  | tee logs/window_cold_e2e_v1.log || true
cat data/window_cold.json
