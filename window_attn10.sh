#!/usr/bin/env bash
# Cold prefill r10 on the GPU (ARCHITECTURE §6 "cold prefill r10"): MG_ATTN_FP8X 14 = 10 (prod) with the o rescale
# moved from the end of each softmax into the next turn (between its QK^T and its P V), 15 = 14 + the split fold
# moved there too. Both exact: == 10 == 7 bit for bit, so no accuracy gates.
# 1) the fp8 attention matrix (14 / 15 == 7: whole, chunked, two sequences in one call, 4,096-key pieces; every
# earlier variant as before), 2) --bench-cold for v1 / 7 / 10 / 14 / 15 (14 / 15 == 7 per context; the others
# skipped), 3) --attn-prof (14 / 15 next to 10 at 128k), 4) cold TTFT through the engine at 256k / ~1M with the
# fastest variant equal to 7 (suggested_fp8x_prod; 10's from window r9: 45.2 s / 393 s). ~25 min.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1200 $py tests/gpu_kernels.py -k fp8 --dump logs/window_attn10_dump 2>&1 | tee logs/window_attn10_kernels.log \
  || echo 'fp8 matrix FAILED or timed out (see log)'
fail=$(grep -oE 'FAIL fp8x [0-9]+' logs/window_attn10_kernels.log | awk '{print $3}' | sort -u | paste -sd, - || true)
echo "matrix failures fp8x: ${fail:-none}"
MG_BENCH_FP8X_SKIP="1,2,3,4,5,6,8,9,11,12,13${fail:+,$fail}" timeout 1800 $py tests/gpu_kernels.py --bench-cold 2>&1 \
  | tee logs/window_attn10_bench.log || true
timeout 900 $py tests/gpu_kernels.py --attn-prof 2>&1 | tee logs/window_attn10_prof.log || true
x=$($py -c "import json; print(json.load(open('data/gpu_bench_cold.json')).get('suggested_fp8x_prod', 10))" || echo 10)
echo "engine runs: MG_ATTN_FP8X=$x (fastest == 7)"
export MG_ATTN_FP8=1 MG_ATTN_FP8X=$x
MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 | tee logs/window_attn10_e2e.log || true
cp data/window_cold.json "data/window_attn10_cold$x.json" || true
