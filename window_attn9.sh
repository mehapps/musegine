#!/usr/bin/env bash
# Cold prefill r9 on the GPU (ARCHITECTURE §6 "cold prefill r9"): MG_ATTN_FP8X 13 = 10 (prod) + P V with f16
# accumulators per 64-key sub-chunk (kref attn_prefill_fp8 fast_pv: its own numerics, so the accuracy gates run).
# 1) the fp8 attention matrix (13 vs kref fast_pv + chunked / two sequences / 4,096-key pieces exact, the bf16
# contract within 1.1x of mode 1; every earlier variant as before), 2) --bench-cold for v1 / 3 / 7 / 10 / 13 (the
# others skipped to save time), 3) --attn-prof (13 next to 3 / 7 / 10 at 128k), 4) cold TTFT through the engine at
# 256k / ~1M with 13 (10's from window r8: 45.4 s / 395 s), 5) gates on the frozen prompts against the same bands:
# needle (256k) + kl8 (7 short prompts) + ~60k copy with 13, kl8 with 10 (same bits as 7), kl8long 16k / 64k / 128k
# (8 seeds) scoring 3 / 10 / 13 in one step. ~65 min. Prod compose stays MG_ATTN_FP8X=10, the code default 3.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1200 $py tests/gpu_kernels.py -k fp8 --dump logs/window_attn9_dump 2>&1 | tee logs/window_attn9_kernels.log \
  || echo 'fp8 matrix FAILED or timed out (see log)'
fail=$(grep -oE 'FAIL fp8x [0-9]+' logs/window_attn9_kernels.log | awk '{print $3}' | sort -u | paste -sd, - || true)
echo "matrix failures fp8x: ${fail:-none}"
MG_BENCH_FP8X_SKIP="1,2,4,5,6,8,9,11,12${fail:+,$fail}" timeout 1800 $py tests/gpu_kernels.py --bench-cold 2>&1 \
  | tee logs/window_attn9_bench.log || true
timeout 900 $py tests/gpu_kernels.py --attn-prof 2>&1 | tee logs/window_attn9_prof.log || true
case ",$fail," in *,13,*) echo 'fp8x 13 failed the matrix: no engine runs / gates for it'; exit 0 ;; esac
export MG_ATTN_FP8=1
MG_ATTN_FP8X=13 MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 \
  | tee logs/window_attn9_e2e.log || true
cp data/window_cold.json data/window_attn9_cold13.json || true
MG_ATTN_FP8X=13 $py tests/gpu_window_a_engine.py -k needle kl8 copy --keep-going \
  --out data/window_attn9_engine13.json 2>&1 | tee logs/window_attn9_engine13.log || true
MG_ATTN_FP8X=10 $py tests/gpu_window_a_engine.py -k kl8 --keep-going \
  --out data/window_attn9_kl8_10.json 2>&1 | tee logs/window_attn9_kl8_10.log || true
MG_KL8LONG_FP8X=3,10,13 $py tests/gpu_window_a_engine.py -k kl8long --keep-going \
  --out data/window_attn9_kl8long.json 2>&1 | tee logs/window_attn9_kl8long.log || true
