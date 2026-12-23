#!/usr/bin/env bash
# Cold prefill r12 on the GPU (ARCHITECTURE §6 "cold prefill r12"): MG_ATTN_FP8X 16 = 10 (prod) + half the softmax
# exps as an FMA-pipe polynomial (FlashAttention-4) + conditional o rescale (m moves only past +0.75 in log2 units);
# 17 = 10 + the polynomial only (bench / attribution). Own numerics (kref attn_prefill_fp8 fast + poly / cr), so the
# accuracy gates run, 16 next to 10.
# 1) the fp8 attention matrix (16 / 17 vs their krefs, chunked / two sequences / 4,096-key pieces exact, 16's key
# split == unsplit; every earlier variant as before), 2) --bench-cold v1 / 10 / 16 / 17 TFLOPS (others skipped),
# 3) --attn-prof (16 next to 10 at 128k), 4) cold TTFT through the engine at 256k / ~1M with 16, then with 10 (same
# window), 5) gates on the frozen prompts against the same bands: needle (256k) + kl8 (7 short prompts) + ~60k copy
# with 16, kl8 with 10, kl8long 16k / 64k / 128k (8 seeds) scoring 10 / 16 in one step. ~75 min.
# Prod compose stays MG_ATTN_FP8X=10, the code default 3.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1500 $py tests/gpu_kernels.py -k fp8 --dump logs/window_attn12_dump 2>&1 | tee logs/window_attn12_kernels.log \
  || echo 'fp8 matrix FAILED or timed out (see log)'
fail=$(grep -oE 'FAIL fp8x [0-9]+' logs/window_attn12_kernels.log | awk '{print $3}' | sort -u | paste -sd, - || true)
echo "matrix failures fp8x: ${fail:-none}"
MG_BENCH_FP8X_SKIP="1,2,3,4,5,6,7,8,9,11,12,13,14,15${fail:+,$fail}" timeout 1800 $py tests/gpu_kernels.py --bench-cold 2>&1 \
  | tee logs/window_attn12_bench.log || true
timeout 900 $py tests/gpu_kernels.py --attn-prof 2>&1 | tee logs/window_attn12_prof.log || true
case ",$fail," in *,16,*) echo 'fp8x 16 failed the matrix: no engine runs / gates for it'; exit 0 ;; esac
export MG_ATTN_FP8=1
for x in 16 10; do
  MG_ATTN_FP8X=$x MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 \
    | tee "logs/window_attn12_e2e$x.log" || true
  cp data/window_cold.json "data/window_attn12_cold$x.json" || true
done
MG_ATTN_FP8X=16 $py tests/gpu_window_a_engine.py -k needle kl8 copy --keep-going \
  --out data/window_attn12_engine16.json 2>&1 | tee logs/window_attn12_engine16.log || true
MG_ATTN_FP8X=10 $py tests/gpu_window_a_engine.py -k kl8 --keep-going \
  --out data/window_attn12_kl8_10.json 2>&1 | tee logs/window_attn12_kl8_10.log || true
MG_KL8LONG_FP8X=10,16 $py tests/gpu_window_a_engine.py -k kl8long --keep-going \
  --out data/window_attn12_kl8long.json 2>&1 | tee logs/window_attn12_kl8long.log || true
