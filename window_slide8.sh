#!/usr/bin/env bash
# Cold prefill r11 on the GPU (ARCHITECTURE §6 "cold prefill r11"): MG_ATTN_SLIDE8=1 (default off, a candidate) runs
# the sliding layers' prefill attention on the fp8 ping-pong kernel (prod variant 10 + SL: e4m3 Q x 8 / K x 4 / V,
# f16-accumulate QK^T, the window in the masks; kv8_ring_fill_kernel fills the e4m3 scratch from the ring + chunk
# scratch). Its own numerics (kref.attn_prefill_fp8 fast, window, G = 1), so the accuracy gates run.
# 1) the matrix: every fp8 case (global variants unchanged, incl. 10 == 7) + every sliding case + the slide8 case
# (vs kref, sequences alone == batched, chunked == whole, flag off / fallback == bf16 PF), 2) --bench-cold (sliding
# 2,040-row chunks at 0 / 32k / 128k: plain / cp.async / fp8 slide8; global rows for v1 / 7 / 10 only), 3) the
# prefill profile (2,040-row chunks at 0 / 32k / 128k, prod fp8x10) flag off / on, 4) cold TTFT 256k off / on,
# 5) gates on the frozen prompts against the same bands: needle (256k) + kl8 (7 short prompts; mode 1 = prod fp8x10 +
# slide8, the pass; mode 0 = bf16 global + slide8 alone) + ~60k copy (bf16 reference with slide8 off) with
# MG_ATTN_SLIDE8=1, then kl8long 16k / 64k / 128k (8 seeds) scoring 10 and 10s (= 10 + slide8). ~55 min.
# Prod compose unchanged (MG_ATTN_FP8X=10, slide8 off). Needs the extension built first (python setup.py build_ext
# --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1500 $py tests/gpu_kernels.py -k fp8 sliding --dump logs/window_slide8_dump 2>&1 \
  | tee logs/window_slide8_kernels.log || echo 'matrix FAILED or timed out (see log)'
fail=$(grep -oE 'FAIL fp8x [0-9]+' logs/window_slide8_kernels.log | awk '{print $3}' | sort -u | paste -sd, - || true)
echo "matrix failures fp8x: ${fail:-none}"
MG_BENCH_FP8X_SKIP="1,2,3,4,5,6,8,9,11,12,13,14,15" timeout 1800 $py tests/gpu_kernels.py --bench-cold 2>&1 \
  | tee logs/window_slide8_bench.log || true
if grep -qE '\[FAIL\] (slide8|MG_ATTN_SLIDE8)' logs/window_slide8_kernels.log || [ -n "$fail" ]; then
  echo 'slide8 (or a global fp8 variant) failed the matrix: no engine runs / gates'
  exit 0
fi
export MG_ATTN_FP8=1 MG_ATTN_FP8X=10
cp data/gpu_profile.json logs/gpu_profile_before_slide8.json
for s8 in 0 1; do
  MG_ATTN_SLIDE8=$s8 timeout 900 $py tests/gpu_profile.py -k prefill 2>&1 | tee logs/gpu_profile_slide8_$s8.log || true
  mv data/gpu_profile.json data/gpu_profile_slide8_$s8.json || true
done
cp logs/gpu_profile_before_slide8.json data/gpu_profile.json
for s8 in 0 1; do
  MG_ATTN_SLIDE8=$s8 MG_COLD_SIZES=262144 MG_B_STEPS=cold timeout 900 $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_slide8_cold_$s8.log || true
  cp data/window_cold.json data/window_slide8_cold_$s8.json || true
done
MG_ATTN_SLIDE8=1 $py tests/gpu_window_a_engine.py -k needle kl8 copy --keep-going \
  --out data/window_slide8_engine.json 2>&1 | tee logs/window_slide8_engine.log || true
MG_KL8LONG_FP8X=10,10s $py tests/gpu_window_a_engine.py -k kl8long --keep-going \
  --out data/window_slide8_kl8long.json 2>&1 | tee logs/window_slide8_kl8long.log || true
