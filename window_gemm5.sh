#!/usr/bin/env bash
# Prefill perf r3 on the GPU (ARCHITECTURE §6 "prefill perf r3"). Exact: MG_GEMM_V2 3 (two k-steps per stage x 2
# stages), 4 / 5 (mbarrier pipeline, no CTA barrier in the mainloop, 4 / 5 stages), each == v2 == decode bit for bit.
# New numerics, default off: MG_PROJ_FP8=1 (q|k|v|gate / o_proj prefill rows with e4m3 activations, kref.gemm_w4a16_x8).
# 1) the W4A4 matrix (every V2 switch == default, prefill rows == decode alone) + the w4a16x8 cases (act_quant8 ==
# kref bit for bit, GEMM vs kref, row alone == batched, rel rms vs W4A16), 2) --bench-gemm (old / occ2 / v2 / v2s6 /
# v2k2 / v2mb4 / v2mb5 us + TFLOPS, each == old; qkvg / o W4A16 vs MG_PROJ_FP8; suggested MG_GEMM_V2; occ2 vs v2 at
# T = 64..2040 -> suggested MG_GEMM_V2_FROM_GU / _DOWN, the rows from which v2 runs: engine.py's MG_GEMM_V2_DECODE
# capture override becomes unnecessary once ops_gemm.cu dispatches by T), 3) the
# prefill profile (2,040-row chunks at 0 / 32k / 128k, prod attention fp8x10) with that V2, flag off and on, 4) cold
# TTFT 256k off / on, 5) the accuracy gates for MG_PROJ_FP8=1 on the frozen prompts (decode untouched): needle 256k +
# kl8 (7 short prompts, 8-seed CPU band: mode 0 = bf16 attention + e4m3 proj alone, mode 1 = prod fp8x10 + e4m3
# proj, the pass) + ~60k copy (bf16 reference with the flag off), then kl8long 16k / 64k / 128k (8 seeds) scoring
# fp8x10 and fp8x10 + e4m3 proj against the same bf16 band. ~45 min. Prod compose unchanged (MG_GEMM_V2 code default 1).
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1500 $py tests/gpu_kernels.py -k w4a4 w4a16x8 --dump logs/window_gemm5_dump 2>&1 \
  | tee logs/window_gemm5_kernels.log || echo 'GEMM matrix FAILED or timed out (see log)'
timeout 900 $py tests/gpu_kernels.py --bench-gemm 2>&1 | tee logs/window_gemm5_bench.log || true
v2=$($py -c "import json; print(json.load(open('data/gpu_bench_gemm.json')).get('suggested_v2', 1))" || echo 1)
[ "$v2" = 0 ] && v2=1  # (v1 is not the code default any more)
fgu=$($py -c "import json; print(json.load(open('data/gpu_bench_gemm.json')).get('suggested_v2_from_gu', 512))" || echo 512)
fdn=$($py -c "import json; print(json.load(open('data/gpu_bench_gemm.json')).get('suggested_v2_from_down', 1024))" || echo 1024)
echo "MG_GEMM_V2=$v2 MG_GEMM_V2_FROM_GU=$fgu MG_GEMM_V2_FROM_DOWN=$fdn"
export MG_GEMM_V2=$v2 MG_GEMM_V2_FROM_GU=$fgu MG_GEMM_V2_FROM_DOWN=$fdn MG_ATTN_FP8=1 MG_ATTN_FP8X=10
cp data/gpu_profile.json logs/gpu_profile_before_gemm5.json
for p8 in 0 1; do
  MG_PROJ_FP8=$p8 timeout 900 $py tests/gpu_profile.py -k prefill 2>&1 | tee logs/gpu_profile_gemm5_p8$p8.log || true
  mv data/gpu_profile.json data/gpu_profile_gemm5_p8$p8.json || true
done
cp logs/gpu_profile_before_gemm5.json data/gpu_profile.json
for p8 in 0 1; do
  MG_PROJ_FP8=$p8 MG_COLD_SIZES=262144 MG_B_STEPS=cold timeout 900 $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_gemm5_cold_p8$p8.log || true
  cp data/window_cold.json data/window_gemm5_cold_p8$p8.json || true
done
grep -q '\[FAIL\] w4a16x8' logs/window_gemm5_kernels.log \
  && { echo 'w4a16x8 cases failed: no accuracy gates for MG_PROJ_FP8'; exit 0; }
MG_PROJ_FP8=1 $py tests/gpu_window_a_engine.py -k needle kl8 copy --keep-going \
  --out data/window_gemm5_engine_p8.json 2>&1 | tee logs/window_gemm5_engine_p8.log || true
MG_KL8LONG_FP8X=10,10p $py tests/gpu_window_a_engine.py -k kl8long --keep-going \
  --out data/window_gemm5_kl8long.json 2>&1 | tee logs/window_gemm5_kl8long.log || true
