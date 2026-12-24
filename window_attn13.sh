#!/usr/bin/env bash
# Cold prefill r13 on the GPU (ARCHITECTURE §6 "cold prefill r13"): MG_ATTN_FP8X 18 = 10 (prod) on three warpgroups
# (12 warps, turns in a ring), == 10 == 7 bit for bit, so no accuracy gates; a 256k needle as an engine sanity check.
# 1) the fp8 attention matrix (18 == 7 on 12-row and 8-row CTAs: whole / chunked / two sequences / 4,096-key pieces,
# 18's key-split fallback; every earlier variant as before), 2) --bench-cold 10 vs 18 TFLOPS at 0 / 32k / 128k / 256k
# / 512k (others skipped; 18 == 7 checked per context), 3) as root only: Nsight Compute on the 128k launch of 10 and of
# 18 (logs/ncu_pp128k_x10 / _x18 .ncu-rep + .txt + _raw.csv + _src.csv), 4) cold TTFT through the engine at 256k /
# ~1M with 18, then with 10 (same window), 5) needle (256k) with 18. ~45 min (+~10 with ncu).
# Prod compose stays MG_ATTN_FP8X=10, the code default 3.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh
# (as root, e.g. sudo -E bash window_attn13.sh, for step 3; outputs are chowned back).
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
ncu=third_party/ncu/ncu
owner=${SUDO_UID:-$(id -u)}:${SUDO_GID:-$(id -g)}
mkdir -p logs data
timeout 1500 $py tests/gpu_kernels.py -k fp8 --dump logs/window_attn13_dump 2>&1 | tee logs/window_attn13_kernels.log \
  || echo 'fp8 matrix FAILED or timed out (see log)'
fail=$(grep -oE 'FAIL fp8x [0-9]+' logs/window_attn13_kernels.log | awk '{print $3}' | sort -u | paste -sd, - || true)
echo "matrix failures fp8x: ${fail:-none}"
MG_BENCH_FP8X_SKIP="1,2,3,4,5,6,7,8,9,11,12,13,14,15,16,17${fail:+,$fail}" timeout 1800 $py tests/gpu_kernels.py \
  --bench-cold 2>&1 | tee logs/window_attn13_bench.log || true
cp data/gpu_bench_cold.json data/window_attn13_bench.json 2>/dev/null || true
if [ "$(id -u)" = 0 ] && [ -x "$ncu" ]; then
  for x in 10 18; do
    echo "== ncu pp128k fp8x $x"
    MG_NCU_FP8X=$x MG_KV8_MB=128 timeout 900 "$ncu" --set full --import-source yes -k regex:attn_prefill8pp_kernel \
      --launch-skip 1 --launch-count 1 -f -o "logs/ncu_pp128k_x$x" $py tests/gpu_kernels.py --ncu-target pp128k 2>&1 \
      | tail -3 || true
    if [ -f "logs/ncu_pp128k_x$x.ncu-rep" ]; then
      "$ncu" --import "logs/ncu_pp128k_x$x.ncu-rep" --page details > "logs/ncu_pp128k_x$x.txt" 2>&1
      "$ncu" --import "logs/ncu_pp128k_x$x.ncu-rep" --page raw --csv > "logs/ncu_pp128k_x${x}_raw.csv" 2>&1
      "$ncu" --import "logs/ncu_pp128k_x$x.ncu-rep" --page source --csv --print-source sass \
        > "logs/ncu_pp128k_x${x}_src.csv" 2>&1
      grep -iE "Duration|Compute \(SM\) Throughput|Issue Slots Busy|Registers Per|Achieved Occupancy|Tensor is" \
        "logs/ncu_pp128k_x$x.txt" | head -12
    fi
  done
else
  echo 'ncu step skipped (not root)'
fi
case ",$fail," in *,18,*) echo 'fp8x 18 failed the matrix: no engine runs for it'; chown -R "$owner" logs data; exit 0 ;; esac
export MG_ATTN_FP8=1
for x in 18 10; do
  MG_ATTN_FP8X=$x MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 \
    | tee "logs/window_attn13_e2e$x.log" || true
  cp data/window_cold.json "data/window_attn13_cold$x.json" || true
done
MG_ATTN_FP8X=18 $py tests/gpu_window_a_engine.py -k needle --keep-going \
  --out data/window_attn13_engine18.json 2>&1 | tee logs/window_attn13_engine18.log || true
chown -R "$owner" logs data musegine_ext 2>/dev/null || true
echo "window attn13 done"
