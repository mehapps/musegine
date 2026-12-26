#!/usr/bin/env bash
# Prefill perf r4 on the GPU (ARCHITECTURE §6 "prefill perf r4"). Exact: MG_GEMM_V2 6 (v2mb 5 stages + the hoisted-alpha
# epilogue), 7 / 8 (persistent v2p: one copy stream across a CTA's tiles + that epilogue, 5 / 6 stages), each == v2mb5
# == decode bit for bit. Code default stays MG_GEMM_V2=5 until this window picks.
# 1) the W4A4 matrix (every V2 switch == default at T 1..257 incl. ragged rows, prefill rows == decode alone), then
#    compute-sanitizer memcheck + racecheck over the small cases with every W4A4 prefill on v2p (MG_GEMM_V2=7),
# 2) --bench-gemm: gu / down at 2,040 rows, v2mb5 vs v2mb5h / v2p5 / v2p6 us + TFLOPS (each == old), the r4 forms ==
#    v2mb5 on the real shapes at 512 / 1,337 rows, suggested MG_GEMM_V2 (never a form that failed a bit check),
# 3) the prefill profile (2,040-row chunks at 0 / 32k / 128k), old (V2=5) vs suggested, 4) cold TTFT 64k / 256k old vs
#    suggested, 5) window A engine tokens / batched / prefill on the suggested form. ~40 min + loads.
# Optional, as root (GPU counters are admin-only here): `sudo bash window_prefill4.sh ncu` profiles the gu GEMM at 2,040
# rows, v2mb5 vs v2p5, with Nsight Compute --set full -> logs/ncu_gu_{v2mb5,v2p5}.{ncu-rep,txt}.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
export MG_ATTN_FP8=1 MG_ATTN_FP8X=10  # prod compose's attention (profile / cold / engine)
if [ "${1:-}" = ncu ]; then
  ncu=third_party/ncu/ncu
  owner=${SUDO_UID:-1000}:${SUDO_GID:-1000}
  for b in v2mb5 v2p5; do
    v=$([ $b = v2p5 ] && echo 7 || echo 5)
    echo "== ncu gu $b"
    MG_GEMM_V2=$v timeout 900 "$ncu" --set full --import-source yes -k "regex:w4a4_prefill2" --launch-skip 1 \
      --launch-count 1 -f -o "logs/ncu_gu_$b" $py tests/gpu_kernels.py --ncu-target gu 2>&1 | tail -3 || true
    if [ -f "logs/ncu_gu_$b.ncu-rep" ]; then
      "$ncu" --import "logs/ncu_gu_$b.ncu-rep" --page details > "logs/ncu_gu_$b.txt" 2>&1
      "$ncu" --import "logs/ncu_gu_$b.ncu-rep" --page raw --csv > "logs/ncu_gu_${b}_raw.csv" 2>&1
      grep -iE "Duration|Compute \(SM\) Throughput|L2 Cache Throughput|Issue Slots Busy|Registers Per|Stall" \
        "logs/ncu_gu_$b.txt" | head -16
    fi
  done
  chown -R "$owner" logs 2>/dev/null || true
  echo "ncu prefill4 done"
  exit 0
fi
timeout 1500 $py tests/gpu_kernels.py -k w4a4 --dump logs/window_prefill4_dump 2>&1 \
  | tee logs/window_prefill4_kernels.log || echo 'GEMM matrix FAILED or timed out (see log)'
MG_GEMM_V2=7 MG_GEMM_V2_FROM_GU=0 MG_GEMM_V2_FROM_DOWN=0 timeout 1500 $py tests/gpu_kernels.py --sanitize 2>&1 \
  | tail -40 | tee logs/window_prefill4_sanitize.log || true
timeout 1200 $py tests/gpu_kernels.py --bench-gemm 2>&1 | tee logs/window_prefill4_bench.log || true
v2=$($py -c "import json; print(json.load(open('data/gpu_bench_gemm.json')).get('suggested_v2', 5))" || echo 5)
case "$v2" in 6|7|8) ;; *) v2=5 ;; esac  # (only an r4 form or the current default)
grep -q '\[FAIL\]' logs/window_prefill4_kernels.log && { echo 'matrix failure: staying on MG_GEMM_V2=5'; v2=5; }
grep -q 'ERROR SUMMARY: [1-9]' logs/window_prefill4_sanitize.log && { echo 'sanitizer errors: MG_GEMM_V2=5'; v2=5; }
echo "suggested MG_GEMM_V2=$v2"
for b in old new; do
  vv=$([ $b = new ] && echo $v2 || echo 5)
  MG_GEMM_V2=$vv timeout 900 $py tests/gpu_profile.py --tag prefill4_$b -k prefill 2>&1 \
    | tee logs/gpu_profile_prefill4_$b.log || true
  MG_GEMM_V2=$vv MG_COLD_SIZES=65536,262144 MG_B_STEPS=cold timeout 900 $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_prefill4_cold_$b.log || true
  cp data/window_cold.json data/window_prefill4_cold_$b.json || true
done
MG_GEMM_V2=$v2 $py tests/gpu_window_a_engine.py -k tokens batched prefill --keep-going \
  --out data/window_prefill4_engine.json 2>&1 | tee logs/window_prefill4_engine.log || true
grep -h 'FAIL\|ALL PASS\|FAILED\|ERROR SUMMARY' logs/window_prefill4_kernels.log logs/window_prefill4_sanitize.log \
  logs/window_prefill4_bench.log logs/window_prefill4_engine.log | tail -24 || true
grep -h 'prefill perf r4\|suggested MG_GEMM_V2=' logs/window_prefill4_bench.log || true
for b in old new; do
  echo "== $b"
  grep -hiE 'chunk|ctx' logs/gpu_profile_prefill4_$b.log | grep -iE 'prefill' | head -6 || true
  grep -hiE 'ttft|cold' logs/window_prefill4_cold_$b.log | tail -4 || true
done
echo "window prefill4 done (suggested MG_GEMM_V2=$v2; code default unchanged)"
