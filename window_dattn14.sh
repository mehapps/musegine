#!/usr/bin/env bash
# Decode attn r14 on the GPU (ARCHITECTURE §6 "decode attn r14"): coop3's r14 body (MG_ATTN_COOP3_R14=1; default 0 =
# the r6 body, same bits): own-warp stages (no "stage landed" barrier), K mma fragments built in registers from the
# raw codes (no K tile, no "K in" barrier), hardware e2m1 / e4m3 -> bf16 cvts; 2 CTA barriers a sub-chunk, not 4.
# 1) kernel matrix: global decode (r14 == coop at CTA counts 1 / 2 / 3 / 7 / 40 / auto, twice, split with coop, with
#    the verify kernel, layer-major; 128k / 512k / 1M single rows, ragged B = 3 / 4, r14 in a CUDA graph x3), tree
#    verify rows, CUDA graph; then compute-sanitizer memcheck + racecheck over the small cases with every coop3 call on
#    the r14 body, 2) --bench-dattn (old = mode 3, r6 = coop3 default, new = r14; new == r6 == coop per point),
#    3) the coop3 phase profile, r6 vs r14 body (1-layer and the engine's 13-layer pool), 4) the decode profile
#    (short / 128k / 1M x B = 1 / 4) r6 vs r14, 5) window A engine tokens / batched / decode on r14. ~45 min + loads.
# Optional, as root (GPU counters are admin-only here): `sudo bash window_dattn14.sh ncu` profiles coop3 r6 vs r14 at
# 1M B = 1 and 512k B = 4 (13-layer pool) with Nsight Compute --set full -> logs/ncu_dattn*_{r6,r14}.{ncu-rep,txt}.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
if [ "${1:-}" = ncu ]; then
  ncu=third_party/ncu/ncu
  owner=${SUDO_UID:-1000}:${SUDO_GID:-1000}
  for b in r6 r14; do
    for t in dattn1m dattn512k4; do
      echo "== ncu $t $b"
      MG_ATTN_COOP3_R14=$([ $b = r14 ] && echo 1 || echo 0) timeout 900 "$ncu" --set full --import-source yes \
        -k regex:attn_coop3_kernel --launch-skip 1 --launch-count 1 -f -o "logs/ncu_${t}_$b" \
        $py tests/gpu_kernels.py --ncu-target "$t" 2>&1 | tail -3 || true
      if [ -f "logs/ncu_${t}_$b.ncu-rep" ]; then
        "$ncu" --import "logs/ncu_${t}_$b.ncu-rep" --page details > "logs/ncu_${t}_$b.txt" 2>&1
        "$ncu" --import "logs/ncu_${t}_$b.ncu-rep" --page raw --csv > "logs/ncu_${t}_${b}_raw.csv" 2>&1
        grep -iE "Duration|DRAM Throughput|Memory Throughput|Issue Slots Busy|Registers Per|Achieved Occupancy|Stall|Shared Memory" \
          "logs/ncu_${t}_$b.txt" | head -24
      fi
    done
  done
  chown -R "$owner" logs 2>/dev/null || true
  echo "ncu dattn14 done"
  exit 0
fi
timeout 3000 $py tests/gpu_kernels.py -k 'attn global decode' 'attn tree verify' 'CUDA graph' \
  --dump logs/window_dattn14_dump 2>&1 | tee logs/window_dattn14_kernels.log || echo 'kernel matrix FAILED or timed out (see log)'
MG_ATTN_COOP3_R14=1 timeout 900 $py tests/gpu_kernels.py --sanitize 2>&1 | tail -40 | tee logs/window_dattn14_sanitize.log || true
timeout 1500 $py tests/gpu_kernels.py --bench-dattn 2>&1 | tee logs/window_dattn14_bench.log || true
timeout 900 $py tests/gpu_kernels.py --attn-prof-decode 2>&1 | tee logs/window_dattn14_prof.log || true
timeout 900 $py tests/gpu_profile.py --tag dattn14_r6 -k decode 2>&1 | tee logs/gpu_profile_dattn14_r6.log || true
MG_ATTN_COOP3_R14=1 timeout 900 $py tests/gpu_profile.py --tag dattn14_r14 -k decode 2>&1 | tee logs/gpu_profile_dattn14_r14.log || true
MG_ATTN_COOP3_R14=1 $py tests/gpu_window_a_engine.py -k tokens batched decode --keep-going \
  --out data/window_dattn14_engine.json 2>&1 | tee logs/window_dattn14_engine.log || true
grep -h 'FAIL\|ALL PASS\|FAILED\|ERROR SUMMARY' logs/window_dattn14_kernels.log logs/window_dattn14_sanitize.log \
  logs/window_dattn14_bench.log logs/window_dattn14_engine.log | tail -20 || true
grep -h 'r14 vs r6' logs/window_dattn14_bench.log || true
for b in r6 r14; do echo "== decode profile $b"; grep -h 'decode short B=\|decode 128k B=\|decode 1M B=' logs/gpu_profile_dattn14_$b.log || true; done
