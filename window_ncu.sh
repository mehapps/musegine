#!/usr/bin/env bash
# Cold prefill r4: a measured breakdown of the prefill hot kernels (ARCHITECTURE §6 "cold prefill r4").
# 1) Nsight Compute (third_party/ncu, gitignored: the CUDA 13.2 redist nsight_compute 2026.1.0.9 tarball), --set full
#    (stall reasons / warp-state sampling, tensor-pipe utilisation, smem / L2 throughput, source counters) on one launch
#    each of: the fp8 ping-pong global prefill attention at 128k (MG_ATTN_FP8X=3, one key piece), the sliding prefill
#    attention at 32k, the W4A4 gate|up prefill GEMM and the bf16-activation q|k|v|gate prefill GEMM (2,040 rows) ->
#    logs/ncu_<target>.ncu-rep + .txt (details page) + _raw.csv. Needs GPU performance counters for non-root users:
#    the driver here has RmProfilingAdminOnly: 1 (NVreg_RestrictProfilingToAdminUsers=1), so as a plain user ncu fails
#    with ERR_NVGPUCTRPERM; the step is skipped unless the counters are open (or this runs as root).
# 2) Always: the clock()-instrumented attention kernels (MG_ATTN_PROF=1, gpu_kernels.py --attn-prof): per-phase SM
#    cycles per warp per sub-chunk for the ping-pong (128k) and sliding (32k) kernels -> data/gpu_attn_prof.json.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). ~3 min without ncu, ~15 with.
# Run it through ../qwengine/deploy/window.sh.
set -uo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
ncu=third_party/ncu/ncu
mkdir -p logs
restricted=$(sed -n 's/^RmProfilingAdminOnly: *//p' /proc/driver/nvidia/params 2>/dev/null || echo 1)
if [ "$(id -u)" != 0 ] && [ "$restricted" != 0 ]; then
  echo "ncu SKIPPED: GPU counters are admin-only (RmProfilingAdminOnly: $restricted, uid $(id -u))"
elif [ ! -x "$ncu" ]; then
  echo "ncu SKIPPED: $ncu missing"
else
  declare -A kern=([pp128k]=attn_prefill8pp_kernel [slide32k]=attn_prefill_kernel [gu]=w4a4_prefill [qkvg]=w4a16_prefill)
  for t in pp128k slide32k gu qkvg; do
    echo "== ncu $t (${kern[$t]})"
    MG_KV8_MB=128 timeout 900 "$ncu" --set full --import-source yes -k "regex:${kern[$t]}" --launch-skip 1 \
      --launch-count 1 -f -o "logs/ncu_$t" $py tests/gpu_kernels.py --ncu-target "$t" 2>&1 | tail -5
    if [ -f "logs/ncu_$t.ncu-rep" ]; then
      "$ncu" --import "logs/ncu_$t.ncu-rep" --page details > "logs/ncu_$t.txt" 2>&1
      "$ncu" --import "logs/ncu_$t.ncu-rep" --page raw --csv > "logs/ncu_${t}_raw.csv" 2>&1
      grep -iE "Duration|SM Frequency|Compute \(SM\) Throughput|Tensor|Issue Slots Busy|Stall|Shared|L2 Cache Throughput|Registers|Achieved Occupancy" \
        "logs/ncu_$t.txt" | head -40
    fi
  done
fi
timeout 600 $py tests/gpu_kernels.py --attn-prof 2>&1 | tee logs/window_ncu_prof.log
