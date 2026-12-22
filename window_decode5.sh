#!/usr/bin/env bash
# Decode r5 on the GPU (ARCHITECTURE §6 "decode r5"): exact glue fusion of the decode step. q|k|v|gate GEMM +
# qkvg_post in one kernel (MG_QKVG_FUSE), the decode combine inside the coop attention kernels (MG_ATTN_FCOMB),
# block-per-thread act-quant in the post-attention norm (MG_GLUE_QBLK) and the residual read before the PDL wait
# (MG_POST_XPRE). Every switch defaults on; =0 restores round 4's kernels, bit for bit.
# 1) the full kernel matrix (new: 'qkvg fused GEMM + epilogue == two kernels', r5 fused-combine == combine kernel
#    on coop / coop2 / split / tree rows, glue with the r5 switches off), then compute-sanitizer memcheck + racecheck
#    over the small cases (the per-head / per-row arrival counters), 2) --bench-decode5 (r4 defaults vs r5 per
#    edge / layer, each switch off alone, r5 graph == old eager x3 layers), 3) the decode profile: r5 switches off
#    (--r4) vs r5 defaults, 4) window A engine kl / tokens / batched / drafter / decode, 5) window B concurrency +
#    spec (MG_SPEC_STATS=1). ~35 min + loads. Needs the extension built first (python setup.py build_ext --inplace,
#    CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 2400 $py tests/gpu_kernels.py --dump logs/window_decode5_dump 2>&1 | tee logs/window_decode5_kernels.log \
  || echo 'kernel matrix FAILED or timed out (see log)'
timeout 900 $py tests/gpu_kernels.py --sanitize 2>&1 | tail -40 | tee logs/window_decode5_sanitize.log || true
timeout 900 $py tests/gpu_kernels.py --bench-decode5 2>&1 | tee logs/window_decode5_bench.log || true
cp data/gpu_profile.json logs/gpu_profile_before_decode5.json
timeout 900 $py tests/gpu_profile.py --r4 -k decode tree 2>&1 | tee logs/gpu_profile_decode5_r4.log || true
timeout 900 $py tests/gpu_profile.py --tag decode_r5 -k decode tree trace 2>&1 | tee logs/gpu_profile_decode5.log || true
grep -h 'decode short B=\|decode 128k B=\|decode 1M B=\|plain decode' logs/gpu_profile_decode5*.log || true
$py tests/gpu_window_a_engine.py -k kl tokens batched drafter decode --keep-going --out data/window_decode5_engine.json \
  2>&1 | tee logs/window_decode5_engine.log || true
MG_SPEC_STATS=1 MG_B_STEPS=concurrency,spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_decode5_b.log || true
grep -h "tok/s (target\|tok/s aggregate\|grammar on\|context: spec on\|FAIL\|passed in" logs/window_decode5_b.log || true
