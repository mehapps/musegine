#!/usr/bin/env bash
# Decode r6 on the GPU (ARCHITECTURE §6 "decode r6"): cross-kernel L2 prefetch links (MG_XPF: 0 off, 1 pre-wait links =
# code default, 2 + tail links), with and without the warp-specialized W4A16 kernel (MG_GEMM_WS). Hints only: every
# config gives the same bits. 1) the GEMM matrix (xpf pre-wait / tail / hint 0 == default per decode config) + the
# decode / graph cases, 2) --bench-decode6 (GEMM TB/s alone, down / gu CTA shape x prefetch depth, the edit's cost,
# the o -> gu edge and 4-layer chains per config, chain x2ws graph == xpf off eager), 3) the decode profile short /
# 128k / 1M x B = 1 / 4: MG_XPF=0 vs default vs MG_XPF=2 MG_GEMM_WS=1, 4) window A engine tokens / batched / decode
# (default, then x2ws tokens / batched), 5) window B spec. ~30 min + loads. Needs the extension built first (python
# setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1800 $py tests/gpu_kernels.py -k w4a4 w4a16 'decode' 'graph' --dump logs/window_decode6_dump 2>&1 \
  | tee logs/window_decode6_kernels.log || echo 'kernel matrix FAILED or timed out (see log)'
timeout 900 $py tests/gpu_kernels.py --bench-decode6 2>&1 | tee logs/window_decode6_bench.log || true
cp data/gpu_profile.json logs/gpu_profile_before_decode6.json
MG_XPF=0 timeout 900 $py tests/gpu_profile.py --tag decode6_off -k decode 2>&1 | tee logs/gpu_profile_decode6_off.log || true
timeout 900 $py tests/gpu_profile.py --tag decode6 -k decode trace 2>&1 | tee logs/gpu_profile_decode6.log || true
MG_XPF=2 MG_GEMM_WS=1 timeout 900 $py tests/gpu_profile.py --tag decode6_x2ws -k decode 2>&1 \
  | tee logs/gpu_profile_decode6_x2ws.log || true
grep -h 'decode short B=\|decode 128k B=\|decode 1M B=' logs/gpu_profile_decode6*.log || true
$py tests/gpu_window_a_engine.py -k tokens batched decode --keep-going --out data/window_decode6_engine.json \
  2>&1 | tee logs/window_decode6_engine.log || true
MG_XPF=2 MG_GEMM_WS=1 $py tests/gpu_window_a_engine.py -k tokens batched decode --keep-going \
  --out data/window_decode6_engine_x2ws.json 2>&1 | tee logs/window_decode6_engine_x2ws.log || true
MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_decode6_b.log || true
grep -h "tok/s (target\|tok/s aggregate\|context: spec on\|FAIL\|passed in" logs/window_decode6_b.log || true
