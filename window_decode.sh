#!/usr/bin/env bash
# Decode r4 on the GPU (ARCHITECTURE §6 "decode r4"): the warp-specialized W4A16 decode GEMM (q|k|v|gate, o_proj and
# the drafter's 16-row GEMMs, MG_GEMM_WS) + the combine's early release of o_proj (MG_PDL_EARLY_COMB=2), and the
# tree size by batch (spec.tree_size: 31 nodes at B = 1 below ~9k keys, else 15).
# 1) the full kernel matrix (w4a16 cases: ws == decode bit for bit at T <= 16, MG_GEMM_WS=0 == default, vs kref),
#    then compute-sanitizer memcheck + racecheck over the small cases (the ws named-barrier ring, 6 stage uses),
# 2) --bench-decode (round 3 vs r4 per GEMM / edge / layer, r4 deep 16 MB / combine release 1 / ws off A/Bs, layer
#    r4 graph == old eager), 3) the decode profile: round 3 (--r3) vs r4 defaults, then r4 + MG_L2_PF_DEEP_MB=16 and
#    r4 + MG_PDL_EARLY_COMB=1, 4) window A engine kl / tokens / batched / drafter / decode, 5) window B concurrency +
#    spec with MG_SPEC_STATS=1 (spec on == off gates, tree 31 at B = 1). ~40 min + loads. Needs the extension built
#    first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 2400 $py tests/gpu_kernels.py --dump logs/window_decode_dump 2>&1 | tee logs/window_decode_kernels.log \
  || echo 'kernel matrix FAILED or timed out (see log)'
timeout 900 $py tests/gpu_kernels.py --sanitize 2>&1 | tail -40 | tee logs/window_decode_sanitize.log || true  # (racecheck: ws barriers)
timeout 900 $py tests/gpu_kernels.py --bench-decode 2>&1 | tee logs/window_decode_bench.log || true
cp data/gpu_profile.json logs/gpu_profile_before_decode.json
timeout 900 $py tests/gpu_profile.py --r3 -k decode tree 2>&1 | tee logs/gpu_profile_decode_r3.log || true
timeout 900 $py tests/gpu_profile.py --tag decode_r4 -k decode tree 2>&1 | tee logs/gpu_profile_decode_r4.log || true
MG_L2_PF_DEEP_MB=16 timeout 900 $py tests/gpu_profile.py --tag decode_r4_deep16 -k decode 2>&1 \
  | tee logs/gpu_profile_decode_r4_deep16.log || true
MG_PDL_EARLY_COMB=1 timeout 900 $py tests/gpu_profile.py --tag decode_r4_comb1 -k decode 2>&1 \
  | tee logs/gpu_profile_decode_r4_comb1.log || true
grep -h 'decode short B=\|decode 128k B=\|decode 1M B=\|plain decode' logs/gpu_profile_decode_r*.log || true
$py tests/gpu_window_a_engine.py -k kl tokens batched drafter decode --keep-going --out data/window_decode_engine.json \
  2>&1 | tee logs/window_decode_engine.log || true
MG_SPEC_STATS=1 MG_B_STEPS=concurrency,spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_decode_b.log || true
grep -h "tok/s (target\|tok/s aggregate\|grammar on\|context: spec on\|FAIL\|passed in" logs/window_decode_b.log || true
