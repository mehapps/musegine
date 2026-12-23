#!/usr/bin/env bash
# r13 on the GPU (ARCHITECTURE §6 "r13"): coop3 decode attention with 2 CTA barriers a sub-chunk instead of 4
# (MG_ATTN_COOP3_B2=1, the new default; 0 = the r6 body, same bits). r12 / r12b (key-split prefill, coop3 issue
# hoist) passed windows r12 / r12b.
# 1) kernel matrix: global decode (coop3 2-barrier and r6 bodies == coop at CTA counts 1-40 / auto, 128k-1M,
#    ragged, layer-major, graph), tree verify (both bodies), CUDA graph, then compute-sanitizer memcheck + racecheck
#    over the small cases (the new barrier / syncwarp scheme), 2) --bench-dattn (old = mode 3, r6 body, 2-barrier
#    body; new == r6 == coop per point), 3) the coop3 phase profile, r6 vs 2-barrier body, 1-layer and the engine's
#    13-layer layer-major pool, 4) the decode profile (short / 128k / 1M x B 1 / 4), 5) window A engine tokens /
#    batched / decode, 6) window B spec (incl. the 128k prompt). ~40 min + loads. Needs the extension built first
#    (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 3000 $py tests/gpu_kernels.py -k 'attn global decode' 'attn tree verify' 'CUDA graph' \
  --dump logs/window_r13_dump 2>&1 | tee logs/window_r13_kernels.log || echo 'kernel matrix FAILED or timed out (see log)'
timeout 900 $py tests/gpu_kernels.py --sanitize 2>&1 | tail -40 | tee logs/window_r13_sanitize.log || true
timeout 1500 $py tests/gpu_kernels.py --bench-dattn 2>&1 | tee logs/window_r13_dattn.log || true
timeout 900 $py tests/gpu_kernels.py --attn-prof-decode 2>&1 | tee logs/window_r13_prof.log || true
timeout 900 $py tests/gpu_profile.py --tag r13 -k decode 2>&1 | tee logs/gpu_profile_r13.log || true
$py tests/gpu_window_a_engine.py -k tokens batched decode --keep-going --out data/window_r13_engine.json \
  2>&1 | tee logs/window_r13_engine.log || true
MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_r13_b.log || true
grep -h 'FAIL\|ALL PASS\|FAILED\|ERROR SUMMARY' logs/window_r13_kernels.log logs/window_r13_sanitize.log \
  logs/window_r13_dattn.log logs/window_r13_engine.log | tail -20 || true
grep -h 'r13 vs r6' logs/window_r13_dattn.log || true
grep -h 'decode short B=\|decode 128k B=\|decode 1M B=' logs/gpu_profile_r13.log || true
grep -h "tok/s (target\|context: spec on\|FAIL\|passed in" logs/window_r13_b.log || true
