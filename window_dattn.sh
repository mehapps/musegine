#!/usr/bin/env bash
# Decode attn r6 on the GPU (ARCHITECTURE §6 "decode attn r6"): the persistent split-unit global decode attention
# kernel (attn_coop3_kernel, MG_ATTN_COOP=4, the new default; 3 = coop / coop2 as before, same bits).
# 1) kernel matrix, attention decode cases (new: coop3 == coop at CTA counts 1 / 2 / 3 / 7 / 40 / auto, split with
#    coop, with the verify kernel, tree rows; 128k / 512k / 1M single rows and ragged B = 3 / 4, coop3 in a graph x3),
#    then compute-sanitizer memcheck + racecheck over the small cases, 2) --bench-dattn (old vs new at 128k / 512k /
#    1M x B = 1 / 2 / 4, short points, the engine's 13-layer page layout; new == old == coop per point), 3) the coop3
#    clock() phase profile at 128k / 1M, 4) the decode profile (short / 128k / 1M x B = 1 / 4) old vs new, 5) window A
#    engine tokens / batched / decode, 6) window B spec (incl. the 128k prompt, spec on == off). ~35 min + loads.
#    Decode attn r7: the layer-major pool (MG_KV_LAYOUT=layer, the new default; =token the old one): matrix 'r7:' rows
#    (+ the fp8 prefill and qkvg_post cases), bench Gl 13 layer-major rows, the decode profile under both layouts.
#    Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through
#    ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 3000 $py tests/gpu_kernels.py -k 'attn global decode' 'attn tree verify' 'CUDA graph' 'attn global prefill' 'qkvg_post global' \
  --dump logs/window_dattn_dump 2>&1 | tee logs/window_dattn_kernels.log || echo 'kernel matrix FAILED or timed out (see log)'
timeout 900 $py tests/gpu_kernels.py --sanitize 2>&1 | tail -40 | tee logs/window_dattn_sanitize.log || true
timeout 1200 $py tests/gpu_kernels.py --bench-dattn 2>&1 | tee logs/window_dattn_bench.log || true
timeout 600 $py tests/gpu_kernels.py --attn-prof-decode 2>&1 | tee logs/window_dattn_prof.log || true
MG_KV_LAYOUT=token timeout 900 $py tests/gpu_profile.py --tag dattn_token -k decode 2>&1 | tee logs/gpu_profile_dattn_token.log || true
timeout 900 $py tests/gpu_profile.py --tag dattn -k decode 2>&1 | tee logs/gpu_profile_dattn.log || true
grep -h 'decode short B=\|decode 128k B=\|decode 1M B=' logs/gpu_profile_dattn*.log || true
$py tests/gpu_window_a_engine.py -k tokens batched decode --keep-going --out data/window_dattn_engine.json \
  2>&1 | tee logs/window_dattn_engine.log || true
MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_dattn_b.log || true
grep -h "tok/s (target\|context: spec on\|FAIL\|passed in" logs/window_dattn_b.log || true
