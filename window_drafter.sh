#!/usr/bin/env bash
# Drafter r2 on the GPU (ARCHITECTURE §8 "drafter r2"): the DFlash-2 round, exact (MG_DRAFTER_R2=1, the new default;
# 0 = the old round, same drafts). 1) kernel matrix, the drafter cases (+ 'drafter r2': two-stage top-16, the walk
# kernel, resnorm, q|k|v post, conv bf16, codebook x0, anchor-free attention, every drafter GEMM config == decode),
# 2) --bench-drafter: the round GEMMs per matrix over the decode configs + the forced ws kernel -> data/
# drafter_variants.json (read at the next engine load), each fused piece old vs new, 3) the drafter profile old
# (MG_DRAFTER_R2=0) vs new: replay ms, per-op and per-kernel breakdown, drafts old == new == replay on the real weights,
# 4) window A engine drafter (GPU drafts vs the CPU reference) / batched / tokens, 5) window B spec with MG_SPEC_STATS=1
# (per-round drafter ms), 6) the verify / drafter cost table refresh (data/verify_cost.json: the gate's DRAFT cost).
# ~30 min + loads. Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through
# ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1800 $py tests/gpu_kernels.py -k 'drafter' 'CUDA graph' --dump logs/window_drafter_dump 2>&1 \
  | tee logs/window_drafter_kernels.log || echo 'kernel matrix FAILED or timed out (see log)'
timeout 1200 $py tests/gpu_kernels.py --bench-drafter 2>&1 | tee logs/window_drafter_bench.log || true
MG_DRAFTER_R2=0 timeout 900 $py tests/gpu_profile.py --tag drafter_old -k drafter 2>&1 | tee logs/gpu_profile_drafter_old.log || true
timeout 900 $py tests/gpu_profile.py --tag drafter_new -k drafter 2>&1 | tee logs/gpu_profile_drafter_new.log || true
$py tests/gpu_window_a_engine.py -k drafter batched tokens --keep-going --out data/window_drafter_engine.json \
  2>&1 | tee logs/window_drafter_engine.log || true
MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_drafter_b.log || true
timeout 900 $py tests/gpu_profile.py -k verify drafter 2>&1 | tee logs/gpu_profile_drafter_cost.log || true
grep -h 'FAIL\|ALL PASS\|FAILED' logs/window_drafter_kernels.log logs/window_drafter_bench.log \
  logs/window_drafter_engine.log | tail -20 || true
grep -h 'gemm d\|dr2:' logs/window_drafter_bench.log || true
grep -h 'drafter A=' logs/gpu_profile_drafter_old.log logs/gpu_profile_drafter_new.log || true
grep -h 'draft_tokens_equal\|drafter' logs/window_drafter_engine.log | tail -5 || true
grep -h "tok/s (target\|context: spec on\|FAIL\|passed in\|ms/step d " logs/window_drafter_b.log | tail -40 || true
