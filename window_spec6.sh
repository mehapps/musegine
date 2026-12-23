#!/usr/bin/env bash
# Spec r6 on the GPU (ARCHITECTURE §8 "spec r6"), after window drafter (drafter r2 passed): the per-round host /
# sampler / extend costs, exact. New: the multi-CTA sampler (MG_SAMPLE_V2=1 default, 0 = sampler_kernel; same
# tokens / thresholds; logprob steps keep the old kernel), the drafter extend launched before the host feed (spec r6
# early extend), per-matrix configs for the extend's fc / k|v GEMMs ('dfc' / 'dkv'), and the fixes for window
# drafter's two failures (gpu_profile -k verify: a tree mask on the profiler's VERIFY_CTA 0 / 4 layouts; the
# bench's attention rows copied to the device inside a capture).
# 1) kernel matrix: drafter cases (+ 'drafter r2' with dfc / dkv), sampler + 'sampler v2' (== v1 at V 202048 / 5000
# / 300, every parameter kind, greedy-only mode), CUDA graph, 2) --bench-drafter: re-sweep -> data/drafter_variants.json
# (+ dfc / dkv), pieces, sampler v1 vs v2, 3) gpu_profile -k verify drafter -> data/verify_cost.json (the gate's
# DRAFT cost; window drafter's run failed before writing it), 4) window A engine drafter / batched / tokens, 5) window
# B spec with MG_SPEC_STATS=1 MG_STEP_STATS=1 (per-round d / v / s / e / host and the host phases). ~30 min + loads.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 2400 $py tests/gpu_kernels.py -k 'drafter' 'sampler' 'CUDA graph' --dump logs/window_spec6_dump 2>&1 \
  | tee logs/window_spec6_kernels.log || echo 'kernel matrix FAILED or timed out (see log)'
timeout 1500 $py tests/gpu_kernels.py --bench-drafter 2>&1 | tee logs/window_spec6_bench.log || true
timeout 1200 $py tests/gpu_profile.py -k verify drafter 2>&1 | tee logs/gpu_profile_spec6_cost.log || true
$py tests/gpu_window_a_engine.py -k drafter batched tokens --keep-going --out data/window_spec6_engine.json \
  2>&1 | tee logs/window_spec6_engine.log || true
MG_SPEC_STATS=1 MG_STEP_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec6_b.log || true
grep -h 'FAIL\|ALL PASS\|FAILED' logs/window_spec6_kernels.log logs/window_spec6_bench.log logs/gpu_profile_spec6_cost.log \
  logs/window_spec6_engine.log | tail -20 || true
grep -h 'gemm dfc\|gemm dkv\|r6: sampler' logs/window_spec6_bench.log || true
grep -h 'verify cost table\|drafter A=' logs/gpu_profile_spec6_cost.log || true
grep -h 'draft_tokens_equal' logs/window_spec6_engine.log | tail -3 || true
grep -h "tok/s (target\|context: spec on\|FAIL\|passed in\|ms/step d \|propose" logs/window_spec6_b.log | tail -60 || true
