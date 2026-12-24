#!/usr/bin/env bash
# Spec r8 on the GPU (ARCHITECTURE §8 "spec r8"): skinny-M decode GEMMs for the 17..64-row verify buckets (MG_SKINNY,
# default on, bit-exact with the old kernels), the B = 1, 64-row verify bucket with 64-bit tree masks, and 63-node
# calibrated trees behind MG_TREE=63 (cut per round to 15 / 31 / 63).
# 1) the kernel matrix (r8: skinny == old at every width / token-group count, 63-node tree attention == path decode,
#    plus every existing case: the 64-bit mask touches coop / coop2 / coop3's tree instantiations and index.h),
# 2) the verify-cost bench old vs new: --bench-skinny (each decode GEMM alone at T = 1 / 16 / 32 / 48 / 64, old vs
#    skinny, bits checked) and the verify step per op at W = 1 / 16 / 32 / 64 (gpu_profile -k verify, MG_SKINNY=0 vs
#    default; the eager step with the old GEMMs is in the same run), then the cost table with the 64-row ratios
#    (-> data/verify_cost_r8.json; data/verify_cost.json is restored, the code default stays r7's table),
# 3) window A engine tokens / batched (default, then MG_TREE=63),
# 4) window B spec + concurrency with MG_SPEC_STATS=1 in one window: r7 (MG_SKINNY=0, r7 costs), r8 (skinny, r8
#    costs, 15 / 31 cut), r8 + MG_TREE=63 (r8 costs, 15 / 31 / 63 cut).
# ~75 min + loads. Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through
# ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs data
timeout 3000 $py tests/gpu_kernels.py --dump logs/window_spec8_dump 2>&1 | tee logs/window_spec8_kernels.log \
  || echo 'kernel matrix FAILED or timed out (see log)'
grep -h "FAIL\|ALL PASS\|FAILED CHECKS" logs/window_spec8_kernels.log | head -40 || true
timeout 900 $py tests/gpu_kernels.py --bench-skinny 2>&1 | tee logs/window_spec8_bench.log || true
grep -h "old .* -> new\|MISMATCH\|ALL PASS\|FAILED" logs/window_spec8_bench.log || true
MG_WIDE=1 MG_SKINNY=0 timeout 900 $py tests/gpu_profile.py --tag spec8_old -k verify 2>&1 \
  | tee logs/gpu_profile_spec8_old.log || true
cp data/verify_cost.json data/verify_cost_r7.json
MG_WIDE=1 timeout 1200 $py tests/gpu_profile.py -k verify drafter 2>&1 | tee logs/gpu_profile_spec8.log || true
cp data/verify_cost.json data/verify_cost_r8.json
cp data/verify_cost_r7.json data/verify_cost.json
grep -h "verify short W=\|verify 32k W=\|old GEMMs\|step W / W=1" logs/gpu_profile_spec8_old.log logs/gpu_profile_spec8.log \
  | cut -c1-240 || true
$py tests/gpu_window_a_engine.py -k tokens batched --keep-going --out data/window_spec8_engine.json 2>&1 \
  | tee logs/window_spec8_engine.log || true
MG_TREE=63 $py tests/gpu_window_a_engine.py -k tokens batched --keep-going --out data/window_spec8_engine63.json 2>&1 \
  | tee logs/window_spec8_engine63.log || true
run() {
  local tag=$1; shift
  env "$@" MG_SPEC_STATS=1 MG_STEP_STATS=1 MG_B_STEPS=spec,concurrency $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_spec8_$tag.log || true
}
run 1_r7 MG_SKINNY=0 MG_VERIFY_COST=data/verify_cost_r7.json
run 2_r8 MG_VERIFY_COST=data/verify_cost_r8.json
run 3_r8_63 MG_TREE=63 MG_VERIFY_COST=data/verify_cost_r8.json
for t in 1_r7 2_r8 3_r8_63; do
  echo "== $t"
  grep -h "tok/s (target\|T=0.0 on: draft\|T=1.0 on: draft\|spec B=\|aggregate\|context: spec on\|FAIL" \
    logs/window_spec8_$t.log | cut -c1-220 || true
done
