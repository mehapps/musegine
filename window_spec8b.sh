#!/usr/bin/env bash
# Spec r8 re-measure (ARCHITECTURE §8 "spec r8"; window spec8's two gpu_profile loads and window A MG_TREE=63 failed
# only on load's hard-coded graph count, fixed: load now prints why it fails). No rebuild: the 15:09 extension.
# 1) the verify step per op at W = 1 / 16 / 32 / 64 (MG_WIDE=1), old GEMMs (MG_SKINNY=0) then new; the new run's cost
#    table -> data/verify_cost_r8.json (data/verify_cost.json restored to r7's), 2) window A tokens / batched with
#    MG_TREE=63, 3) window B spec + concurrency (MG_SPEC_STATS=1) interleaved A B C C B A (r8+63, r7, r8, r8, r7, r8+63)
#    so linear host drift cancels in each pair's mean. ~60 min + loads. Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs data
[ -f data/verify_cost_r7.json ] || cp data/verify_cost.json data/verify_cost_r7.json
cp data/verify_cost_r7.json data/verify_cost.json
MG_WIDE=1 MG_SKINNY=0 timeout 900 $py tests/gpu_profile.py --tag spec8b_old -k verify 2>&1 \
  | tee logs/gpu_profile_spec8b_old.log || true
MG_WIDE=1 timeout 1200 $py tests/gpu_profile.py -k verify drafter 2>&1 | tee logs/gpu_profile_spec8b.log || true
cp data/verify_cost.json data/verify_cost_r8.json
cp data/verify_cost_r7.json data/verify_cost.json
grep -h "FAIL\|verify short W=\|verify 32k W=\|old GEMMs\|step W / W=1\|verify cost table" \
  logs/gpu_profile_spec8b_old.log logs/gpu_profile_spec8b.log | cut -c1-260 || true
MG_TREE=63 $py tests/gpu_window_a_engine.py -k tokens batched --keep-going --out data/window_spec8b_engine63.json 2>&1 \
  | tee logs/window_spec8b_engine63.log || true
run() {
  local tag=$1; shift
  env "$@" MG_SPEC_STATS=1 MG_STEP_STATS=1 MG_B_STEPS=spec,concurrency $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_spec8b_$tag.log || true
}
r7=(MG_SKINNY=0 MG_VERIFY_COST=data/verify_cost_r7.json)
r8=(MG_VERIFY_COST=data/verify_cost_r8.json)
r63=(MG_TREE=63 MG_VERIFY_COST=data/verify_cost_r8.json)
run 1_r63 "${r63[@]}"
run 2_r7 "${r7[@]}"
run 3_r8 "${r8[@]}"
run 4_r8 "${r8[@]}"
run 5_r7 "${r7[@]}"
run 6_r63 "${r63[@]}"
uptime
for t in 1_r63 2_r7 3_r8 4_r8 5_r7 6_r63; do
  echo "== $t"
  grep -h "tok/s (target\|T=0.0 on: draft\|T=1.0 on: draft\|spec B=\|aggregate\|context: spec on\|FAIL" \
    logs/window_spec8b_$t.log | cut -c1-220 || true
done
