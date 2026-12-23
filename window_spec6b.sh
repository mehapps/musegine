#!/usr/bin/env bash
# Spec r6 ablation (after window spec6: every check passed, speed neutral to worse vs window drafter, B = 8 621 -> 584).
# Window spec6's window B never ran the multi-CTA sampler: its requests ask for logprobs=5 and r6 kept those steps on
# sampler_kernel (s 0.232 / 0.578 ms as before). Fixed: logprob steps now run the passes + sampler2_lp_kernel
# (sampler_kernel's logprob section on its own 1,024-thread layout, same values; matrix 'sampler v2' checks them).
# Window B 'concurrency,spec' (MG_SPEC_STATS=1 MG_STEP_STATS=1) five times, one engine load each:
#   1) everything off: MG_SAMPLE_V2=0 MG_EARLY_EXTEND=0, the pre-spec6 verify_cost.json (git HEAD) via MG_VERIFY_COST
#   2) only the sampler v2   3) only the early extend   4) only the new costs   5) everything on (today's defaults)
# Before: the sampler matrix cases (v2 == v1 incl. logprobs). ~5 x 8 min + loads. Needs the extension built first.
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
git show HEAD:data/verify_cost.json > logs/verify_cost_pre_spec6.json
OLDC="$PWD/logs/verify_cost_pre_spec6.json"
timeout 900 $py tests/gpu_kernels.py -k 'sampler' 2>&1 | tee logs/window_spec6b_kernels.log || echo 'sampler matrix FAILED'
run() {
  local tag=$1; shift
  env "$@" MG_SPEC_STATS=1 MG_STEP_STATS=1 MG_B_STEPS=concurrency,spec $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_spec6b_$tag.log || true
}
run 1_off MG_SAMPLE_V2=0 MG_EARLY_EXTEND=0 MG_VERIFY_COST="$OLDC"
run 2_sampler MG_SAMPLE_V2=1 MG_EARLY_EXTEND=0 MG_VERIFY_COST="$OLDC"
run 3_early MG_SAMPLE_V2=0 MG_EARLY_EXTEND=1 MG_VERIFY_COST="$OLDC"
run 4_costs MG_SAMPLE_V2=0 MG_EARLY_EXTEND=0
run 5_on MG_SAMPLE_V2=1 MG_EARLY_EXTEND=1
grep -h 'FAIL\|ALL PASS' logs/window_spec6b_kernels.log | tail -3 || true
for t in 1_off 2_sampler 3_early 4_costs 5_on; do
  echo "== $t"
  grep -h "tok/s (target\|aggregate\|early extends\|B=8: draft\|code T=0.0 on: draft\|code T=1.0 on: draft\|FAIL" \
    logs/window_spec6b_$t.log | cut -c1-220 || true
done
