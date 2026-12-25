#!/usr/bin/env bash
# Quiet-host re-test of the 63-node tree (spec8b was host-loaded) + MG_SPEC_MAXB (plain decode at high batch).
# Interleaved A B C C B A so linear drift cancels. Run through qwengine/deploy/window.sh; no CPU jobs during it.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
run() {
  local tag=$1; shift
  env "$@" MG_SPEC_STATS=1 MG_B_STEPS=spec,concurrency $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec9_$tag.log || true
}
base=(MG_VERIFY_COST=data/verify_cost.json)
t63=(MG_TREE=63 MG_VERIFY_COST=data/verify_cost_r8.json)
mx6=(MG_SPEC_MAXB=6)
uptime
run 1_base "${base[@]}"; run 2_t63 "${t63[@]}"; run 3_mx6 "${mx6[@]}"
run 4_mx6 "${mx6[@]}"; run 5_t63 "${t63[@]}"; run 6_base "${base[@]}"
uptime
for t in 1_base 2_t63 3_mx6 4_mx6 5_t63 6_base; do
  echo "== $t"
  grep -h "tok/s (target\|spec B=\|aggregate\|FAIL" logs/window_spec9_$t.log | cut -c1-160 || true
done
