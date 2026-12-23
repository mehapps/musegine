#!/usr/bin/env bash
# Spec r7 (ARCHITECTURE §8 "spec r7"): seeded (T > 0) lone requests take the 31-node tree + per-round 15 / 31 cut
# (MG_SPEC_ADAPT_T=1, uncalibrated values), old vs new in one window. Window B 'spec,concurrency' with MG_SPEC_STATS=1,
# one engine load each. Python only: no rebuild needed beyond whatever the extension already is.
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
run() {
  local tag=$1; shift
  env "$@" MG_SPEC_STATS=1 MG_STEP_STATS=1 MG_B_STEPS=spec,concurrency $py tests/gpu_window_b.py 2>&1 \
    | tee logs/window_spec7_$tag.log || true
}
run 1_old MG_SPEC_ADAPT_T=0
run 2_new MG_SPEC_ADAPT_T=1
for t in 1_old 2_new; do
  echo "== $t"
  grep -h "tok/s (target\|T=1.0 on: [0-9]* steps\|T=1.0 on: draft\|T=0.0 on: draft\|spec B=\|aggregate\|FAIL" \
    logs/window_spec7_$t.log | cut -c1-220 || true
done
