#!/usr/bin/env bash
# Spec r5 on the GPU (ARCHITECTURE §8 "spec r5"): window B's spec step (spec on == off greedy + seeded per category,
# call / json, batched B = 2..8 == alone, a 128k prompt; per-round accounting, MG_SPEC_STATS=1) with the old policy
# (MG_SPEC_ADAPT=0: uncalibrated 15-node trees) and the new one (MG_SPEC_ADAPT=1: greedy trees take calibrated node
# values; a lone greedy request builds 31 nodes and verifies 32 rows only in rounds where spec.adapt_cut's expected
# tokens per round cost beat 15 nodes'). Read per category: tok/s, tok/step and W (mean rows: between 16 and 32 with
# the cut). Python only (spec.py / engine.py): no rebuild needed. ~5 min + 2 loads. Run it through
# ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
MG_SPEC_ADAPT=0 MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec5_old.log
MG_SPEC_ADAPT=1 MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_spec5_new.log
for f in old new; do
  echo "== $f"
  grep -h "tok/s (target\|grammar on\|on: draft:\|tok/s aggregate\|context: spec on\|FAIL\|passed in" \
    logs/window_spec5_$f.log || true
done
