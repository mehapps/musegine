#!/usr/bin/env bash
# Decode megakernel on the GPU (ARCHITECTURE §6 "decode megakernel", MG_MEGA=1, default off; never in prod).
# Window mega #5 (#3 / #4: correct but 16.7-16.9 ms vs 10.7; per-CTA task lists, row prefetch, bulk L2 hints now): ~15 min.
# 1) tests/gpu_mega.py with the trace off and MG_MEGA_PROF=1: load (no megakernel in the engine), mega (eager step +
#    graph), matrix (bit for bit vs the graph), bench (step ms graph vs megakernel at 512 / 4k / 32k / 128k, + per
#    phase where thread 0 of each CTA spends the step: deps / gemv / ring / warps / attn / glue / issue), tokens.
# 2) the MG_MEGA_L2 = 64 / 192 bench (bulk L2 prefetch past the ring: the next ops' weights during hand-offs), always
#    (the deeper virtual ring is the lever for the hand-off gaps; matrix gate only).
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through
# ../qwengine/deploy/window.sh.
set -uo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
rm -f logs/window_mega.log logs/window_mega_l2_*.log
MG_MEGA_TRACE=0 MG_MEGA_PROF=1 timeout 480 $py tests/gpu_mega.py --out data/window_mega.json 2>&1 | tee logs/window_mega.log
if $py - <<'EOF'
import json, sys
r = json.load(open('data/window_mega.json'))
b = r.get('bench', {}).get('result', {}).get('ctx 512', {})
sys.exit(0 if r.get('matrix', {}).get('ok') else 1)
EOF
then
  for l2 in 64 192; do
    MG_MEGA_TRACE=0 MG_MEGA_PROF=1 MG_MEGA_L2=$l2 timeout 300 $py tests/gpu_mega.py -k bench --out data/window_mega_l2_$l2.json 2>&1 \
      | tee logs/window_mega_l2_$l2.log
  done
else
  echo 'matrix failed: L2 sweep skipped' | tee -a logs/window_mega.log
fi
grep -h 'PASS\|FAIL\|FAULT\|bench ctx\|skipped' logs/window_mega.log logs/window_mega_l2_*.log 2>/dev/null || true
