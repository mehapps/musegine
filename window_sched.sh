#!/usr/bin/env bash
# Decode during prefill on the GPU (ARCHITECTURE §6 "scheduler: decode during prefill"; exact: scheduling only).
# Window B `mix`: cold 64k / 256k prompts alone, then under a short greedy stream with the old policy (MG_MIX_MS 0,
# 512-row mixed chunks) vs the new (MG_MIX_MS 100, 680 rows), stream spec on and off: TTFT, the stream's tok/s and
# per-step token gaps during the prefill, decode-only steps; prompt tokens + logprobs == alone, stream tokens equal
# across runs (-> data/window_sched.json). Then window B `priority` (HTTP: the VIP ends before the 20k waiter, no
# preemption). ~10 min. Run it through ../qwengine/deploy/window.sh. The release-gate check on the image
# (deploy/window_c.sh --steps vip) needs the image rebuilt with this tree first.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
MG_B_STEPS=mix,priority $py tests/gpu_window_b.py 2>&1 | tee logs/window_sched.log
cat data/window_sched.json
