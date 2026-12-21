#!/usr/bin/env bash
# Cold prefill r7b gate window (ARCHITECTURE §6 "cold prefill r7b"): the fp8 attention matrix cases (fp8x 1-6 == v1,
# 7 / 8 vs their kref contracts + chunked / batched / pieces identities), then kl8long with the fixed gate: frozen
# ~64k / ~128k texts (data/kl8long_docs.json), 8 nudge seeds, fp8x 3 / 7 / 8 each scored against the same bf16 band
# (mean KL vs 1.05 x the worst seed, mean_pct within the seeds). No bench / cold TTFT (window r7b has them). ~20 min.
# Needs the extension built first. Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1200 $py tests/gpu_kernels.py -k fp8 --dump logs/window_kl8long_dump 2>&1 | tee logs/window_kl8long_kernels.log \
  || echo 'fp8 matrix FAILED or timed out (see log); running the gate anyway'
MG_ATTN_FP8=1 MG_KL8LONG_FP8X=3,7,8 $py tests/gpu_window_a_engine.py -k kl8long --keep-going \
  --out data/window_kl8long.json 2>&1 | tee logs/window_kl8long_engine.log || true
