#!/usr/bin/env bash
# fp8 prefill attention on the GPU (ARCHITECTURE §6 "fp8 prefill attention"; MG_ATTN_FP8, default off): kernel
# matrix fp8 cases (vs kref.attn_prefill_fp8, chunked == whole, flag off == bf16, decode untouched; a failure is
# reported and the run goes on: the flag is default off), bench (bf16 vs fp8 mode 1 / 2 at 0 / 32k / 128k / 256k),
# then the engine with MG_ATTN_FP8=1: 256k needles,
# the KL gate for modes 0 / 1 / 2 vs ref.py (short prompts), kl8long (fp8 vs the bf16 GPU engine on long16k / ~64k /
# ~128k, band = bf16 with +-1-ulp embedding nudges x 4) and the ~60k verbatim copy (fp8 vs bf16).
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
MG_VERBOSE=1 $py tests/gpu_kernels.py -k fp8 --dump logs/window_fp8_dump 2>&1 | tee logs/window_fp8_kernels.log \
  || echo 'fp8 matrix FAILED (see log); measuring anyway: the flag is default off'
$py tests/gpu_kernels.py --bench-fp8 2>&1 | tee logs/window_fp8_bench.log
MG_ATTN_FP8=1 $py tests/gpu_window_a_engine.py -k needle kl8 kl8long copy --keep-going \
  --out data/window_fp8_engine.json 2>&1 | tee logs/window_fp8_engine.log
