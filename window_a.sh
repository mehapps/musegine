#!/usr/bin/env bash
# Window A on the GPU: kernel matrix first (stop at first failure), then the engine steps. Run it through
# ../qwengine/deploy/window.sh, which stops prod, arms the failsafe and restores prod afterwards.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
$py tests/gpu_kernels.py --dump logs/window_a_dump 2>&1 | tee logs/window_a_kernels.log
CUDA_HOME=$PWD/third_party/cuda-13.2/nvidia/cu13 $py tests/gpu_kernels.py --sanitize 2>&1 | tee logs/window_a_sanitize.log || echo "sanitize failed (non-fatal, see log)"
$py tests/gpu_window_a_engine.py 2>&1 | tee logs/window_a_engine.log
