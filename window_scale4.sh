#!/usr/bin/env bash
# scale4 on the GPU (ARCHITECTURE §7 "scale4"): compact NVFP4 block scales in the decode GEMMs (MG_SCALE4=1, default
# off; bit-exact by construction and checked here). Needs the sidecar (scale4.py, CPU, ~1 min, next to the weights)
# and the extension built first (python setup.py build_ext --inplace, CPU).
# 1) tests/gpu_scale4.py: scale4_check over every decode matrix of the model (0 mismatches; a bad base is caught),
#    the GEMM matrix MG_SCALE4=1 == 0 bit for bit (layers 0 / 25 / 51 + lm_head + adversarial scales, T = 1..64, the
#    variant table + decode / PF-4 / warps / skinny / MG_SKINNY=0 / xpf), and the per-GEMM bench old vs scale4
#    (L2 cold, T = 1 / 4 / 16 / 32 / 64) -> data/gpu_bench_scale4.json, data/window_scale4.json,
# 2) the decode profile short / 128k x B = 1 / 4, MG_SCALE4=0 vs 1 (step ms per op),
# 3) window A engine tokens / batched / decode with MG_SCALE4=1 (tokens == the reference: same bits),
# 4) window B spec + concurrency, MG_SCALE4=0 vs 1 (tok/s).
# ~35 min + loads. Prod compose unchanged. Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs data
M=${MG_MODEL:-$HOME/llm/models/Muse-Glimmer-1.5-30B-NVFP4}
[ -f "${MG_SCALE4_PATH:-$M/scale4.bin}" ] || \
  CUDA_VISIBLE_DEVICES= nice -n 19 $py scale4.py "$M" --report data/scale4_convert.json 2>&1 | tail -3
timeout 2400 $py tests/gpu_scale4.py 2>&1 | tee logs/window_scale4_kernels.log || echo 'scale4 matrix FAILED (see log)'
grep -h "FAIL\|PASS\|projected\|T= 1 \|T=16 " logs/window_scale4_kernels.log | head -40 || true
cp data/gpu_profile.json logs/gpu_profile_before_scale4.json
MG_SCALE4=0 timeout 900 $py tests/gpu_profile.py --tag scale4_off -k decode 2>&1 | tee logs/gpu_profile_scale4_off.log || true
MG_SCALE4=1 timeout 900 $py tests/gpu_profile.py --tag scale4_on -k decode 2>&1 | tee logs/gpu_profile_scale4_on.log || true
cp logs/gpu_profile_before_scale4.json data/gpu_profile.json
grep -h 'decode short B=\|decode 128k B=' logs/gpu_profile_scale4_*.log || true
MG_SCALE4=1 $py tests/gpu_window_a_engine.py -k tokens batched decode --keep-going --out data/window_scale4_engine.json \
  2>&1 | tee logs/window_scale4_engine.log || true
for s in 0 1; do
  MG_SCALE4=$s MG_SPEC_STATS=1 MG_B_STEPS=spec $py tests/gpu_window_b.py 2>&1 | tee logs/window_scale4_b$s.log || true
  grep -h "tok/s (target\|tok/s aggregate\|FAIL\|passed in" logs/window_scale4_b$s.log || true
done
