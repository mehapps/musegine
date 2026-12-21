#!/usr/bin/env bash
# Cold prefill r2-r7 on the GPU (ARCHITECTURE §6 "cold prefill r2" .. "r7"): fp8 prefill attention on ping-pong
# warpgroups (MG_ATTN_FP8X 3; r3: 4 = interleaved turns, 5 = + o rescale skip; r7: 6 = bulk-copy K / V loads, same
# bits; 7 = bulk loads + f16-accumulate QK^T + exp2 softmax, its own numerics; r7b: 8 = as 7 with s8 x s8 -> s32
# QK^T, per-row Q scales) and the sliding layers' cp.async K / V
# (MG_ATTN_RING_PF). 1) the fp8 + sliding attention matrix (fp8x 1-6 == the first fp8 kernel bit for bit: whole,
# chunked, two sequences in one call, 4,096-key pieces; fp8x 7 / 8 vs kref.attn_prefill_fp8 fast / i8 + the same chunked /
# batched / pieces identities; ring PF == plain loads == decode; a hang = a barrier / mbarrier bug), 2) --bench-cold
# (MMA peaks; fp8 v1 / v2 / pipe / pp / pp ilv / pp ilv skip / pp bulk / pp bulk f16qk TFLOPS at 0 / 32k / 128k /
# 256k / 512k, each exact variant == v1, 7 ~ v1; picks the fastest exact MG_ATTN_FP8X), 3) --attn-prof (clock()
# phases of the ping-pong 3 and 7 at 128k and the sliding kernel -> data/gpu_attn_prof.json), 4) cold TTFT through
# the engine at 256k / ~1M with fp8x 8 (else 7, else the exact pick), 5) r7 changed numerics, so the fp8
# accuracy gates run with that variant: needle (256k), kl8 (short prompts vs ref.py), kl8long (16k / 64k / 128k band vs
# the bf16 GPU engine), ~60k verbatim copy (~25 min; MG_ATTN8_GATES=0 skips them).
# Needs the extension built first (python setup.py build_ext --inplace, CPU). ~60 min (1M cold ~7 min of it).
# Run it through ../qwengine/deploy/window.sh.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
timeout 1200 $py tests/gpu_kernels.py -k fp8 sliding --dump logs/window_attn8_dump 2>&1 | tee logs/window_attn8_kernels.log \
  || echo 'fp8 matrix FAILED or timed out (see log); the bench only picks variants that equal v1'
# a variant that failed the matrix (an optional one: the default is 3) is left out of the bench and the pick
skip=$(grep -oE 'FAIL fp8x [0-9]+' logs/window_attn8_kernels.log | awk '{print $3}' | sort -u | paste -sd, - || true)
echo "bench skips fp8x: ${skip:-none}"
MG_BENCH_FP8X_SKIP="$skip" timeout 1800 $py tests/gpu_kernels.py --bench-cold 2>&1 | tee logs/window_attn8_bench.log \
  || true
x=$($py -c "import json; print(json.load(open('data/gpu_bench_cold.json')).get('suggested_fp8x', 1))" || echo 1)
echo "fastest exact MG_ATTN_FP8X=$x"
timeout 900 $py tests/gpu_kernels.py --attn-prof 2>&1 | tee logs/window_attn8_prof.log || true
# r7b: engine runs + gates take fp8x 8 (s8 QK^T, exact sums), else 7, else the exact pick
case ",$skip," in *,8,*) case ",$skip," in *,7,*) echo "fp8x 8 and 7 failed the matrix" ;; *) x=7 ;; esac ;; *) x=8 ;; esac
echo "engine runs: MG_ATTN_FP8X=$x"
export MG_ATTN_FP8=1 MG_ATTN_FP8X=$x
MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 | tee logs/window_attn8_e2e.log || true
cat data/window_cold.json
if [ "${MG_ATTN8_GATES:-1}" = 1 ]; then
  $py tests/gpu_window_a_engine.py -k needle kl8 kl8long copy --keep-going \
    --out data/window_attn8_engine.json 2>&1 | tee logs/window_attn8_engine.log || true
fi
