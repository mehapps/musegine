#!/usr/bin/env bash
# Cold prefill r8 on the GPU (ARCHITECTURE §6 "cold prefill r2" .. "r8"): fp8 prefill attention on ping-pong
# warpgroups. MG_ATTN_FP8X 3 = ping-pong (code default); r3: 4 = interleaved turns, 5 = + o rescale skip; r7: 6 = bulk
# K / V loads (same bits), 7 = bulk + f16-accumulate QK^T + exp2 softmax (own numerics; prod compose since 12-21);
# r7b: 8 = as 7 with s8 x s8 -> s32 QK^T; r8 (exact): 9 = 6 + V transposed in the scratch (P V without byte permutes)
# + lean softmax (== 3 bit for bit), 10 = 7 + V transposed (== 7 bit for bit), 11 / 12 = 9 / 10 with each split's
# fold deferred behind the next softmax (== 3 / == 7).
# 1) the fp8 + sliding attention matrix (fp8x 1-6, 9, 11 == the first fp8 kernel bit for bit: whole, chunked, two
# sequences in one call, 4,096-key pieces; fp8x 7 / 8 vs kref.attn_prefill_fp8 fast / i8 + the same identities; fp8x
# 10 / 12 == 7 in all four; ring PF == plain == decode; a hang = a barrier / mbarrier bug), 2) --bench-cold (MMA peaks;
# every variant's TFLOPS at 0 / 32k / 128k / 256k / 512k; 9 / 11 == v1 and 10 / 12 == 7 per context; picks the fastest
# exact MG_ATTN_FP8X, and the fastest == 7), 3) --attn-prof (clock() phases of 3 / 9 / 11 / 7 / 10 / 12 / 8 at 128k
# and sliding -> data/gpu_attn_prof.json), 4) cold TTFT through the engine at 256k / ~1M with prod's numerics: the
# bench's fastest variant == 7 (suggested_fp8x_prod: 12, 10 or 7). No accuracy gates:
# r8 changes no bits (MG_ATTN8_GATES=1 runs them anyway, ~25 min).
# Needs the extension built first (python setup.py build_ext --inplace, CPU). ~35 min (1M cold ~7 min of it).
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
echo "fastest exact MG_ATTN_FP8X=$x (code default 3's numerics)"
timeout 900 $py tests/gpu_kernels.py --attn-prof 2>&1 | tee logs/window_attn8_prof.log || true
# r8: engine cold runs with prod's numerics (7): the fastest variant equal to 7 (bench), 7 if the bench didn't say
x=$($py -c "import json; print(json.load(open('data/gpu_bench_cold.json')).get('suggested_fp8x_prod', 7))" || echo 7)
echo "engine runs: MG_ATTN_FP8X=$x"
export MG_ATTN_FP8=1 MG_ATTN_FP8X=$x
MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold $py tests/gpu_window_b.py 2>&1 | tee logs/window_attn8_e2e.log || true
cat data/window_cold.json
if [ "${MG_ATTN8_GATES:-0}" = 1 ]; then
  $py tests/gpu_window_a_engine.py -k needle kl8 kl8long copy --keep-going \
    --out data/window_attn8_engine.json 2>&1 | tee logs/window_attn8_engine.log || true
fi
