#!/usr/bin/env bash
# Sparse global attention, r2 sweep (ARCHITECTURE §6 "sparse global attention"): K = 256 / 512 pages with the r2
# selection variants, to find a budget below the adopted 1,024 that passes the gates. Prod numerics underneath
# (MG_ATTN_FP8=1, MG_ATTN_FP8X=10); dense and K = 1,024 are not repeated (window sparse r1 has them).
# 1) matrix (summaries / selection incl. sub-queries, centre score, one-row blocks == kref; virtual tables ==
#    compacted pools; full budget == dense; the engine's real meta / pool / tables at a 2,040-row chunk at 300k and
#    decode B = 1 / 4 with graphs), 1b) regression: K 1,024 plain (prod) cold 256k / ~1M + the 1M needle,
#    2) --bench-sparse (K 256 / 512 / 1,024 + the sub-query selection cost),
# 3) kl8long 16k / 64k / 128k / 256k, 8 seeds, every config in one step (sparse from 8k keys):
#    K 256 / 512 plain (r1 selection) and with variants A / B / C below,
# 4) the configs to take through the engine: K 512 plain + the smallest-K config that passed kl8long on every
#    prompt (A > B > C on a tie): cold TTFT 256k / ~1M, decode at 1M B = 1 / 4, needle 256k + ~60k copy (sparse from
#    16k keys) + the ~1M needle through the server. ~105 min.
# Needs the extension built first (python setup.py build_ext --inplace, CPU). Run it through ../qwengine/deploy/window.sh.
set -uo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mkdir -p logs
export MG_SV_A='MG_SPARSE_RECENT=8192 MG_SPARSE_SINK=4 MG_SPARSE_SCORE=1 MG_SPARSE_SUB=32'
export MG_SV_B='MG_SPARSE_RECENT=8192 MG_SPARSE_SINK=4 MG_SPARSE_SUB=32'
export MG_SV_C='MG_SPARSE_RECENT=16384 MG_SPARSE_SINK=4 MG_SPARSE_SCORE=1 MG_SPARSE_SUB=16 MG_SPARSE_QB=64'
export MG_SV_D="$MG_SV_C MG_SPARSE_FRAC=0.6"  # (K = max(pages, ceil(0.6 x candidates)): 256k ~610, 1M ~2,450)
export MG_SV_E="$MG_SV_C MG_SPARSE_HEADS=1"  # (sparse r3: C with per-kv-head page sets)
export MG_SV_F="$MG_SV_E MG_SPARSE_FRAC=0.4"  # (sparse r4: K = max(pages, ceil(f x candidates)))
export MG_SV_G="$MG_SV_E MG_SPARSE_FRAC=0.5"
export MG_SV_H="$MG_SV_E MG_SPARSE_FRAC=0.8"  # (sparse r5: 80% of the candidates, floor 640: 512k ~1,546 ~ the passing 1536@E; 1M ~3,070)
# kl8long-only mode (window r4): SPARSE_KL="long512k=1024:C,1024:E;long1m=1024:E" runs one kl8long step a doc group
# (docs comma-joined before '='), prod fp8x 10 dense plus K:variant entries, sparse from 8k keys. Frozen docs:
# data/kl8long_docs_512k.json (4-seed bf16 band), data/kl8long_docs_1m.json (1,001,668 tokens with the question,
# MG_KL8LONG_SEEDS_1M bf16 seeds, default 2; its source text is ~93% copyable: degenerate), data/kl8long_docs_book1m.json
# (book1m: Gutenberg novels, 1,000,744 tokens, the anchor novel's ending scored ~1M tokens after its start; ~1% of the
# tail copyable). No matrix (no kernel change). SPARSE_THEN=K:variant then runs cold TTFT (SPARSE_COLD, default 512k /
# ~1M), decode 1M B = 1 / 4, needle 256k + copy (sparse from 16k keys) and the ~1M needle for that config.
if [ -n "${SPARSE_KL:-}" ]; then
  tag=${SPARSE_TAG:-sparse5}
  export MG_ATTN_FP8=1 MG_ATTN_FP8X=10 MG_SPARSE=1
  IFS=';' read -ra groups <<< "$SPARSE_KL"
  for grp in "${groups[@]}"; do
    docs=${grp%%=*}; entries=10
    IFS=',' read -ra cs <<< "${grp#*=}"
    for c in "${cs[@]}"; do entries="$entries,10k${c%%:*}@${c##*:}"; done
    echo "== kl8long $docs: $entries"
    MG_KL8LONG_256=1 MG_KL8LONG_512=1 MG_KL8LONG_1M=1 MG_KL8LONG_BOOK1M=1 MG_KL8LONG_ONLY=$docs MG_KL8LONG_FP8X=$entries \
      timeout 10800 \
      $py tests/gpu_window_a_engine.py -k kl8long --keep-going --out "data/window_${tag}_kl8long_${docs//,/_}.json" 2>&1 \
      | tee "logs/window_${tag}_kl8long_${docs//,/_}.log"
  done
  grep -hE '^(long|book)' logs/window_${tag}_kl8long_*.log | cut -c1-2000
  if [ -n "${SPARSE_THEN:-}" ]; then  # then the engine gates for one K:variant (prod FROM unless SPARSE_FROM)
    e="10k${SPARSE_THEN%%:*}@${SPARSE_THEN##*:}"
    envs=$($py -c "import sys; sys.path.insert(0, '.'); from tests.gpu_window_a_engine import _long_env as f
print(' '.join(f'{k}={v}' for k, v in f('$e').items() if k.startswith('MG_SPARSE') and k != 'MG_SPARSE_FROM'))")
    envs="$envs MG_SPARSE_FROM=${SPARSE_FROM:-393216}"
    t=${e//@/_}
    echo "== engine gates $e: $envs"
    env $envs MG_COLD_SIZES=${SPARSE_COLD:-524288,1040000} MG_B_STEPS=cold timeout 2400 $py tests/gpu_window_b.py 2>&1 \
      | tee "logs/window_${tag}_cold_$t.log"
    env $envs MG_SPARSE_FROM=16384 timeout 2400 $py tests/gpu_window_a_engine.py -k decode needle copy --keep-going \
      --out "data/window_${tag}_engine_$t.json" 2>&1 | tee "logs/window_${tag}_engine_$t.log"
    env $envs MG_B_STEPS=needle timeout 1800 $py tests/gpu_window_b.py 2>&1 | tee "logs/window_${tag}_needle1m_$t.log"
    cp data/window_cold.json data/window_${tag}_cold.json || true
    grep -hE 'PASS|FAIL|TTFT|needle' logs/window_${tag}_cold_*.log logs/window_${tag}_engine_*.log \
      logs/window_${tag}_needle1m_*.log | tail -60
  fi
  exit 0
fi
# Quick mode (window r3): SPARSE_SWEEP="640:C 768:C 512:D" (K:variant, variant = MG_SV_<v>); SPARSE_512K=1 adds a
# frozen ~512k kl8long doc (4-seed band); SPARSE_PROFILE=10k640@C profiles a 2,040-row chunk at 512k / ~1M per op,
# dense and that config; SPARSE_MATRIX=kernels runs the whole sparse + attention matrix; only the engine-shapes
# matrix case, kl8long 16k-256k for those configs (+ prod 10) in one step, then for the first config passing every
# doc (the first in SPARSE_SWEEP order: list the cheapest at 1M first; D's K is ~2,450 there): cold TTFT 256k / ~1M, decode 1M B = 1 / 4, needle 256k + ~60k copy, the ~1M needle. ~60 min.
if [ -n "${SPARSE_SWEEP:-}" ]; then
  tag=${SPARSE_TAG:-sparse3}
  # SPARSE_MATRIX: 'engine' (default: the engine-shapes case only) or 'kernels' (sparse r3 changed the attention
  # kernels' table lookups: every sparse case + the attention matrix, dense bits unchanged)
  if [ "${SPARSE_MATRIX:-engine}" = kernels ]; then mk=(-k sparse attn); else mk=(-k 'sparse engine'); fi
  timeout 2400 $py tests/gpu_kernels.py "${mk[@]}" --dump logs/window_${tag}_dump 2>&1 | tee logs/window_${tag}_kernels.log
  grep -q 'ALL PASS' logs/window_${tag}_kernels.log || { echo 'matrix FAILED: no engine runs'; exit 1; }
  export MG_ATTN_FP8=1 MG_ATTN_FP8X=10 MG_SPARSE=1
  entries=10
  for c in $SPARSE_SWEEP; do entries="$entries,10k${c%%:*}@${c##*:}"; done
  MG_KL8LONG_256=1 MG_KL8LONG_512=${SPARSE_512K:-0} MG_KL8LONG_FP8X=$entries timeout 7200 $py tests/gpu_window_a_engine.py \
    -k kl8long --keep-going \
    --out data/window_${tag}_kl8long.json 2>&1 | tee logs/window_${tag}_kl8long.log
  best=$(MG_E="$entries" MG_J="data/window_${tag}_kl8long.json" $py -c "
import json, os
r = json.load(open(os.environ['MG_J']))['kl8long']['result']
es = os.environ['MG_E'].split(',')[1:]  # (SPARSE_SWEEP's order: cheapest first)
ok = [e for e in es if all(isinstance(v, dict) and v.get(f'fp8x{e}', {}).get('pass') for v in r.values())]
print(ok[0] if ok else '')")
  echo "kl8long: smallest passing config: ${best:-none}"
  if [ -n "${SPARSE_PROFILE:-}" ]; then  # the cold 1M cost split (per op) at 512k / ~1M: dense, then SPARSE_PROFILE
    MG_SPARSE=0 MG_PROF_PREFILL_CTX=524288,1038000 timeout 1800 $py tests/gpu_profile.py -k prefill --tag ${tag}_dense \
      2>&1 | tee logs/window_${tag}_prof_dense.log
    penv=$($py -c "import sys; sys.path.insert(0, '.'); from tests.gpu_window_a_engine import _long_env as f
print(' '.join(f'{k}={v}' for k, v in f('$SPARSE_PROFILE').items() if k.startswith('MG_SPARSE') and k != 'MG_SPARSE_FROM'))")
    env $penv MG_PROF_PREFILL_CTX=524288,1038000 timeout 1800 $py tests/gpu_profile.py -k prefill --tag ${tag}_sparse \
      2>&1 | tee logs/window_${tag}_prof_sparse.log
  fi
  [ -z "$best" ] && exit 0
  envs=$($py -c "import sys; sys.path.insert(0, '.'); from tests.gpu_window_a_engine import _long_env as f
print(' '.join(f'{k}={v}' for k, v in f('$best').items() if k.startswith('MG_SPARSE') and k != 'MG_SPARSE_FROM'))")
  t=${best//@/_}
  echo "== $best: $envs"
  env $envs MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold timeout 1800 $py tests/gpu_window_b.py 2>&1 \
    | tee "logs/window_${tag}_cold_$t.log"
  env $envs MG_SPARSE_FROM=16384 timeout 2400 $py tests/gpu_window_a_engine.py -k decode needle copy --keep-going \
    --out "data/window_${tag}_engine_$t.json" 2>&1 | tee "logs/window_${tag}_engine_$t.log"
  env $envs MG_B_STEPS=needle timeout 1800 $py tests/gpu_window_b.py 2>&1 | tee "logs/window_${tag}_needle1m_$t.log"
  cp data/window_cold.json data/window_${tag}_cold.json || true
  grep -hE 'PASS|FAIL|TTFT|ALL|needle|passing' logs/window_${tag}_*.log | tail -80
  exit 0
fi
timeout 1500 $py tests/gpu_kernels.py -k sparse --dump logs/window_sparse2_dump 2>&1 | tee logs/window_sparse2_kernels.log
if ! grep -q 'ALL PASS' logs/window_sparse2_kernels.log; then
  echo 'sparse matrix FAILED or timed out (see log): bench only, no engine runs'
  timeout 1800 $py tests/gpu_kernels.py --bench-sparse 2>&1 | tee logs/window_sparse2_bench.log
  exit 1
fi
export MG_ATTN_FP8=1 MG_ATTN_FP8X=10 MG_SPARSE=1
# regression first: the adopted prod config (K 1,024, r1 selection) vs window sparse r1 (cold 1M 272 s, 1M needle OK)
MG_SPARSE_PAGES=1024 MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold timeout 1800 $py tests/gpu_window_b.py 2>&1 \
  | tee logs/window_sparse2_cold_k1024.log
MG_SPARSE_PAGES=1024 MG_B_STEPS=needle timeout 1800 $py tests/gpu_window_b.py 2>&1 | tee logs/window_sparse2_needle1m_k1024.log
timeout 1800 $py tests/gpu_kernels.py --bench-sparse 2>&1 | tee logs/window_sparse2_bench.log
entries='10,10k256,10k512,10k256@A,10k512@A,10k256@B,10k512@B,10k256@C,10k512@C'
MG_KL8LONG_256=1 MG_KL8LONG_FP8X=$entries timeout 4200 $py tests/gpu_window_a_engine.py -k kl8long --keep-going \
  --out data/window_sparse2_kl8long.json 2>&1 | tee logs/window_sparse2_kl8long.log
best=$($py - <<'EOF'
import json
r = json.load(open('data/window_sparse2_kl8long.json'))['kl8long']['result']
ok = [e for e in ('10k256@A', '10k256@B', '10k256@C', '10k512@A', '10k512@B', '10k512@C', '10k256', '10k512')
      if all(isinstance(v, dict) and v.get(f'fp8x{e}', {}).get('pass') for v in r.values())]
print(ok[0] if ok else '')
EOF
)
echo "kl8long: smallest passing config: ${best:-none}"
for e in 10k512 $best; do
  [ "$e" = 10k512 ] && [ -n "$best" ] && [ "$best" = 10k512 ] && continue
  envs=$($py -c "import sys; sys.path.insert(0, '.'); from tests.gpu_window_a_engine import _long_env as f
print(' '.join(f'{k}={v}' for k, v in f('$e').items() if k.startswith('MG_SPARSE') and k != 'MG_SPARSE_FROM'))")
  tag=${e//@/_}
  echo "== $e: $envs"
  env $envs MG_COLD_SIZES=262144,1040000 MG_B_STEPS=cold timeout 1800 $py tests/gpu_window_b.py 2>&1 \
    | tee "logs/window_sparse2_cold_$tag.log"
  env $envs MG_SPARSE_FROM=16384 timeout 2400 $py tests/gpu_window_a_engine.py -k decode needle copy --keep-going \
    --out "data/window_sparse2_engine_$tag.json" 2>&1 | tee "logs/window_sparse2_engine_$tag.log"
  env $envs MG_B_STEPS=needle timeout 1800 $py tests/gpu_window_b.py 2>&1 | tee "logs/window_sparse2_needle1m_$tag.log"
done
cp data/window_cold.json data/window_sparse2_cold.json || true
grep -hE 'PASS|FAIL|TTFT|ALL|needle|passing|x[0-9]' logs/window_sparse2_*.log | tail -150
