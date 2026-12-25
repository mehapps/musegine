#!/usr/bin/env bash
# Drafter r3 retrain, one chunk per window (DRAFTER_PLAN.md §4). Prod is down for the whole window; every chunk ends
# on a checkpoint / an atomic shard and exits before HOURS, so window.sh's prod restore runs on time. Run it through
# ../qwengine/deploy/window.sh with MAX_MINUTES = 60 x HOURS + 10, e.g.
#   ../qwengine/deploy/window.sh 370 ./window_drafter_train.sh gen 6
#   ../qwengine/deploy/window.sh 370 ./window_drafter_train.sh train 6
#   ../qwengine/deploy/window.sh 100 ./window_drafter_train.sh eval 1.5 ~/llm/drafter_train/export
# Modes:
#   gen HOURS        Glimmer's answers to DIR/prompts.jsonl (train/gen_data.py gen; resumable, answered ids skipped)
#   train HOURS      the held-out records once (gen_data.py heldout), then until HOURS: tap the ring to its budget
#                    (gen_data.py tap: deletes the shards the last checkpoint consumed first) and train on it
#                    (train_drafter.py: checkpoint every 20 min, exit 3 = ring empty -> tap again); then export and a
#                    200-record held-out replay, new vs base (eval_accept.py, GPU)
#   eval HOURS DIR   gate 1: the full held-out replay of DIR vs base; gate 2: window B's spec step (tok/s + spec on ==
#                    off) with base, DIR, DIR, base (interleaved; MG_DRAFTER, MG_CAL_W from DIR/cal_w.txt if there)
# DIR = $MG_TRAIN_DIR (default ~/llm/drafter_train); MG_TRAIN_ARGS: extra train_drafter.py flags (e.g. --lr 1e-5).
# Logs: logs/window_drafter_train_<mode>_<time>.log.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-gpu/bin/python
mode=${1:?gen|train|eval}
hours=${2:?HOURS}
D=${MG_TRAIN_DIR:-$HOME/llm/drafter_train}
BASE=${MG_DRAFTER:-$HOME/llm/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}
EXPORT=${MG_DRAFTER_EXPORT:-$D/export_$(date +%m%d_%H%M)}  # (one per window: rollback = retrain from an older one)
mkdir -p logs "$D"
log=logs/window_drafter_train_${mode}_$(date +%m%d_%H%M).log
exec > >(tee -a "$log") 2>&1
end=$(( $(date +%s) + ${hours%.*} * 3600 + $(awk "BEGIN{print int((${hours} - int(${hours})) * 3600)}") ))
tleft() {  # seconds left minus a margin in seconds ($1), at least 60
  local s=$(( end - $(date +%s) - ${1:-0} ))
  echo $(( s > 60 ? s : 60 ))
}
next_shard() { $py -c "import json,sys; print(json.load(open(sys.argv[1]))['next_shard'])" "$D/tap/cursor.json" 2>/dev/null || echo 0; }
left_h() {  # hours left minus a margin in minutes ($1)
  awk -v s=$(( end - $(date +%s) - ${1:-0} * 60 )) 'BEGIN{h = s / 3600; print (h > 0 ? h : 0)}'
}
echo "== window drafter_train $mode ${hours} h: $(date), dir $D"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true
df -h "$D" | tail -1

case "$mode" in
gen)
  timeout "$(tleft)" $py train/gen_data.py gen --dir "$D" --slots 8 --hours "$(left_h 12)" || \
    echo 'gen exited non-zero (see above)'
  $py train/gen_data.py estimate --dir "$D" || true
  ;;
train)
  timeout 1800 $py train/gen_data.py heldout --dir "$D" --max-seqs 400 || echo 'heldout tap failed (see above)'
  while :; do
    h=$(left_h 25)
    awk -v h="$h" 'BEGIN{exit !(h > 0.25)}' || break
    before=$(next_shard)
    timeout "$(tleft)" $py train/gen_data.py tap --dir "$D" --budget-gb "${MG_TAP_GB:-75}" \
      --hours "$(awk -v h="$h" 'BEGIN{print h / 3}')" || { echo 'tap failed'; break; }
    n=$(find "$D/tap" -name 'tap-*.pt' 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] || { echo 'no tap shards left: all epochs trained'; break; }
    set +e
    # shellcheck disable=SC2086
    timeout "$(tleft)" $py train/train_drafter.py --data "$D" --hours "$(left_h 20)" --margin-s 60 ${MG_TRAIN_ARGS:-}
    rc=$?
    set -e
    echo "train_drafter exit $rc"
    [ "$rc" -eq 3 ] || break  # (0: deadline / max steps; else an error)
    [ "$(next_shard)" != "$before" ] || { echo 'ring dry and nothing new to tap: all epochs trained'; break; }
  done
  if [ -f "$D/run/ckpt.pt" ]; then
    timeout 900 $py train/train_drafter.py --data "$D" --export "$EXPORT" --export-only || echo 'export failed'
    timeout "$(tleft 120)" $py train/eval_accept.py --drafter "$EXPORT" --base "$BASE" \
      --data "$D/heldout" --max-seqs 200 --out "$D/eval_$(date +%m%d_%H%M)" || echo 'eval failed or out of time'
  fi
  grep -h '"step"' "$D/run/train_log.jsonl" 2>/dev/null | tail -3 || true
  ;;
eval)
  new=${3:?DIR of the exported drafter}
  timeout 2400 $py train/eval_accept.py --drafter "$new" --base "$BASE" --data "$D/heldout" \
    --out "$D/eval_full_$(date +%m%d_%H%M)" || echo 'eval_accept failed'
  for dr in "$BASE" "$new" "$new" "$BASE"; do
    echo "== window B spec, MG_DRAFTER=$dr"
    cw=$(cat "$dr/cal_w.txt" 2>/dev/null || true)  # (its CAL_W refit, DRAFTER_PLAN.md §5; none = spec.py's)
    MG_CAL_W="$cw" MG_DRAFTER="$dr" MG_SPEC_STATS=1 MG_B_STEPS=spec timeout 1200 $py tests/gpu_window_b.py 2>&1 \
      | grep -h "tok/s (target\|spec on\|FAIL\|passed in\|ms/step d " || echo "window B failed ($dr)"
  done
  ;;
*) echo "unknown mode $mode"; exit 2 ;;
esac
echo "== done $(date), $(( (end - $(date +%s)) / 60 )) min to spare"
df -h "$D" | tail -1
