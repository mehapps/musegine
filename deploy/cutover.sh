#!/usr/bin/env bash
# LOCAL DEPLOYMENT SCRIPT. Switch the live model server from qwengine to musegine (after window C passed and the user
# said go).
# Usage:  musegine/deploy/cutover.sh                 prints the plan, changes nothing
#         musegine/deploy/cutover.sh --yes           does it (prod down ~3-5 min: stop, load, quick gate)
#         musegine/deploy/cutover.sh --rollback TS   manual / failsafe rollback of the run stamped TS
# Order: prechecks -> failsafe timer -> copy musegine -> musegine-live -> stop qwengine -> start musegine -> quick gate
#        (window_c.py image,gateway: straight and through the gateway) -> 0 restarts / OOMs -> disarm the timer.
# The gateway config is not edited: musegine answers under the network alias `qwengine` (compose.musegine.yaml), so
# rollback = musegine stopped, qwengine started. On any failure after qwengine stops the rollback runs; a systemd
# timer runs it too if this shell dies. qwengine's container, image, weights and ./qwcache are NOT deleted here:
# that is a separate step the user approves later (decision 14.10), see the end of the run's output.
set -u
cd "$(dirname "$0")/../.." || exit 1          # the compose project dir
. musegine/deploy/lib.sh
FAILSAFE_MIN=${FAILSAFE_MIN:-45}

rollback() {  # rollback TS
  say "ROLLBACK $1: back to qwengine"
  qwengine_back || return 1
  systemctl --user stop "musegine-cutover-failsafe-$1.timer" 2>/dev/null
  return 0
}
if [ "${1:-}" = --rollback ]; then
  mkdir -p logs; exec > >(tee -a "logs/cutover-musegine-rollback-${2:?TS}.log") 2>&1
  rollback "$2"; exit
fi

cat <<EOF
musegine cutover plan (nothing has changed yet):
  1. prechecks: files, image $IMAGE built from this tree's csrc, compose config, gateway reaches 'qwengine:30000',
     GPU lock, qwengine ($QW) running+healthy, GPU free otherwise, disk free
  2. systemd failsafe rollback in $FAILSAFE_MIN min
  3. rsync musegine -> musegine-live (previous copy -> musegine-live.prev)
  4. docker stop $QW  (PROD DOWN from here)
  5. compose up -d musegine; wait for healthy (up to 20 min; the first start hashes the weights)
  6. gate: window_c.py image,gateway (max image + json_schema, both API families via the gateway), 0 restarts, 0 OOMs
  7. disarm the timer. qwengine's container stays (stopped); its image, weights and ./qwcache are untouched.
  Any failure from step 4 on: musegine stopped, qwengine started + checked.
EOF
[ "${1:-}" = --yes ] || { echo "Run with --yes to do it."; exit 0; }

ts=$(date +%Y%m%d-%H%M); unit=musegine-cutover-failsafe-$ts
mkdir -p logs
exec > >(tee -a "logs/cutover-musegine-$ts.log") 2>&1
phase=pre
die() { say "STOP: $*"; exit 1; }
on_exit() {
  rc=$?
  if [ "$rc" != 0 ] && [ "$phase" != pre ] && [ "$phase" != done ]; then
    say "cutover failed in phase '$phase'"; rollback "$ts"
  elif [ "$rc" != 0 ]; then
    say "nothing was changed (failed before stopping qwengine)"; systemctl --user stop "$unit.timer" 2>/dev/null
  fi
}
trap on_exit EXIT
trap 'die "interrupted"' INT TERM

say "prechecks"
for f in "$D/compose.musegine.yaml" "$D/window_c.py" docker-compose.yaml .env musegine/server.py "$PY" \
         models/Muse-Glimmer-1.5-30B-NVFP4/config.json models/Muse-Glimmer-1.5-30B-NVFP4-assistant/model.safetensors \
         models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors; do
  [ -e "$f" ] || die "missing $f"
done
image_ok musegine || die "image check failed"
"${COMPOSE[@]}" config -q || die "compose config with the override is invalid"
grep -q 'api_base: http://qwengine:30000/v1' litellm.yaml || die "the gateway config doesn't point at qwengine:30000 (the alias plan)"
command -v systemd-run >/dev/null || die "systemd-run missing (needed for the failsafe)"
exec 9>/tmp/gpu.lock
flock -n 9 || die "GPU lock held (test window or another script)"
qwpids=" $(docker top "$QW" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ') "
others=$(gpu_apps | while IFS=', ' read -r pid name; do case "$qwpids" in *" $pid "*) ;; *) echo "$pid $name";; esac; done)
[ -z "$others" ] || die "GPU busy with a non-qwengine process: $others"
case "$(health "$QW")" in "running healthy"*) ;; *) die "qwengine is not running+healthy ($(health "$QW")): not cutting over from an unknown state";; esac
running "$MG" && die "$MG already running"
free_g=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
say "disk free: ${free_g}G (musecache writes only above MG_CACHE_MIN_FREE_GB, 30G by default)"
[ "$free_g" -ge 30 ] || say "WARNING: < 30G free: the SSD prefix cache stays read-only until space is freed"

systemd-run --user --quiet --unit="$unit" --on-active="${FAILSAFE_MIN}m" "$PWD/$D/cutover.sh" --rollback "$ts" \
  || die "failsafe timer not created"
say "failsafe armed: $unit runs '$D/cutover.sh --rollback $ts' in $FAILSAFE_MIN min unless disarmed"

mkdir -p musegine-live musegine-live.prev musecache ~/.cache/musegine/home
sync musegine-live musegine-live.prev && sync musegine musegine-live || die "copy to musegine-live failed"
echo "$(stamp musegine) $ts" > musegine-live/LIVE_FROM
docker logs --tail 5000 "$QW" > "logs/qwengine-$ts-pre-musegine.log" 2>&1
phase=qwengine_down
say "stopping qwengine"
docker stop "$QW" >/dev/null || die "docker stop $QW failed"
gpu_free_wait || die "GPU not free after stopping qwengine: $(gpu_apps)"

say "starting musegine"
for v in $(env | grep -oE '^MG_[A-Z0-9_]+'); do unset "$v"; done   # prod config = the compose defaults
mkdir -p musecache  # (host user owns it; see window_c.sh)
"${COMPOSE[@]}" up -d --no-deps --force-recreate musegine || die "compose up musegine failed"
wait_healthy "$MG" 20 || die "musegine not healthy: $(health "$MG")"
say "musegine healthy; nvidia-smi used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

say "gate: image, gateway"
timeout --foreground --kill-after=30 15m "$PY" "$D/window_c.py" --steps image,gateway 2>&1 | tee "logs/gate-$ts-musegine.txt"
[ "${PIPESTATUS[0]}" = 0 ] || die "gate failed, see logs/gate-$ts-musegine.txt"
[ "$(health "$MG")" = "running healthy 0" ] || die "musegine restarted / unhealthy during the gate: $(health "$MG")"
ooms=$(curl -sf "$URL/metrics" | awk '$1=="musegine_ooms_total" {print $2}')
[ "${ooms:-x}" = 0 ] || die "musegine reports OOMs: ${ooms:-unreadable}"

phase=done
systemctl --user stop "$unit.timer" 2>/dev/null || say "WARNING: could not disarm $unit: run 'systemctl --user stop $unit.timer' NOW"
say "CUTOVER DONE: musegine is live (gateway -> alias qwengine:30000). $QW is stopped, not removed."
say "Rollback: $D/cutover.sh --rollback $ts"
say "Later, only with the user's OK (decision 14.10), not done here: remove $QW and its image, models/Qwen4-35B-A3B-*,"
say "  ./qwcache; then point the gateway at a 'musegine' name and drop the alias."
