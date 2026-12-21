#!/usr/bin/env bash
# LOCAL: run the dev tree (./musegine, or SRC=<dir>) as the live server for CMD's duration, then put prod back.
# Two modes, picked from what is running:
#   before the cutover (qwengine is prod): a GPU window. Takes the GPU lock, arms a failsafe timer (musegine stopped,
#     qwengine started, at CANARY_MIN + 10 min even if this shell dies), stops qwengine, starts musegine on a snapshot
#     (musegine-canary), runs CMD, then stops musegine and starts qwengine again. Prod is musegine for CMD's duration:
#     the gateway reaches it under the alias `qwengine` (real traffic flows to it). Only with the user's OK per window.
#   after the cutover (musegine is prod): recreates the container on musegine-canary (~1-2 min blip), runs CMD,
#     recreates it on musegine-live (another blip). --keep-on-pass leaves the canary serving (then ship with try.sh).
# Usage: musegine/deploy/canary.sh [--keep-on-pass] CMD [ARGS...]   (CMD runs from the project dir)
#        musegine/deploy/canary.sh --restore    the failsafe: musegine stopped, qwengine started
# Refuses while prod has running / queued requests (FORCE=1 overrides). CMD is cut off after CANARY_MIN (default 15)
# minutes. MG_* overrides in the environment apply to the canary only.
set -u
cd "$(dirname "$0")/../.." || exit 1
. musegine/deploy/lib.sh
if [ "${1:-}" = --restore ]; then
  mkdir -p logs; exec >> logs/musegine-canary-failsafe.log 2>&1
  say "failsafe: back to qwengine"; qwengine_back; exit
fi
keep=0; [ "${1:-}" = --keep-on-pass ] && { keep=1; shift; }
[ $# -gt 0 ] || { echo "need a command" >&2; exit 2; }
ts=$(date +%Y%m%d-%H%M%S); MIN=${CANARY_MIN:-15}; SRC=${SRC:-musegine}
image_ok "$SRC" >&2 || exit 1
b=$(busy)
if [ "$b" != 0 ] && [ "${FORCE:-0}" != 1 ]; then echo "prod busy ($b running+queued); retry or FORCE=1" >&2; exit 1; fi
mkdir -p logs
sync "$SRC" musegine-canary
echo "$(stamp "$SRC") $ts canary" > musegine-canary/LIVE_FROM
clean() { for v in $(env | grep -oE '^MG_[A-Z0-9_]+'); do unset "$v"; done; }  # canary overrides stay with the canary

if running "$QW"; then  # ---------------------------------------------------------- before the cutover: a GPU window
  [ $keep = 0 ] || { echo "--keep-on-pass before the cutover is a cutover: use cutover.sh" >&2; exit 2; }
  exec 9>/tmp/gpu.lock
  flock -n 9 || { echo "GPU lock held (another window or render)" >&2; exit 1; }
  qwpids=" $(docker top "$QW" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ') "
  others=$(gpu_apps | while IFS=', ' read -r pid name; do case "$qwpids" in *" $pid "*) ;; *) echo "$pid $name";; esac; done)
  [ -z "$others" ] || { echo "GPU busy with: $others" >&2; exit 1; }
  unit=musegine-canary-failsafe-$ts
  systemd-run --user --quiet --unit="$unit" --on-active="$((MIN + 10))m" "$PWD/$D/canary.sh" --restore \
    || { echo "failsafe timer not created; nothing changed" >&2; exit 1; }
  restore() {
    trap - EXIT INT TERM
    docker logs "$MG" > "logs/musegine-canary-$ts.log" 2>&1; say "canary server log: logs/musegine-canary-$ts.log"
    qwengine_back && systemctl --user stop "$unit.timer" 2>/dev/null
  }
  trap restore EXIT INT TERM
  docker logs --tail 3000 "$QW" > "logs/qwengine-pre-canary-$ts.log" 2>&1
  say "stopping qwengine; musegine canary up ($(cat musegine-canary/LIVE_FROM))"
  docker stop "$QW" >/dev/null
  gpu_free_wait || { say "GPU not free after stopping qwengine: $(gpu_apps)"; exit 1; }
  up_musegine ./musegine-canary --force-recreate || { say "canary failed to come up"; docker logs --tail 50 "$MG"; exit 1; }
  say "canary serving; running: $*"
  timeout --kill-after=30 "${MIN}m" "$@"; rc=$?
  say "test rc=$rc"
  exit $rc                      # (restore runs on exit)
fi

# ------------------------------------------------------------------------------------ after the cutover: recreate
running "$MG" || { echo "neither $QW nor $MG is running: nothing to canary against" >&2; exit 1; }
back() { say "back to musegine-live"
  docker logs "$MG" > "logs/musegine-canary-$ts.log" 2>&1; say "canary server log: logs/musegine-canary-$ts.log"
  clean
  up_musegine ./musegine-live --force-recreate && say "prod back on musegine-live: health + chat OK" \
    || say "WARNING: musegine-live not healthy: docker logs --tail 50 $MG"; }
docker logs --tail 3000 "$MG" > "logs/musegine-pre-canary-$ts.log" 2>&1
say "canary: $MG -> musegine-canary ($(cat musegine-canary/LIVE_FROM))"
if ! up_musegine ./musegine-canary --force-recreate; then say "canary failed to come up"; docker logs --tail 50 "$MG"; back; exit 1; fi
say "canary serving; running: $*"
timeout --kill-after=30 "${MIN}m" "$@"; rc=$?
say "test rc=$rc"
if [ $rc = 0 ] && [ $keep = 1 ]; then say "canary kept serving (MG_CODE=./musegine-canary); ship with try.sh"; exit 0; fi
back; exit $rc
