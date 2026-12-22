#!/usr/bin/env bash
# LOCAL, after the cutover only: run the dev tree (./musegine, or SRC=<dir>) as the live server for CMD's duration, then
# put prod back: recreates the musegine container on musegine-canary (~1-2 min blip), runs CMD, recreates it on
# musegine-live (another blip). --keep-on-pass leaves the canary serving (then ship with try.sh).
# Before the cutover it refuses: it would put musegine behind the prod gateway (real traffic). Window C runs through
# window_c.sh (private gateway) instead.
# Usage: musegine/deploy/canary.sh [--keep-on-pass] CMD [ARGS...]   (CMD runs from the project dir)
# Refuses while prod has running / queued requests (FORCE=1 overrides). CMD is cut off after CANARY_MIN (default 15)
# minutes. MG_* overrides in the environment apply to the canary only.
set -u
cd "$(dirname "$0")/../.." || exit 1
. musegine/deploy/lib.sh
if running "$QW"; then
  echo "$QW is prod (before the cutover): canary.sh would serve real traffic from musegine; use window_c.sh" >&2; exit 2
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
