#!/usr/bin/env bash
# LOCAL DEPLOYMENT SCRIPT (after the cutover). Run the musegine working tree on prod, uncommitted edits included: copy
# it into musegine-live (what the container mounts as /app), recreate the container (~1-2 min: load + graph capture),
# check /health + one chat + one image request. On failure the previous copy goes back and the container restarts on
# it. musegine-live.prev = the previous copy. Copies are rsync'd in place (renaming musegine-live would detach the bind
# mount). Refuses while requests are running / queued (FORCE=1 cuts them off) and when the image's extension was
# built from other csrc (kernel changes need `docker build` first). SRC=<dir> deploys another tree.
set -eu
cd "$(dirname "$0")/../.."      # the compose project dir
. musegine/deploy/lib.sh
ts=$(date +%Y%m%d-%H%M%S)
running "$MG" || { echo "$MG isn't running: musegine isn't live (see cutover.sh; before it, canary.sh)" >&2; exit 1; }
SRC=${SRC:-musegine}
image_ok "$SRC" >&2 || exit 1
b=$(busy)
if [ "$b" != 0 ] && [ "${FORCE:-0}" != 1 ]; then echo "prod busy ($b running+queued); retry or FORCE=1" >&2; exit 1; fi

from=$(stamp "$SRC")
mkdir -p musegine-live musegine-live.prev logs
sync musegine-live musegine-live.prev
sync "$SRC" musegine-live
echo "$from $ts" > musegine-live/LIVE_FROM
docker logs --tail 2000 "$MG" > "logs/musegine-pre-try-$ts.log" 2>&1
echo "trying $from, recreating $MG"
# recreate on musegine-live with no MG_* overrides (a canary's must not follow prod)
restart() { env $(env | grep -oE '^MG_[A-Z0-9_]+' | sed 's/^/-u /') "${COMPOSE[@]}" up -d --no-deps --force-recreate musegine >/dev/null 2>&1; }
check() { wait_healthy "$MG" 20 && chat_ok && image_chat_ok; }
restart
if check; then echo "live: $from (health + chat + image OK)"; exit 0; fi

echo "FAILED: putting the previous copy back ($(cat musegine-live.prev/LIVE_FROM 2>/dev/null || echo unknown))" >&2
docker logs --tail 2000 "$MG" > "logs/musegine-failed-try-$ts.log" 2>&1
sync musegine-live.prev musegine-live
restart
check && echo "rolled back, prod OK" >&2 || echo "WARNING: musegine not answering after rollback" >&2
exit 1
