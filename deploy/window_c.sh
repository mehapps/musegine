#!/usr/bin/env bash
# LOCAL: window C (ARCHITECTURE §13 row C), the release gate on the built image: canary.sh stops qwengine, serves the
# dev tree from musegine:local behind the gateway (alias `qwengine`), runs deploy/window_c.py, and puts qwengine back,
# whatever happened. Only with the user's OK for this window (it takes prod down to swap, ~2 x 1-2 min, and real
# traffic is served by musegine meanwhile). No CPU suites on the host during it.
#   musegine/deploy/window_c.sh                    every step (~35 min + ~3 min swaps)
#   musegine/deploy/window_c.sh --steps vip,queue  some steps (window_c.py --list)
# Run musegine/deploy/check.sh first (dry run, changes nothing).
cd "$(dirname "$0")/../.." || exit 1
. musegine/deploy/lib.sh
[ "${1:-}" = --list ] && exec "$PY" "$D/window_c.py" --list
exec env CANARY_MIN="${CANARY_MIN:-60}" "$D/canary.sh" "$PY" "$D/window_c.py" "$@"
