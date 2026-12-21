#!/usr/bin/env bash
# LOCAL, after the cutover: a GPU test window for the dev tree while prod is the musegine container. Stops prod, runs
# CMD (failsafe timer restarts prod at MAX_MINUTES + 5), restarts prod and checks health + chat.
# Usage: musegine/deploy/window.sh MAX_MINUTES CMD [ARGS...]   (before the cutover: qwengine/deploy/window.sh)
exec env PROD=llm-musegine-1 "$(dirname "$0")/../../engine/swap_test.sh" "$@"
