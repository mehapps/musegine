#!/usr/bin/env bash
# LOCAL DRY-RUN CHECK before window C / the cutover. Starts nothing, needs no GPU: renders the compose config, lints the
# deploy scripts, checks every host path the service mounts, the image vs this tree's csrc, the gateway config the
# alias plan relies on (read only), window C's private gateway + engine project (window_c.sh --dry-run: generated in
# a temp dir, validated, deleted), and that the public deploy files hold no host details. Exit 0 = all OK.
#   musegine/deploy/check.sh --window-c   only the window C dry run
cd "$(dirname "$0")/../.." || exit 1
. musegine/deploy/lib.sh
fail=0
ok() { echo "  ok   $*"; }; bad() { echo "  FAIL $*"; fail=1; }
wc_dry() {
  echo "window C private project (dry run)"
  "$D/window_c.sh" --dry-run && ok "window_c.sh --dry-run: no qwengine alias, no cloudflare, no DB, 127.0.0.1 ports only" \
    || bad "window_c.sh --dry-run"
  "$D/window_c.sh" --list >/dev/null && ok "window_c.sh --list" || bad "window_c.sh --list"
}
if [ "${1:-}" = --window-c ]; then wc_dry; [ "$fail" = 0 ] && echo "CHECK PASSED" || echo "CHECK FAILED"; exit "$fail"; fi

echo "compose config"
if out=$("${COMPOSE[@]}" config --format json 2>&1); then
  ok "renders"
  echo "$out" | python3 -c '
import json, os, sys
s = json.load(sys.stdin)["services"]["musegine"]
bad = 0
for v in s["volumes"]:
    src = v["source"]
    made = src.rstrip("/").endswith(("musegine-live", "musecache", ".cache/musegine"))  # created by cutover / canary
    exists = os.path.exists(src)
    print("  " + ("ok  " if exists or made else "FAIL") + " mount " + src + " -> " + v["target"]
          + ("" if exists else " (created on first run)" if made else " MISSING"))
    bad |= not exists and not made
e = s["environment"]
for k in ("MG_MODEL", "MG_EDIT", "MG_DRAFTER", "MG_CACHE_DIR", "MG_CACHE_GB", "MG_CACHE_MIN_FREE_GB", "MG_CHUNK",
          "MG_SLOTS", "MG_PRIORITY", "MG_SPEC"):
    print(f"  info {k}={e.get(k)}")
print("  info aliases", s.get("networks", {}).get("default", {}).get("aliases"))
sys.exit(bad)
' || fail=1
else
  bad "docker compose config: $out"
fi
edit=models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors
[ -f "$edit" ] && ok "$edit" || bad "$edit missing (MG_EDIT: the served model is the uncensored edit)"
pub=$(find "$D" -maxdepth 1 -type f ! -name check.sh ! -name '*.pyc')
grep -nE "/home/|$(whoami)|$(hostname)" $pub && bad "host details in a public deploy file" \
  || ok "public deploy files: no home paths, user or host name"

echo "scripts"
for s in "$D"/*.sh; do bash -n "$s" && ok "bash -n $s" || bad "bash -n $s"; done
"$PY" -m py_compile "$D/window_c.py" && ok "py_compile window_c.py" || bad "py_compile window_c.py"
"$PY" "$D/window_c.py" --list >/dev/null && ok "window_c.py --list" || bad "window_c.py --list"
find "$D" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null

echo "image and gateway"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  image_ok musegine && ok "image $IMAGE built from this tree's csrc ($(tree_sha musegine | cut -c1-12))" || bad "image $IMAGE is stale"
else
  echo "  todo image $IMAGE not built yet: (cd musegine && docker build -t $IMAGE -f deploy/Dockerfile .)"
fi
[ "$(grep -c 'api_base: http://qwengine:30000/v1' litellm.yaml)" -ge 1 ] \
  && ok "gateway config: api_base http://qwengine:30000/v1 (musegine answers under that alias)" \
  || bad "gateway config has no 'api_base: http://qwengine:30000/v1' line: the alias plan doesn't apply"
command -v ffmpeg >/dev/null && ok "ffmpeg (window C video)" || bad "ffmpeg missing"
running "$QW" && ok "$QW running (window C / cutover start from it)" || echo "  info $QW not running"
running "$MG" && echo "  info $MG running (after the cutover: try.sh / canary.sh)" || ok "$MG not running"
wc_dry
echo "disk free: $(df -h --output=avail . | tail -1 | tr -d ' ') (musecache writes only above MG_CACHE_MIN_FREE_GB=30G)"
[ "$fail" = 0 ] && echo "CHECK PASSED" || echo "CHECK FAILED"
exit "$fail"
