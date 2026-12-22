#!/usr/bin/env bash
# LOCAL: window C (ARCHITECTURE §13 row C), the release gate on the built image. Real users never reach musegine:
# qwengine/deploy/window.sh (engine/swap_test.sh: GPU lock, failsafe timer) stops prod qwengine (users see downtime)
# and runs this script's --inner part, which starts a private compose project `musegine-wc`:
#   musegine  musegine:local on a snapshot (./musegine-canary), service settings from compose.musegine.yaml minus the
#             `qwengine` alias, published on 127.0.0.1:30401 only
#   litellm   prod's LiteLLM image, no DB, a config generated from prod's chat model entries pointed at
#             http://musegine:30000/v1, a throwaway master key, published on 127.0.0.1:4401 only
# on their own network (musegine-wc_default), then runs deploy/window_c.py against them. Both containers, the network
# and the temp config dir are removed on exit (trap; a timer at WINDOW_MIN + 3 min if this shell dies), then
# swap_test.sh starts qwengine again. Nothing touches the prod gateway container, its config, its DB or `cloudflare`.
# Only with the user's OK for this window. No CPU suites on the host during it.
#   musegine/deploy/window_c.sh                    every step (~35 min + ~3 min swaps)
#   musegine/deploy/window_c.sh --steps vip,queue  some steps (window_c.py --list)
#   musegine/deploy/window_c.sh --dry-run          generate + validate the private configs, start nothing
# Run musegine/deploy/check.sh first (dry run, changes nothing).
set -u
cd "$(dirname "$0")/../.." || exit 1
. musegine/deploy/lib.sh
WC=musegine-wc WMG=musegine-wc-musegine-1 MGP=30401 GWP=4401 MIN=${WINDOW_MIN:-60}

gen() {  # gen DIR: DIR/compose.json + DIR/litellm.yaml (+ the hook); the master key stays in $WC_KEY (env), no file
  MG_CODE=./musegine-canary docker compose --project-directory . -f "$D/compose.musegine.yaml" config --format json \
    > "$1/rendered.json" || return 1
  WC_DIR=$1 WC=$WC MGP=$MGP GWP=$GWP "$PY" - <<'EOF'
import json, os, shutil, yaml
d, env = os.environ['WC_DIR'], os.environ
cfg = yaml.safe_load(open('litellm.yaml'))                      # prod gateway config: read only
models = [m for m in cfg['model_list'] if (m.get('model_info') or {}).get('mode') != 'embedding']
for m in models:
    p = m['litellm_params']
    assert '//qwengine:30000' in p['api_base'], p['api_base']
    p['api_base'], p['api_key'] = 'http://musegine:30000/v1', 'none'  # the engine checks no key
    for k in [k for k in p if k.endswith('_cost_per_token')]:
        del p[k]                                                  # no spend tracking here
keep = ('callbacks', 'drop_params', 'reasoning_auto_summary', 'sse_keepalive_ping_interval_seconds')
ls = {k: v for k, v in (cfg.get('litellm_settings') or {}).items() if k in keep}
vols = [f'{d}/litellm.yaml:/app/config.yaml:ro']
if 'callbacks' in ls:
    shutil.copy('litellm_hooks.py', d)
    vols.append(f'{d}/litellm_hooks.py:/app/litellm_hooks.py:ro')
json.dump({'model_list': models, 'litellm_settings': ls}, open(f'{d}/litellm.yaml', 'w'), indent=1)  # JSON is YAML
mg = json.load(open(f'{d}/rendered.json'))['services']['musegine']
for k in ('networks', 'container_name'):
    mg.pop(k, None)                                               # no `qwengine` alias, default (private) network
mg.update(ports=[f'127.0.0.1:{env["MGP"]}:30000'], restart='no')
prod = yaml.safe_load(open('docker-compose.yaml'))['services']['litellm']
lit = {'image': prod['image'], 'command': ['--config', '/app/config.yaml', '--port', '4000'], 'volumes': vols,
       'ports': [f'127.0.0.1:{env["GWP"]}:4000'], 'restart': 'no',
       'environment': {'LITELLM_MASTER_KEY': '${WC_KEY:?}', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
                       'TZ': (prod.get('environment') or {}).get('TZ', 'UTC')}}
c = {'name': env['WC'], 'services': {'musegine': mg, 'litellm': lit}}
json.dump(c, open(f'{d}/compose.json', 'w'), indent=1)
# self-check: nothing in the private project can reach or impersonate prod
s = json.dumps(c)
assert 'qwengine' not in s and 'cloudflare' not in s and 'DATABASE_URL' not in s, 'prod name / network / DB leaked'
assert all(p.startswith('127.0.0.1:') for v in c['services'].values() for p in v['ports'])
os.remove(f'{d}/rendered.json')
print(f'  private gateway: {len(models)} models {[m["model_name"] for m in models]} -> http://musegine:30000/v1, '
      f'settings {sorted(ls)}, no DB; image {prod["image"]}')
EOF
}
wc_rm() {  # both containers + the network, whatever state they are in
  local ids; ids=$(docker ps -aq --filter "label=com.docker.compose.project=$WC")
  [ -z "$ids" ] || { docker stop -t 20 $ids >/dev/null 2>&1; docker rm -f $ids >/dev/null 2>&1; }
  docker network rm "${WC}_default" >/dev/null 2>&1
  return 0
}

case "${1:-}" in
--list) exec "$PY" "$D/window_c.py" --list ;;
--cleanup)  # the failsafe timer
  mkdir -p logs; exec >> logs/musegine-wc-failsafe.log 2>&1
  say "failsafe: removing the $WC containers"; wc_rm; rm -rf /tmp/musegine-wc.*; exit 0 ;;
--dry-run)
  tmp=$(mktemp -d /tmp/musegine-wc.XXXXXX) || exit 1; trap 'rm -rf "$tmp"' EXIT
  gen "$tmp" || exit 1
  WC_KEY=dry docker compose -f "$tmp/compose.json" config -q || { echo "generated compose invalid" >&2; exit 1; }
  echo "  private compose: services $(WC_KEY=dry docker compose -f "$tmp/compose.json" config --services | tr '\n' ' ')" \
       "network ${WC}_default, ports 127.0.0.1:$MGP (engine) 127.0.0.1:$GWP (gateway)"
  exit 0 ;;
--inner)
  shift
  ts=$(date +%Y%m%d-%H%M%S); unit=musegine-wc-cleanup-$ts
  tmp=$(mktemp -d /tmp/musegine-wc.XXXXXX) || exit 1             # 0700; generated configs never inside the repo
  systemd-run --user --quiet --unit="$unit" --on-active="$((MIN + 3))m" "$PWD/$D/window_c.sh" --cleanup \
    || { rm -rf "$tmp"; echo "cleanup timer not created; nothing started" >&2; exit 1; }
  done_() {
    trap - EXIT INT TERM
    docker logs "$WMG" > "logs/musegine-wc-$ts.log" 2>&1; say "musegine log: logs/musegine-wc-$ts.log"
    wc_rm; rm -rf "$tmp"; systemctl --user stop "$unit.timer" 2>/dev/null
    say "private containers removed"
  }
  trap done_ EXIT INT TERM
  WC_KEY="sk-wc-$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"; export WC_KEY
  gen "$tmp" || exit 1
  wc_rm                                                          # leftovers of an earlier run
  mkdir -p musecache  # (as the host user: a docker-created bind dir is root-owned and the uid-1000 engine cannot write it)
  docker compose -f "$tmp/compose.json" up -d >/dev/null 2>&1 || { say "private project failed to start"; exit 1; }
  wait_healthy "$WMG" 20 || { say "musegine not healthy"; docker logs --tail 50 "$WMG"; exit 1; }
  for _ in $(seq 60); do curl -sf -o /dev/null "http://127.0.0.1:$GWP/health/liveliness" && break; sleep 2; done
  say "musegine + private gateway up; running window_c.py $*"
  LITELLM_MASTER_KEY=$WC_KEY MG_URL=http://127.0.0.1:$MGP GATEWAY=http://127.0.0.1:$GWP MG_CONTAINER=$WMG \
    "$PY" "$D/window_c.py" "$@"
  exit $? ;;                                                     # (done_ runs on exit)
esac

# ------------------------------------------------------------------------- outer: checks, snapshot, the prod window
running "$QW" || { echo "$QW not running: window C runs before the cutover, from prod qwengine" >&2; exit 1; }
image_ok musegine >&2 || exit 1
b=$(busy)
if [ "$b" != 0 ] && [ "${FORCE:-0}" != 1 ]; then echo "prod busy ($b running+queued); retry or FORCE=1" >&2; exit 1; fi
mkdir -p logs
sync musegine musegine-canary
echo "$(stamp musegine) $(date +%Y%m%d-%H%M%S) window-c" > musegine-canary/LIVE_FROM
exec env WINDOW_MIN="$MIN" qwengine/deploy/window.sh "$MIN" "$D/window_c.sh" --inner "$@"
