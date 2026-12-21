# Sourced by the deploy scripts (from the compose project dir, the parent of this repo's checkout). LOCAL deployment
# helpers: container names, compose files, the code copy, health and a chat check.
MG=llm-musegine-1 QW=llm-qwengine-1 IMAGE=musegine:local URL=http://127.0.0.1:30000
D=musegine/deploy
COMPOSE=(docker compose -f docker-compose.yaml -f "$D/compose.musegine.yaml")
PY=${MG_PY:-musegine/.venv/bin/python}   # host-side checks only (CPU): CUDA_VISIBLE_DEVICES is cleared for it
export CUDA_VISIBLE_DEVICES=

say() { echo "[$(date +%T)] $*"; }
health() { docker inspect -f '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}} {{.RestartCount}}' "$1" 2>/dev/null; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
gpu_apps() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null; }
gpu_free_wait() { for _ in $(seq 90); do [ -z "$(gpu_apps)" ] && return 0; sleep 1; done; return 1; }

# the code copy the container mounts: no venvs, toolkits, big data or the host's .so (the image has its own build)
sync() { rsync -a --delete --exclude .git --exclude '.venv*' --exclude __pycache__ --exclude /third_party \
  --exclude /third_party_ref --exclude /build --exclude /logs --exclude '/data/*.pt' --exclude /data/gpu_ref \
  --exclude '/musegine_ext/*.so' "$1/" "$2/"; }
stamp() { echo "$(git -C "$1" rev-parse --short HEAD 2>/dev/null || echo nocommit)$(git -C "$1" diff --quiet HEAD -- 2>/dev/null || echo +dirty)"; }

# the image's csrc sha must match the tree's, or musegine_ext refuses to load (rebuild the image)
image_sha() { docker run --rm --entrypoint cat "$IMAGE" /opt/musegine_ext/CSRC_SHA 2>/dev/null; }
tree_sha() { "$PY" -c "import sys; sys.path.insert(0, '$1/csrc'); import toolchain; print(toolchain.sources_sha())"; }
image_ok() {  # image_ok TREE
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not built: (cd musegine && docker build -t $IMAGE -f deploy/Dockerfile .)"; return 1; }
  [ "$(image_sha)" = "$(tree_sha "$1")" ] || { echo "image $IMAGE was built from other csrc than $1: rebuild it"; return 1; }
}

busy() { curl -sf -m 5 "$URL/metrics" | awk '/^(qwengine|musegine)_(running|queue_depth) /{s+=$2} END{print s+0}' || echo 0; }

post() {  # post BODY: 200 + a non-empty answer (effort low: reasoning comes first, so leave it room)
  curl -sf -m 300 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$1" |
    python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; assert (m.get('content') or '').strip()"
}
chat_ok() { post '{"model":"m","messages":[{"role":"user","content":"Say OK."}],"max_tokens":1024,"reasoning_effort":"low"}'; }
image_chat_ok() {
  local img; img=$("$PY" -c "import base64,io; from PIL import Image; b=io.BytesIO(); Image.new('RGB',(64,64),(255,0,0)).save(b,'PNG'); print(base64.b64encode(b.getvalue()).decode())")
  post '{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'"$img"'"}},{"type":"text","text":"What color is this image? One word."}]}],"max_tokens":1024,"reasoning_effort":"low"}'
}
wait_healthy() {  # wait_healthy CONTAINER MINUTES: running + healthy with no restart, else 1
  for _ in $(seq $(($2 * 6))); do
    case "$(health "$1")" in "running healthy 0") return 0;; "running starting 0") ;; *) return 1;; esac
    sleep 10
  done
  return 1
}
up_musegine() {  # up_musegine CODE_DIR [--force-recreate]: start musegine on CODE_DIR, wait for health + a chat
  MG_CODE=$1 "${COMPOSE[@]}" up -d --no-deps ${2:-} musegine >/dev/null 2>&1 || return 1
  wait_healthy "$MG" 20 && chat_ok
}
qwengine_back() {  # musegine stopped, qwengine started + health + chat (no-op parts are harmless)
  "${COMPOSE[@]}" stop musegine >/dev/null 2>&1
  gpu_free_wait
  docker start "$QW" >/dev/null || { say "WARNING: docker start $QW failed"; return 1; }
  for _ in $(seq 120); do curl -sf -o /dev/null "$URL/health" && break; sleep 5; done
  if chat_ok; then say "qwengine back: health + chat OK"; else say "WARNING: qwengine not answering: docker logs --tail 50 $QW"; return 1; fi
}
