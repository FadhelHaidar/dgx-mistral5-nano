#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

# Load script-level settings from .env without overriding variables passed on the command line.
load_env() {
  [[ -f "$ENV_FILE" ]] || return 0
  local line key val
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*(#.*)?$ ]] && continue
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"
    val="${BASH_REMATCH[2]}"
    if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    case "$key" in
      HEAD_HOST|WORKER_HOST|REMOTE_DIR|API_HOST|API_PORT)
        if [[ -z "${!key+x}" ]]; then
          printf -v "$key" '%s' "$val"
        fi
        ;;
    esac
  done < "$ENV_FILE"
}

env_val() {
  local target="$1"
  if [[ -n "${!target+x}" ]]; then
    [[ -n "${!target}" ]] || return 1
    printf '%s' "${!target}"
    return 0
  fi
  [[ -f "$ENV_FILE" ]] || return 1
  local line key val found=""
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*(#.*)?$ ]] && continue
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"
    val="${BASH_REMATCH[2]}"
    if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    [[ "$key" == "$target" ]] && found="$val"
  done < "$ENV_FILE"
  [[ -n "$found" ]] || return 1
  printf '%s' "$found"
}

load_env

# Defaults run locally on dgx-1 and SSH to dgx-2.
# Set HEAD_HOST=dgx-1 to run from a laptop/bastion (with ProxyJump dgx-1 for dgx-2 in ~/.ssh/config).
HEAD_HOST="${HEAD_HOST:-}"
WORKER_HOST="${WORKER_HOST:-dgx-2}"
REMOTE_DIR="${REMOTE_DIR:-~/nemochonk-nano-cluster}"
REMOTE_COMPOSE="$REMOTE_DIR/docker-compose.yml"
REMOTE_ENV="$REMOTE_DIR/.env"
HEAD_COMPOSE="$SCRIPT_DIR/head/docker-compose.yml"
WORKER_COMPOSE="$SCRIPT_DIR/worker/docker-compose.yml"

PROJECT=nemochonk-nano-cluster
HEAD_CONTAINER=vllm-nemochonk-head
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
RAY_TIMEOUT=60

run_node() {
  local host="$1" cmd="$2"
  if [[ -z "$host" ]]; then
    bash -c "$cmd"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$cmd"
  fi
}

compose_file_for() {
  local host="$1" src="$2"
  if [[ -z "$host" ]]; then
    printf '%s' "$src"
  else
    printf '%s' "$REMOTE_COMPOSE"
  fi
}

sync_compose() {
  local host="$1" src="$2"
  [[ -n "$host" ]] || return 0
  run_node "$host" "mkdir -p $REMOTE_DIR && cat > $REMOTE_COMPOSE.tmp && mv $REMOTE_COMPOSE.tmp $REMOTE_COMPOSE" < "$src"
  if [[ -f "$ENV_FILE" ]]; then
    run_node "$host" "umask 077 && cat > $REMOTE_ENV.tmp && mv $REMOTE_ENV.tmp $REMOTE_ENV" < "$ENV_FILE"
  fi
}

remote_compose_cmd() {
  local file="$1"; shift
  printf 'if [ -f %s ]; then docker compose -p %s --env-file %s -f %s %s; else docker compose -p %s -f %s %s; fi' \
    "$REMOTE_ENV" "$PROJECT" "$REMOTE_ENV" "$file" "$*" "$PROJECT" "$file" "$*"
}

run_compose() {
  local host="$1" file="$2"; shift 2
  if [[ -z "$host" ]]; then
    local -a env_opt=()
    [[ -f "$ENV_FILE" ]] && env_opt=(--env-file "$ENV_FILE")
    docker compose -p "$PROJECT" "${env_opt[@]}" -f "$file" "$@"
  else
    run_node "$host" "$(remote_compose_cmd "$file" "$@")"
  fi
}

ensure_cache_dirs() {
  run_node "$1" "mkdir -p ~/.cache/huggingface ~/.cache/flashinfer ~/.cache/vllm ~/.triton"
}

container_state() {
  run_node "$1" "docker inspect -f '{{.State.Status}}' $2 2>/dev/null || echo missing"
}

fail_with_logs() {
  local host="$1" container="$2" reason="$3"
  echo "ERROR: $container on ${host:-local}: $reason. Recent logs:" >&2
  run_node "$host" "docker logs --tail 40 $container" >&2 || true
  exit 1
}

stop_node() {
  local host="$1" file="$2"
  if [[ -z "$host" ]]; then
    [[ -f "$file" ]] || return 0
    run_compose "$host" "$file" down
  else
    run_node "$host" "if [ -f $file ]; then $(remote_compose_cmd "$file" down); fi"
  fi
}

stop_cluster() {
  local rc=0
  echo "Stopping worker on $WORKER_HOST..."
  stop_node "$WORKER_HOST" "$(compose_file_for "$WORKER_HOST" "$WORKER_COMPOSE")" || rc=1
  echo "Stopping head on ${HEAD_HOST:-local}..."
  stop_node "$HEAD_HOST" "$(compose_file_for "$HEAD_HOST" "$HEAD_COMPOSE")" || rc=1
  return "$rc"
}

start_cluster() {
  local head_file worker_file
  [[ -f "$HEAD_COMPOSE" ]] || { echo "ERROR: missing $HEAD_COMPOSE" >&2; exit 1; }
  [[ -f "$WORKER_COMPOSE" ]] || { echo "ERROR: missing $WORKER_COMPOSE" >&2; exit 1; }
  if ! env_val HEAD_IP >/dev/null || ! env_val WORKER_IP >/dev/null; then
    echo "ERROR: HEAD_IP and WORKER_IP must be set in $ENV_FILE (copy .env.example to .env) or the environment" >&2
    exit 1
  fi
  if [[ -z "$HEAD_HOST" ]]; then
    run_compose "" "$HEAD_COMPOSE" config -q
    run_compose "" "$WORKER_COMPOSE" config -q
  fi

  # Tear down both nodes first to prevent JIT cache skew and stale Ray actors.
  stop_cluster

  ensure_cache_dirs "$HEAD_HOST"
  ensure_cache_dirs "$WORKER_HOST"

  head_file="$(compose_file_for "$HEAD_HOST" "$HEAD_COMPOSE")"
  worker_file="$(compose_file_for "$WORKER_HOST" "$WORKER_COMPOSE")"
  sync_compose "$HEAD_HOST" "$HEAD_COMPOSE"
  sync_compose "$WORKER_HOST" "$WORKER_COMPOSE"

  echo "Starting head on ${HEAD_HOST:-local}..."
  run_compose "$HEAD_HOST" "$head_file" up -d

  echo "Waiting for Ray head on ${HEAD_HOST:-local} (timeout ${RAY_TIMEOUT}s)..."
  local elapsed=0 state
  while ! run_node "$HEAD_HOST" "docker exec $HEAD_CONTAINER ray status >/dev/null 2>&1"; do
    state="$(container_state "$HEAD_HOST" "$HEAD_CONTAINER")"
    case "$state" in
      exited|dead|restarting|missing) fail_with_logs "$HEAD_HOST" "$HEAD_CONTAINER" "$state" ;;
    esac
    if (( elapsed >= RAY_TIMEOUT )); then
      fail_with_logs "$HEAD_HOST" "$HEAD_CONTAINER" "Ray not ready after ${RAY_TIMEOUT}s"
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  echo "Starting worker on $WORKER_HOST..."
  run_compose "$WORKER_HOST" "$worker_file" up -d

  echo "Containers started in background."
  if [[ -n "$HEAD_HOST" ]]; then
    echo "Monitor startup: ssh $HEAD_HOST \"docker logs -f --tail 30 $HEAD_CONTAINER\""
  else
    echo "Monitor startup: docker logs -f --tail 30 $HEAD_CONTAINER"
  fi
  echo "Check readiness: bash $0 status"
}

status_cluster() {
  echo "=== Head (${HEAD_HOST:-local}) ==="
  run_compose "$HEAD_HOST" "$(compose_file_for "$HEAD_HOST" "$HEAD_COMPOSE")" ps || true
  echo "=== Worker ($WORKER_HOST) ==="
  run_compose "$WORKER_HOST" "$(compose_file_for "$WORKER_HOST" "$WORKER_COMPOSE")" ps || true
  echo "=== Ray ==="
  run_node "$HEAD_HOST" "docker exec $HEAD_CONTAINER ray status 2>/dev/null" || echo "Ray unavailable"
  echo "=== API ==="
  local health_host="$API_HOST"
  [[ "$health_host" == "0.0.0.0" ]] && health_host="127.0.0.1"
  if run_node "$HEAD_HOST" "curl -sf http://$health_host:$API_PORT/health >/dev/null"; then
    echo "Healthy (port $API_PORT)"
  else
    echo "Starting or unreachable (port $API_PORT)"
  fi
}

case "${1:-}" in
  start|restart) start_cluster ;;
  stop) stop_cluster ;;
  status) status_cluster ;;
  *)
    echo "Usage: $0 {start|stop|restart|status}" >&2
    exit 1
    ;;
esac
