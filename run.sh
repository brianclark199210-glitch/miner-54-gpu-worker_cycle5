#!/usr/bin/env bash
# One GPU worker, in the foreground, so PM2 fork mode can track it.
# From this directory:
#   ./run.sh
# That hands the process to PM2. Inside PM2 the same script loads .env,
# checks Redis and the file API, then replaces itself with the worker.
# Do not use PM2 cluster mode. One process owns the GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
APP_NAME="gpu-worker"

if [[ -z "${pm_id:-}" ]]; then
  if ! command -v pm2 >/dev/null 2>&1; then
    echo "pm2 is not installed." >&2
    exit 1
  fi
  # Drop a worker that was started outside PM2 so two processes do not share the GPU.
  if pgrep -f '[p]ython -m gpu_worker worker' >/dev/null 2>&1; then
    pkill -f '[p]ython -m gpu_worker worker' || true
    sleep 1
  fi
  if pm2 describe "$APP_NAME" >/dev/null 2>&1; then
    exec pm2 restart "$APP_NAME" --update-env
  fi
  exec pm2 start "$ROOT/run.sh" --name "$APP_NAME" --interpreter bash --cwd "$ROOT"
fi

if [[ ! -f .env ]]; then
  echo "Missing .env. Copy .env.example and set FILE_API_TOKEN." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

if [[ -z "${FILE_API_TOKEN:-}" ]]; then
  echo "Set FILE_API_TOKEN in .env before starting." >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Model weights go on the volume. The container disk is too small for FLUX.
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python virtualenv is missing at $ROOT/.venv" >&2
  exit 1
fi

is_local() {
  local url="$1"
  [[ "$url" == *127.0.0.1* || "$url" == *localhost* ]]
}

have_docker() {
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    return 0
  fi
  command -v sudo >/dev/null 2>&1 && sudo docker info >/dev/null 2>&1
}

compose() {
  if docker info >/dev/null 2>&1; then
    docker compose "$@"
  else
    sudo docker compose "$@"
  fi
}

start_host_redis() {
  if ! is_local "$redis_url"; then
    return 0
  fi
  if ! command -v redis-server >/dev/null 2>&1; then
    echo "redis-server is not installed and Docker is not available." >&2
    return 0
  fi
  local redis_host redis_port redis_password
  IFS=' ' read -r redis_host redis_port redis_password < <("$PYTHON" - <<'PY'
import os
from urllib.parse import urlparse
parsed = urlparse(os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0"))
print(f"{parsed.hostname or '127.0.0.1'} {parsed.port or 6379} {parsed.password or ''}")
PY
)
  local ping_args=(-h 127.0.0.1 -p "$redis_port")
  if [[ -n "$redis_password" ]]; then
    ping_args+=(-a "$redis_password")
  fi
  if command -v redis-cli >/dev/null 2>&1 \
    && redis-cli "${ping_args[@]}" ping 2>/dev/null | grep -qx PONG; then
    return 0
  fi
  mkdir -p "$ROOT/data/redis"
  local server_args=(
    --daemonize yes
    --bind 0.0.0.0
    --port "$redis_port"
    --protected-mode yes
    --appendonly yes
    --dir "$ROOT/data/redis"
    --pidfile "$ROOT/data/redis/redis.pid"
    --logfile "$ROOT/data/redis/redis.log"
  )
  if [[ -n "$redis_password" ]]; then
    server_args+=(--requirepass "$redis_password")
  fi
  redis-server "${server_args[@]}"
}

start_host_file_api() {
  if ! is_local "$file_api_url"; then
    return 0
  fi
  if "$PYTHON" - <<'PY' >/dev/null 2>&1
import os
import urllib.request
url = os.environ["FILE_API_URL"].rstrip("/") + "/health"
urllib.request.urlopen(url, timeout=2).read()
PY
  then
    return 0
  fi
  if pgrep -f '[p]ython -m gpu_worker file-api' >/dev/null 2>&1; then
    return 0
  fi
  mkdir -p "$ROOT/data/files"
  nohup "$PYTHON" -m gpu_worker file-api >>"$ROOT/data/file-api.log" 2>&1 &
  disown || true
}

# The GPU host uses the VPS file API and Redis. A local stack is only for
# localhost URLs. This container has no Docker, so that stack runs on the host.
redis_url="${REDIS_URL:-}"
file_api_url="${FILE_API_URL:-}"
if is_local "$redis_url" || is_local "$file_api_url"; then
  if have_docker; then
    if ! compose ps --status running --services 2>/dev/null | grep -qx redis \
      || ! compose ps --status running --services 2>/dev/null | grep -qx file-api; then
      compose up -d
    fi
  else
    echo "Docker is not available. Starting Redis and the file API on the host." >&2
    start_host_redis
    start_host_file_api
  fi
fi

# Stay up and retry if the file API or Redis is down
# so PM2 does not mark the worker errored during a short outage.
until "$PYTHON" -m gpu_worker check; do
  echo "file API or Redis is not ready; retrying in 5s" >&2
  sleep 5
done
exec "$PYTHON" -m gpu_worker worker
