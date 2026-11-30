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

compose() {
  if docker info >/dev/null 2>&1; then
    docker compose "$@"
  else
    sudo docker compose "$@"
  fi
}

# The GPU host uses the VPS file API and Redis. Compose is only for a local stack.
redis_url="${REDIS_URL:-}"
file_api_url="${FILE_API_URL:-}"
if [[ "$redis_url" == *127.0.0.1* || "$redis_url" == *localhost* \
   || "$file_api_url" == *127.0.0.1* || "$file_api_url" == *localhost* ]]; then
  if ! compose ps --status running --services 2>/dev/null | grep -qx redis \
    || ! compose ps --status running --services 2>/dev/null | grep -qx file-api; then
    compose up -d
  fi
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python virtualenv is missing at $ROOT/.venv" >&2
  exit 1
fi

# The miner serves files on 8088. Stay up and retry if that process is down
# so PM2 does not mark the worker errored during a short outage.
until "$PYTHON" -m gpu_worker check; do
  echo "file API on port 8088 or Redis is not ready; retrying in 5s" >&2
  sleep 5
done
exec "$PYTHON" -m gpu_worker worker
