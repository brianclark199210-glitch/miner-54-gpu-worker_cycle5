#!/usr/bin/env bash
# Start Redis, the file API, and the CUDA gpu-worker loop.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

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
if [[ "${REDIS_URL}" == *127.0.0.1* || "${REDIS_URL}" == *localhost* \
   || "${FILE_API_URL}" == *127.0.0.1* || "${FILE_API_URL}" == *localhost* ]]; then
  if ! compose ps --status running --services 2>/dev/null | grep -qx redis \
    || ! compose ps --status running --services 2>/dev/null | grep -qx file-api; then
    compose up -d
  fi
fi

export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python virtualenv is missing at $ROOT/.venv" >&2
  exit 1
fi

"$PYTHON" -m gpu_worker check
exec "$PYTHON" -m gpu_worker worker
