#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

HOST="${MEMT_HARNESS_HOST:-127.0.0.1}"
PORT="${MEMT_HARNESS_PORT:-8787}"

if [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  echo "[memt-harness] Building frontend..."
  (cd "$ROOT_DIR/frontend" && npm run build)
fi

echo "[memt-harness] Starting on http://${HOST}:${PORT}"
echo "[memt-harness] Target llama-server: ${LLAMA_SERVER_URL:-http://127.0.0.1:18085}"
exec uv run uvicorn backend.main:app --host "$HOST" --port "$PORT"
