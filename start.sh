#!/usr/bin/env bash
# MemT-Harness one-command launcher.
# Sets up dependencies (uv, or python venv + pip as fallback) and starts the WebUI.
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

# Frontend: a prebuilt bundle ships in frontend/dist, so Node.js is NOT required.
# Rebuild only when the bundle is missing.
if [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[MemT-Harness] Building frontend (npm)..."
    (cd "$ROOT_DIR/frontend" && npm ci && npm run build)
  else
    echo "ERROR: frontend/dist is missing and npm was not found." >&2
    echo "Install Node.js, or restore the bundled frontend/dist directory." >&2
    exit 1
  fi
fi

echo "[MemT-Harness] WebUI: http://${HOST}:${PORT}"
echo "[MemT-Harness] Target llama-server: ${LLAMA_SERVER_URL:-http://127.0.0.1:18085}"

if command -v uv >/dev/null 2>&1; then
  # uv creates .venv and installs dependencies from pyproject.toml / uv.lock automatically.
  exec uv run uvicorn backend.main:app --host "$HOST" --port "$PORT"
else
  echo "[MemT-Harness] uv not found; falling back to python3 venv + pip."
  if [ ! -x "$ROOT_DIR/.venv/bin/uvicorn" ]; then
    python3 -m venv "$ROOT_DIR/.venv"
    "$ROOT_DIR/.venv/bin/pip" install -q --upgrade pip
    "$ROOT_DIR/.venv/bin/pip" install -q "fastapi>=0.115" "uvicorn[standard]>=0.32" \
      "httpx>=0.27" "pydantic>=2.9" "python-multipart>=0.0.12"
  fi
  exec "$ROOT_DIR/.venv/bin/uvicorn" backend.main:app --host "$HOST" --port "$PORT"
fi
