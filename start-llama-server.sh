#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

BIN="${LLAMA_SERVER_BIN:-llama-server}"
MODEL="${MEMT_MODEL_PATH:-}"
MEMT="${MEMT_ADAPTER_PATH:-}"
STATE_FILE="${MEMT_STATE_FILE:-$HOME/.memt-harness/memt_state.gguf}"
LEDGER_FILE="${MEMT_LEDGER_FILE:-}"
MMPROJ="${MEMT_MMPROJ_PATH:-}"
CTX_SIZE="${MEMT_CTX_SIZE:-32768}"
NGL="${MEMT_NGL:-99}"
KV_TYPE="${MEMT_KV_CACHE_TYPE:-f16}"
FLASH_ATTN="${MEMT_FLASH_ATTN:-auto}"
HOST="${MEMT_SERVER_HOST:-127.0.0.1}"
PORT="${MEMT_SERVER_PORT:-18085}"

if [ -z "$MODEL" ]; then
  echo "ERROR: MEMT_MODEL_PATH が未設定です。.env.example を .env にコピーして設定するか環境変数で指定してください。" >&2
  exit 1
fi

# Expand leading ~
STATE_FILE="${STATE_FILE/#\~/$HOME}"
mkdir -p "$(dirname "$STATE_FILE")"

ARGS=("$BIN" "-m" "$MODEL")
[ -n "$MEMT" ] && ARGS+=("--memt" "$MEMT")
[ -n "$STATE_FILE" ] && ARGS+=("--memt-state-file" "$STATE_FILE")
[ -n "$LEDGER_FILE" ] && ARGS+=("--memt-ledger-file" "${LEDGER_FILE/#\~/$HOME}")
[ -n "$MMPROJ" ] && ARGS+=("--mmproj" "$MMPROJ")

ARGS+=("--host" "$HOST" "--port" "$PORT" "-ngl" "$NGL" "-c" "$CTX_SIZE" "-np" "1")

if [ "$KV_TYPE" != "f16" ]; then
  ARGS+=("-ctk" "$KV_TYPE" "-ctv" "$KV_TYPE")
fi
if [ "$FLASH_ATTN" = "on" ] || [ "$FLASH_ATTN" = "off" ]; then
  ARGS+=("-fa" "$FLASH_ATTN")
fi
if [ -n "${MEMT_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA=(${MEMT_EXTRA_ARGS})
  ARGS+=("${EXTRA[@]}")
fi

[ -n "${MEMT_CUDA_VISIBLE_DEVICES:-}" ] && export CUDA_VISIBLE_DEVICES="$MEMT_CUDA_VISIBLE_DEVICES"
[ -n "${MEMT_LD_LIBRARY_PATH:-}" ] && export LD_LIBRARY_PATH="$MEMT_LD_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"

echo "[start-llama-server] ctx_size=${CTX_SIZE}, kv=${KV_TYPE}, host=${HOST}:${PORT}"
exec "${ARGS[@]}"
