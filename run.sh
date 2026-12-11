#!/usr/bin/env bash
# run.sh — convenience launcher for the Mini RAG Pipeline.
#
# Usage:
#   ./run.sh              # load .env if present, then start on port 3000
#   ./run.sh --install    # pip install -r requirements.txt first
#   ./run.sh --port 8080  # custom port
set -euo pipefail

cd "$(dirname "$0")"

# --- parse args ---
INSTALL=0
PORT=3000
while [[ $# -gt 0 ]]; do
  case "$1" in
    --install) INSTALL=1; shift ;;
    --port)    PORT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# --- optionally install deps ---
if [[ "$INSTALL" -eq 1 ]]; then
  echo ">> Installing dependencies..."
  python3 -m pip install -r requirements.txt
fi

# --- load .env if it exists ---
if [[ -f .env ]]; then
  echo ">> Loading .env"
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
elif [[ ! -f .z-ai-config ]]; then
  echo ">> WARNING: no .env or .z-ai-config found."
  echo ">> Copy .env.example to .env and fill in your API credentials,"
  echo ">> or generation will be disabled (retrieval still works)."
fi

echo ">> Starting server on http://0.0.0.0:${PORT}"
exec python3 -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
