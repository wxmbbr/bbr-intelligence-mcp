#!/bin/bash
# Double-click in Finder to start the BBR Document Manager (or run: bash "BBR Document Manager.command").
# First run: creates .venv, installs the manager and creates .env from .env.example.
# It then opens http://127.0.0.1:8100 in your browser. Close this window (or Ctrl+C) to stop.
set -e
cd "$(dirname "$0")"

PORT="${BBR_MANAGER_PORT:-8100}"

if [ ! -x .venv/bin/python ]; then
  PY=""
  for candidate in python3.13 python3.12 python3.14 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && \
       "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY="$candidate"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.11 or newer is needed. Install it with: brew install python@3.12"
    read -r -p "Press Enter to close." _; exit 1
  fi
  echo "First start: creating .venv with $PY ..."
  "$PY" -m venv .venv
fi
source .venv/bin/activate

# (Re)install when the package is missing or pyproject.toml changed since the last install.
if ! command -v bbr-mcp >/dev/null 2>&1 || [ pyproject.toml -nt .venv/.bbr-installed ]; then
  echo "Installing the document manager (one minute) ..."
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet -e ".[openai]"
  touch .venv/.bbr-installed
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add your OPENAI_API_KEY there for real embeddings."
fi
set -a; source .env; set +a

if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "The manager is already running: opening it."
  open "http://127.0.0.1:$PORT"; exit 0
fi

(sleep 2; open "http://127.0.0.1:$PORT") &
exec bbr-mcp manager --port "$PORT" "$@"
