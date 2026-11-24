#!/usr/bin/env bash
# Starts the backend (port 8000) and the frontend (port 5173) together.
# First run also creates .venv and installs the Python and Node packages.
# Ctrl-C stops both. Server output goes to logs/backend.log and logs/frontend.log.
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
BACKEND_PORT=8000
FRONTEND_PORT=5173
URL="http://localhost:$FRONTEND_PORT"

fail() { echo "Error: $*" >&2; exit 1; }

# --- checks ---
[ -f .env ] || fail ".env is missing. Run: cp .env.example .env   then set ANTHROPIC_API_KEY in it."
grep -Eq '^ANTHROPIC_API_KEY=.+' .env || fail "ANTHROPIC_API_KEY is empty in .env."
command -v npm >/dev/null || fail "npm not found. Install Node 20+."
for port in $BACKEND_PORT $FRONTEND_PORT; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    fail "port $port is already in use. Is the app already running? Stop it first (lsof -iTCP:$port)."
  fi
done

# --- first-run setup ---
if [ ! -x .venv/bin/python ]; then
  command -v python3 >/dev/null || fail "python3 not found. Install Python 3.11+."
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || fail "Python 3.11+ is required."
  echo "Creating .venv and installing Python packages (first run only)…"
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi
if [ ! -d frontend/node_modules ]; then
  echo "Installing frontend packages (first run only)…"
  (cd frontend && npm install --silent)
fi

# --- start ---
mkdir -p logs
pids=()
cleanup() {
  trap - INT TERM EXIT
  echo
  echo "Stopping…"
  for pid in ${pids[@]+"${pids[@]}"}; do
    pkill -TERM -P "$pid" 2>/dev/null || true  # npm's child (vite)
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

.venv/bin/uvicorn backend.api:app --port $BACKEND_PORT >logs/backend.log 2>&1 &
pids+=($!)
(cd frontend && exec npm run dev -- --port $FRONTEND_PORT) >logs/frontend.log 2>&1 &
pids+=($!)

wait_for() {  # url, name, log file
  for _ in $(seq 1 60); do
    if curl -s -o /dev/null "$1"; then return 0; fi
    for pid in ${pids[@]+"${pids[@]}"}; do
      kill -0 "$pid" 2>/dev/null || { tail -n 20 "$3" >&2; fail "the $2 stopped. See $3."; }
    done
    sleep 1
  done
  tail -n 20 "$3" >&2
  fail "the $2 did not start within 60 seconds. See $3."
}
wait_for "http://127.0.0.1:$BACKEND_PORT/books" backend logs/backend.log
wait_for "$URL" frontend logs/frontend.log

echo
echo "  Book Context Analyzer is running:  $URL"
echo "  API: http://localhost:$BACKEND_PORT/docs"
echo "  Logs: $ROOT/logs/backend.log, $ROOT/logs/frontend.log"
echo "  Press Ctrl-C to stop both servers."
echo
wait
