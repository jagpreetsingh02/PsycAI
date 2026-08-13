#!/usr/bin/env bash
#
# PsycAI — start the backend and frontend together.
#
#   ./start.sh              start both in the foreground (Ctrl+C stops)
#   ./start.sh detach       start both in the background and return
#   ./start.sh stop         stop a detached run
#   ./start.sh status       report what is listening
#   ./start.sh backend      backend only
#   ./start.sh frontend     frontend only
#   ./start.sh --setup      force dependency setup, then start
#
# First run installs whatever is missing.

set -euo pipefail

# Job control, so each background job becomes its own process-group leader and
# can be killed as a group. `npm run dev` spawns vite as a child and does not
# forward signals to it, so killing the npm PID alone leaves vite holding 5173.
set -m

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"
BACKEND_PORT="${PSYCAI_BACKEND_PORT:-8000}"
FRONTEND_PORT="${PSYCAI_FRONTEND_PORT:-5173}"
LANDMARKER="$ROOT/backend/vendor/face_landmarker.task"
LANDMARKER_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GRN=$'\033[32m'; YLW=$'\033[33m'; RST=$'\033[0m'
say()  { printf '%s▸%s %s\n' "$BOLD" "$RST" "$*"; }
ok()   { printf '  %s✓%s %s\n' "$GRN" "$RST" "$*"; }
warn() { printf '  %s!%s %s\n' "$YLW" "$RST" "$*"; }
die()  { printf '  %s✗%s %s\n' "$RED" "$RST" "$*" >&2; exit 1; }

MODE="both"; FORCE_SETUP=0
for arg in "$@"; do
  case "$arg" in
    backend|frontend|both) MODE="$arg" ;;
    detach|stop|status) MODE="$arg" ;;
    --setup) FORCE_SETUP=1 ;;
    -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown argument: $arg (try --help)" ;;
  esac
done

# ---------------------------------------------------------------- setup ----

setup_backend() {
  if [[ ! -x "$PY" || $FORCE_SETUP -eq 1 ]]; then
    say "Creating the Python venv (reusing system torch)"
    python3 -m venv --system-site-packages "$VENV"
    "$PY" -m pip install --quiet --upgrade pip
    say "Installing backend requirements (this takes a minute the first time)"
    "$PY" -m pip install --quiet -r "$ROOT/backend/requirements.txt"
    ok "venv ready"
  fi

  # LightGBM needs the OpenMP runtime on macOS or it cannot even load.
  if [[ "$OSTYPE" == darwin* ]] && ! [[ -f /opt/homebrew/opt/libomp/lib/libomp.dylib || -f /usr/local/opt/libomp/lib/libomp.dylib ]]; then
    if command -v brew >/dev/null 2>&1; then
      say "Installing libomp (required by LightGBM on macOS)"
      brew install libomp
    else
      warn "libomp is missing and Homebrew was not found — the tabular model will fail to load."
      warn "Install Homebrew, then: brew install libomp"
    fi
  fi

  # MediaPipe Face Landmarker bundle — Google's model, not one of our artifacts.
  if [[ ! -f "$LANDMARKER" ]]; then
    say "Downloading the MediaPipe face landmarker bundle (3.6 MB)"
    mkdir -p "$(dirname "$LANDMARKER")"
    if curl -sSL --fail --max-time 120 -o "$LANDMARKER" "$LANDMARKER_URL"; then
      ok "face_landmarker.task"
    else
      rm -f "$LANDMARKER"
      warn "Download failed — /extract/vision will return an error until it is present."
    fi
  fi

  # The app reads backend/.env first, then falls back to the repo-root .env.
  # Tolerate 'KEY=v', 'KEY = v', quoted values and a missing trailing newline —
  # python-dotenv strips whitespace around the name, so the check must too.
  # Each file is tested separately: BSD grep returns non-zero when ANY named
  # file is missing, even with -s, so passing both at once always "fails".
  local key_re='^[[:space:]]*GROQ_API_KEY[[:space:]]*=[[:space:]]*[^[:space:]]'
  local found=0 f
  for f in "$ROOT/backend/.env" "$ROOT/.env"; do
    [[ -f "$f" ]] && grep -qE "$key_re" "$f" && found=1
  done
  if [[ $found -eq 1 ]]; then
    ok "GROQ_API_KEY found — narratives, tooltips and chat enabled"
  else
    warn "No GROQ_API_KEY in backend/.env or .env — /report, /tooltip and /chat return 503."
  fi
}

setup_frontend() {
  if [[ ! -d "$ROOT/frontend/node_modules" || $FORCE_SETUP -eq 1 ]]; then
    say "Installing frontend dependencies"
    (cd "$ROOT/frontend" && npm install)
    ok "node_modules ready"
  fi
}

# ---------------------------------------------------------------- ports ----

free_port() {
  local port="$1" label="$2" pids
  pids="$(lsof -ti "tcp:$port" -sTCP:LISTEN 2>/dev/null || true)"
  [[ -z "$pids" ]] && return 0
  warn "Port $port is in use by PID(s) $pids — stopping the stale $label"
  kill $pids 2>/dev/null || true
  for _ in $(seq 1 20); do
    lsof -ti "tcp:$port" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  kill -9 $pids 2>/dev/null || true
}

# ------------------------------------------------------------- shutdown ----

PIDS=()
OWNED_PORTS=()

port_busy() { lsof -ti "tcp:$1" -sTCP:LISTEN >/dev/null 2>&1; }

cleanup() {
  trap - INT TERM EXIT
  echo
  say "Shutting down"

  # Signal each job's whole process group, falling back to the bare PID.
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    [[ -z "${pid:-}" ]] && continue
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done

  # Then confirm the ports we claimed are actually released — a graceful TERM
  # is not always enough for the node toolchain.
  for _ in $(seq 1 24); do
    local busy=0
    for port in ${OWNED_PORTS[@]+"${OWNED_PORTS[@]}"}; do
      port_busy "$port" && busy=1
    done
    [[ $busy -eq 0 ]] && break
    sleep 0.25
  done
  for port in ${OWNED_PORTS[@]+"${OWNED_PORTS[@]}"}; do
    local leftover
    leftover="$(lsof -ti "tcp:$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$leftover" ]]; then
      warn "Force-stopping leftover process on port $port"
      kill -9 $leftover 2>/dev/null || true
    fi
  done

  ok "Stopped"
}
trap cleanup INT TERM EXIT

# ----------------------------------------------------------------- run -----

start_backend() {
  free_port "$BACKEND_PORT" backend
  say "Starting backend on http://127.0.0.1:$BACKEND_PORT"
  # OMP_NUM_THREADS and the lightgbm-before-torch import order are handled in
  # backend/app/__init__.py, so a plain uvicorn invocation is safe here.
  ( cd "$ROOT/backend" && exec "$PY" -m uvicorn app.main:app \
      --host 127.0.0.1 --port "$BACKEND_PORT" ) &
  local pid=$!
  PIDS+=($pid)
  OWNED_PORTS+=("$BACKEND_PORT")

  for _ in $(seq 1 90); do
    if curl -fsS -o /dev/null "http://127.0.0.1:$BACKEND_PORT/health" 2>/dev/null; then
      local loaded
      loaded="$(curl -fsS "http://127.0.0.1:$BACKEND_PORT/health" \
        | "$PY" -c 'import json,sys; m=json.load(sys.stdin)["models"]; print(", ".join(k for k,v in m.items() if v["loaded"]) or "none")' 2>/dev/null || echo "?")"
      ok "Backend up — models loaded: $loaded"
      ok "Docs: http://127.0.0.1:$BACKEND_PORT/docs"
      return 0
    fi
    kill -0 "$pid" 2>/dev/null || die "Backend exited during startup. Run it directly to see the error:
      cd backend && ../.venv/bin/python -m uvicorn app.main:app"
    sleep 1
  done
  die "Backend did not answer /health within 90s."
}

start_frontend() {
  free_port "$FRONTEND_PORT" frontend
  say "Starting frontend on http://localhost:$FRONTEND_PORT"
  ( cd "$ROOT/frontend" && exec npm run dev -- --port "$FRONTEND_PORT" ) &
  local pid=$!
  PIDS+=($pid)
  OWNED_PORTS+=("$FRONTEND_PORT")

  for _ in $(seq 1 60); do
    # Vite binds to localhost (::1); 127.0.0.1 will refuse the connection.
    if curl -fsS -o /dev/null "http://localhost:$FRONTEND_PORT/" 2>/dev/null; then
      ok "Frontend up"
      return 0
    fi
    kill -0 "$pid" 2>/dev/null || die "Frontend exited during startup."
    sleep 1
  done
  warn "Frontend did not answer within 60s — check the Vite output above."
}

# ------------------------------------------------------- detached control ---
# The foreground script owns its children and kills them on exit (that is what
# makes Ctrl+C clean). To keep serving after this shell goes away it must run in
# its own session — macOS has no setsid, so python's start_new_session does it.

RUN_LOG="$ROOT/.psycai-run.log"

psycai_status() {
  trap - INT TERM EXIT          # read-only: must not run the shutdown handler
  local any=0 pid
  for pair in "backend:$BACKEND_PORT" "frontend:$FRONTEND_PORT"; do
    pid="$(lsof -ti "tcp:${pair#*:}" -sTCP:LISTEN 2>/dev/null | head -1)"
    if [[ -n "$pid" ]]; then ok "${pair%%:*} listening on ${pair#*:} (pid $pid)"; any=1
    else warn "${pair%%:*} not running (port ${pair#*:} free)"; fi
  done
  [[ $any -eq 1 ]] && printf '    app  %shttp://localhost:%s%s\n' "$BOLD" "$FRONTEND_PORT" "$RST"
  return 0
}

psycai_stop() {
  trap - INT TERM EXIT          # this invocation owns nothing; do not self-clean
  local pids stopped=0
  for port in "$BACKEND_PORT" "$FRONTEND_PORT"; do
    pids="$(lsof -ti "tcp:$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$pids" ]]; then
      kill $pids 2>/dev/null || true
      for _ in $(seq 1 20); do port_busy "$port" || break; sleep 0.25; done
      pids="$(lsof -ti "tcp:$port" -sTCP:LISTEN 2>/dev/null || true)"
      [[ -n "$pids" ]] && kill -9 $pids 2>/dev/null || true
      ok "stopped whatever held port $port"; stopped=1
    fi
  done
  [[ $stopped -eq 0 ]] && warn "nothing was running"
  return 0
}

psycai_detach() {
  trap - INT TERM EXIT          # the child owns the services from here
  say "Starting detached; log -> $RUN_LOG"
  : > "$RUN_LOG"
  python3 -c "
import subprocess, sys
log = open(sys.argv[2], 'ab')
subprocess.Popen([sys.argv[1], 'both'], stdout=log, stderr=log,
                 stdin=subprocess.DEVNULL, start_new_session=True, cwd=sys.argv[3])
" "${BASH_SOURCE[0]}" "$RUN_LOG" "$ROOT"

  for _ in $(seq 1 180); do
    grep -q "PsycAI is running" "$RUN_LOG" 2>/dev/null && break
    sleep 1
  done
  if grep -q "PsycAI is running" "$RUN_LOG" 2>/dev/null; then
    ok "detached and serving — safe to close this terminal"
    psycai_status
    printf '  %sstop with: ./start.sh stop%s\n' "$DIM" "$RST"
  else
    die "did not come up within 180s — see $RUN_LOG"
  fi
  return 0
}

case "$MODE" in
  status)   psycai_status; exit 0 ;;
  stop)     psycai_stop;   exit 0 ;;
  detach)   psycai_detach; exit 0 ;;
esac

case "$MODE" in
  backend)  setup_backend;  start_backend ;;
  frontend) setup_frontend; start_frontend ;;
  both)     setup_backend;  setup_frontend; start_backend; start_frontend ;;
esac

echo
printf '%s  PsycAI is running%s\n' "$BOLD" "$RST"
[[ "$MODE" != backend  ]] && printf '    app     %shttp://localhost:%s%s\n' "$BOLD" "$FRONTEND_PORT" "$RST"
[[ "$MODE" != frontend ]] && printf '    api     http://127.0.0.1:%s/docs\n' "$BACKEND_PORT"
printf '  %sScreening support only — not a medical diagnosis.%s\n' "$DIM" "$RST"
printf '  %sCtrl+C to stop.%s\n\n' "$DIM" "$RST"

wait
