#!/usr/bin/env bash
# FlowGames hardware dashboard launcher -- default port 4321.
#
# Works from BOTH layouts:
#   * guest install: ~/run-dashboard.sh next to a read-only ~/flowgames copy
#     (set up by install-afc-dashboard.sh; the installed file is immutable and
#     the copy's bundled .venv is used), and
#   * repo checkout: scripts/afc-dashboard/run-dashboard.sh -- or the
#     ./dashboard.sh shim at the repo root -- using the checkout's .venv, or
#     `uv run` when no .venv has been built yet.
#
# The dashboard is dynamic: every node is enabled in the config, and whatever
# is not detected at startup is hidden in the UI (and listed in its
# "not detected" strip), so the same launcher works on any subset of the rig.
#
#   Usage:  ~/run-dashboard.sh [port]     or     ./dashboard.sh [port]
#   Open:   http://<host-tailscale-ip>:<port>   (printed on start)
#   Stop:   Ctrl-C  (graceful: motors zeroed, laser off -- never kill -9)
set -euo pipefail

PORT="${1:-4321}"

# --- Locate the repo ---------------------------------------------------------
# Guest layout: the repo copy sits NEXT TO this launcher (~/flowgames).
# Checkout layout: this script lives IN the repo, two levels down.
BASE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
if [ -f "$BASE/flowgames/pyproject.toml" ]; then
  REPO="$BASE/flowgames"
elif [ -f "$BASE/../../pyproject.toml" ]; then
  REPO="$(cd "$BASE/../.." && pwd)"
else
  echo "Cannot find the flowgames repo next to $BASE (guest layout) or two" >&2
  echo "levels above it (checkout layout)." >&2
  exit 1
fi
PY="$REPO/.venv/bin/python"
CONFIG="tests/hw_diagnostics/dashboard/configs/dashboard.yaml"

# --- Port arbitration --------------------------------------------------------
# Without root, `ss` only reveals the PID/owner of OUR OWN sockets. So:
#   port held + PID visible  -> it's our own previous run  -> stop it, continue
#   port held + PID hidden   -> someone else's run         -> machine is busy
#   port free                -> just start
port_busy()  { ss -ltnH  "( sport = :$PORT )" 2>/dev/null | grep -q .; }
my_pid()     { ss -ltnpH "( sport = :$PORT )" 2>/dev/null | grep -oP 'pid=\K[0-9]+' | head -n1 || true; }

if port_busy; then
  pid="$(my_pid)"
  if [ -n "$pid" ]; then
    echo "Port $PORT is held by your previous dashboard (PID $pid). Stopping it..."
    kill "$pid" 2>/dev/null || true        # SIGTERM -> graceful shutdown
    for _ in $(seq 1 30); do port_busy || break; sleep 0.5; done
    if port_busy; then
      echo "Your previous run did not release port $PORT. Check 'ps -u $(id -un)' and retry." >&2
      exit 1
    fi
  else
    echo "Port $PORT is in use by another user -- the machine may be busy." >&2
    echo "Please coordinate with the repo owner (Antonio Terpin) before starting." >&2
    exit 1
  fi
fi

# --- Network exposure --------------------------------------------------------
# The app defaults to loopback and refuses a non-loopback bind without a
# token. This launcher exists to reach the rig over Tailscale, so it binds
# 0.0.0.0 explicitly and supplies a token via the environment (never argv):
# yours if FLOWGAMES_DASHBOARD_TOKEN is set, else a fresh per-run one. The
# served page embeds the token, so opening the printed URL just works.
HOST="0.0.0.0"
if [ -z "${FLOWGAMES_DASHBOARD_TOKEN:-}" ]; then
  FLOWGAMES_DASHBOARD_TOKEN="$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
fi
export FLOWGAMES_DASHBOARD_TOKEN

# --- Launch ------------------------------------------------------------------
cd "$REPO"
# goggles needs a writable socket path; /run/user may not exist for this user.
export GOGGLES_SOCKET="${GOGGLES_SOCKET:-${XDG_RUNTIME_DIR:-/tmp}/gg-dash-$(id -u).sock}"

# The server binds 0.0.0.0; reach it over Tailscale. Show that IP, not localhost.
HOST_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
[ -n "$HOST_IP" ] || HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$HOST_IP" ] || HOST_IP="localhost"
echo "Starting FlowGames dashboard on http://$HOST_IP:$PORT  (Ctrl-C to stop)..."

if [ -x "$PY" ]; then
  exec "$PY" -m tests.hw_diagnostics.dashboard.app \
    --config "$CONFIG" --host "$HOST" --port "$PORT"
fi

# No prebuilt .venv (a bare checkout): fall back to uv.
UV="$(command -v uv || true)"
[ -n "$UV" ] || UV="$HOME/.local/bin/uv"
if [ ! -x "$UV" ]; then
  echo "No environment at $PY and no uv found -- guest installs: reach out to" >&2
  echo "Antonio Terpin; checkouts: install uv or build the .venv (uv sync)." >&2
  exit 1
fi
export TMPDIR="${TMPDIR:-$HOME/uvtmp}"
mkdir -p "$TMPDIR"
exec "$UV" run --extra dev python -m tests.hw_diagnostics.dashboard.app \
  --config "$CONFIG" --host "$HOST" --port "$PORT"
