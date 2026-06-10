#!/usr/bin/env bash
# FlowGames hardware dashboard launcher -- always on port 4321.
#
# Installed into a guest user's home by install-afc-dashboard.sh. This file is
# immutable (chattr +i) and the repo copy under ~/flowgames is read-only: you can
# RUN the dashboard, not change it. Reach out to the repo owner for any change.
#
#   Usage:  ~/run-dashboard.sh
#   Open:   http://<host-tailscale-ip>:4321   (printed on start)
#   Stop:   Ctrl-C  (graceful: motors zeroed, laser off -- never kill -9)
set -euo pipefail

PORT=4321
# Repo copy sits next to this launcher: ~/flowgames.
REPO="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/flowgames"
PY="$REPO/.venv/bin/python"
CONFIG="$REPO/tests/hw_diagnostics/dashboard/configs/dashboard.yaml"

# --- Port 4321 arbitration ---------------------------------------------------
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
    echo "Please reach out to Antonio Terpin before starting." >&2
    exit 1
  fi
fi

# --- Launch ------------------------------------------------------------------
if [ ! -x "$PY" ]; then
  echo "Dashboard environment missing at $PY -- please reach out to Antonio Terpin." >&2
  exit 1
fi
cd "$REPO"
# goggles needs a writable socket path; /run/user may not exist for this user.
export GOGGLES_SOCKET="${XDG_RUNTIME_DIR:-/tmp}/gg-dash-$(id -u).sock"

# The server binds 0.0.0.0; reach it over Tailscale. Show that IP, not localhost.
HOST_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
[ -n "$HOST_IP" ] || HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$HOST_IP" ] || HOST_IP="localhost"
echo "Starting FlowGames dashboard on http://$HOST_IP:$PORT  (Ctrl-C to stop)..."
exec "$PY" -m tests.hw_diagnostics.dashboard.app --config "$CONFIG" --port "$PORT"
