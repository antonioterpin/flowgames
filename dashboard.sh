#!/usr/bin/env bash
# Launch the FlowGames hardware dashboard with CAN motor auto-detection.
#
#   ./dashboard.sh           # default port 4321
#   ./dashboard.sh 8000      # custom port
#
# The startup CAN scan prints which motors it found and which it hid; open the
# UI at http://<host>:<port> (the server binds 0.0.0.0).
set -euo pipefail
cd "$(dirname "$0")"

export TMPDIR="${TMPDIR:-$HOME/uvtmp}"
mkdir -p "$TMPDIR"
export GOGGLES_SOCKET="${GOGGLES_SOCKET:-${XDG_RUNTIME_DIR:-/tmp}/gg-dash-$(id -u).sock}"

exec uv run --extra dev python -m tests.hw_diagnostics.dashboard.app \
  --config tests/hw_diagnostics/dashboard/configs/dashboard.yaml \
  --port "${1:-4321}"
