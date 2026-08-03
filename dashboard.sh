#!/usr/bin/env bash
# Launch the FlowGames hardware dashboard from this checkout.
#
#   ./dashboard.sh           # default port 4321
#   ./dashboard.sh 8000      # custom port
#
# Thin shim over scripts/afc-dashboard/run-dashboard.sh (single launcher for
# both the owner checkout and the guest install): port arbitration, hardware
# auto-detection, and the CAN motor scan all live there. The startup scan
# prints which motors it found and which it hid; whatever is not detected is
# hidden in the web UI. Open http://<host>:<port> (the launcher binds 0.0.0.0
# with a per-run token guarding the motor-command routes).
set -euo pipefail
exec "$(dirname "$(readlink -f "$0")")/scripts/afc-dashboard/run-dashboard.sh" "$@"
