#!/usr/bin/env bash
# Recover from an abrupt teardown (kill -9, OOM kill, driver segfault,
# dropped SSH session, power loss): list and reap the processes FlowGames
# launched and never confirmed dead, via the PID registry
# (flowgames.pids; FLOWGAMES_PID_DIR, default ~/.cache/flowgames/pids).
#
#   scripts/reap_orphans.sh              # list the registry (default)
#   scripts/reap_orphans.sh kill --yes   # SIGTERM -> SIGKILL the survivors
#   scripts/reap_orphans.sh clean        # drop records of dead processes
#
# Safety class: software-only. Signals only registry-recorded processes,
# guarded against PID reuse; it never commands hardware. After a kill,
# put the hardware back in a safe state -- see the "Resource management
# and cleanup" section of docs/guides/manual-testing.md.
set -euo pipefail

cd "$(dirname "$0")/.."
exec uv run python -m flowgames.pids "$@"
