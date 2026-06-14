#!/usr/bin/env bash
# Release low-latency mode after an experiment run: restore the governor and
# NVIDIA persistence mode saved by experiment_startup.sh and re-enable all CPU
# idle states. Falls back to powersave/off if no saved state. Requires root.
set -euo pipefail

STATE_FILE="/tmp/flowgames-perf-state.env"

if [[ $EUID -ne 0 ]]; then
    echo "error: run as root (sudo $0)" >&2
    exit 1
fi
command -v cpupower >/dev/null || {
    echo "error: cpupower not found (install linux-tools-$(uname -r))" >&2
    exit 1
}

GOVERNOR="powersave"
NVIDIA_PERSISTENCE="Disabled"
if [[ -f "$STATE_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$STATE_FILE"
    echo "restoring state from $STATE_FILE"
else
    echo "no saved state ($STATE_FILE); using defaults"
fi

cpupower idle-set -E >/dev/null
echo "cpu idle states -> all enabled"

cpupower frequency-set -g "$GOVERNOR" >/dev/null
echo "governor -> $GOVERNOR"

if command -v nvidia-smi >/dev/null && [[ -n "$NVIDIA_PERSISTENCE" ]]; then
    if [[ "$NVIDIA_PERSISTENCE" == "Enabled" ]]; then
        nvidia-smi -pm 1 >/dev/null
    else
        nvidia-smi -pm 0 >/dev/null
    fi
    echo "nvidia persistence mode -> $NVIDIA_PERSISTENCE"
fi

rm -f "$STATE_FILE"
echo "low-latency mode OFF (state restored)."
