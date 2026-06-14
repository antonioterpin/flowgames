#!/usr/bin/env bash
# Put the machine in low-latency mode for an experiment run: performance
# governor, CPU idle states clamped to <=50us exit latency, NVIDIA persistence
# mode on. Saves the previous state so experiment_shutdown.sh can restore it.
# See docs/guides/realtime.md. Requires root.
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

# Save the current state once (do not overwrite if startup ran twice).
if [[ ! -f "$STATE_FILE" ]]; then
    governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
    persistence=$(nvidia-smi -q 2>/dev/null \
        | awk -F': ' '/Persistence Mode/{print $2; exit}' || echo "")
    {
        echo "GOVERNOR=$governor"
        echo "NVIDIA_PERSISTENCE=$persistence"
    } > "$STATE_FILE"
    echo "saved previous state to $STATE_FILE (governor=$governor)"
fi

cpupower frequency-set -g performance >/dev/null
echo "governor -> performance"

cpupower idle-set -D 50 >/dev/null
echo "cpu idle states with exit latency > 50us -> disabled"

if command -v nvidia-smi >/dev/null; then
    nvidia-smi -pm 1 >/dev/null && echo "nvidia persistence mode -> on"
fi

echo "low-latency mode ON. Verify with:"
echo "  uv run python -m tests.sim_diagnostics.wakeup_latency_probe --seconds 60"
