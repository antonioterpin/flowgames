"""Tests for the sim camera's pair pacing.

The camera paces pair generation on an absolute period grid: consumers
publish on their own absolute grids and drop overdue slots, so a camera
that re-anchors after each sleep drifts slower by every overshoot and
starves them (the viewer demo's image badge read ~17.8 Hz at a 20 Hz
demand).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import flowgames.vision.sim.synthpix as synthpix_mod
from flowgames.vision.camera import CameraConfig
from flowgames.vision.sim.synthpix import CameraSim

_PAIR_HZ = 100.0
_SLEEP_OVERSHOOT_S = 0.0005


class _FakeClock:
    """Deterministic clock whose every sleep overshoots by a fixed amount."""

    def __init__(self) -> None:
        """Start at time zero."""
        self.now = 0.0

    def perf_counter(self) -> float:
        """Current fake time."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance time by the request plus the systematic overshoot."""
        self.now += seconds + _SLEEP_OVERSHOOT_S


def test_pair_pacing_does_not_drift_with_sleep_overshoot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The long-run pair rate holds the configured rate exactly.

    A minimum-interval pace adds every sleep overshoot to the period
    (10.5 ms instead of 10 ms here, a 5% rate loss); the absolute grid
    absorbs it as long as a pair completes within its period.
    """
    camera = CameraSim(
        CameraConfig(
            image_width=16,
            image_height=16,
            triggered_mode=False,
            sim_config={
                "image_shape": [16, 16],
                "initial_flow": {"kind": "uniform", "shift": 2.0},
                "pregenerate_pairs": 4,
                "frame_rate": _PAIR_HZ,
            },
        )
    )
    clock = _FakeClock()
    monkeypatch.setattr(
        synthpix_mod,
        "time",
        SimpleNamespace(perf_counter=clock.perf_counter, sleep=clock.sleep),
    )

    period = 1.0 / _PAIR_HZ
    completions = []
    for _ in range(50):
        first = camera.grab_image()
        second = camera.grab_image()
        assert isinstance(first, np.ndarray), "pair must serve an image"
        assert isinstance(second, np.ndarray), "pair must serve an image"
        completions.append(clock.now)

    # The first interval absorbs the initial phase shift; from then on the
    # grid must hold the period exactly, overshoot notwithstanding.
    steady = np.diff(completions)[1:]
    assert float(np.mean(steady)) == pytest.approx(period, abs=1e-7), (
        "the steady-state pair interval must hold the configured period "
        "despite the sleep overshoot"
    )
