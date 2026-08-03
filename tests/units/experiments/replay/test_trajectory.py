"""Tests for ``ReplayTrajectory`` temporization.

A trajectory answers one question -- what command does each motor hold at
elapsed time ``t`` -- and it answers it differently per mode:

- **Fixed-rate**: every motor shares a sample grid, so ``t`` indexes it
  as ``floor(t * rate_hz)`` and past the end the last sample is held.
- **Per-event**: each motor advances on its own event stream, so a query
  at ``t`` returns that motor's latest event with timestamp ``<= t``.

``duration`` and ``is_exhausted`` mark where the recording ends -- which
is what the launcher's ``on_exhausted`` handling keys off. Which file
formats produce these trajectories is covered by ``test_loader.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from experiments.replay.common.agents.replay import (
    ReplayTrajectory,
    load_trajectory,
)

WriteCsv = Callable[[Path, list[str], list[list[str]]], Path]


# ──────────────────────────────────────────────────────────────────────────────
# Fixed-rate
# ──────────────────────────────────────────────────────────────────────────────


def test_fixed_rate_indexes_by_elapsed_time(tmp_path: Path) -> None:
    """Fixed-rate commands are indexed by elapsed time and held past the end."""
    path: Path = tmp_path / "traj.npz"
    np.savez(
        file=path,
        prop_0=np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
        prop_1=np.array([0.0, -0.25, -0.5, -0.75, -1.0]),
    )

    traj: ReplayTrajectory = load_trajectory(path, rate_hz=10.0)

    assert set[str](traj.motor_names) == {"prop_0", "prop_1"}
    # t=0 -> index 0
    cmd: dict[str, float] = traj.command_at(t=0.0)
    assert cmd["prop_0"] == pytest.approx(expected=0.0)
    assert cmd["prop_1"] == pytest.approx(expected=0.0)
    # t=0.25 -> index 2
    cmd = traj.command_at(t=0.25)
    assert cmd["prop_0"] == pytest.approx(expected=0.5)
    assert cmd["prop_1"] == pytest.approx(expected=-0.5)
    # past end -> last sample (hold)
    cmd = traj.command_at(t=5.0)
    assert cmd["prop_0"] == pytest.approx(expected=1.0)
    assert cmd["prop_1"] == pytest.approx(expected=-1.0)


def test_fixed_rate_duration_and_exhaustion(tmp_path: Path) -> None:
    """Duration is (N-1)/rate_hz and is_exhausted respects it."""
    path: Path = tmp_path / "traj.npz"
    np.savez(file=path, m=np.zeros(11))  # 11 samples
    traj: ReplayTrajectory = load_trajectory(path, rate_hz=10.0)
    assert traj.duration() == pytest.approx(expected=1.0)
    assert not traj.is_exhausted(t=1.0)
    assert traj.is_exhausted(t=1.01)


def test_from_dense_builds_a_usable_trajectory() -> None:
    """ReplayTrajectory can be built programmatically for quick use."""
    traj = ReplayTrajectory.from_dense(
        {"m0": np.array([0.0, 1.0])}, rate_hz=1.0
    )
    assert traj.command_at(0.0)["m0"] == 0.0
    assert traj.command_at(1.0)["m0"] == 1.0
    assert traj.command_at(100.0)["m0"] == 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Per-event
# ──────────────────────────────────────────────────────────────────────────────


def test_event_motors_advance_independently(
    tmp_path: Path, write_csv: WriteCsv
) -> None:
    """Each motor advances independently by its own event stream."""
    path: Path = write_csv(
        tmp_path / "traj.csv",
        ["t", "motor", "value"],
        [
            ["0.0", "a", "0.1"],
            ["0.0", "b", "-0.1"],
            ["0.5", "a", "0.5"],
            ["1.0", "b", "-0.5"],
            ["2.0", "a", "0.9"],
        ],
    )
    traj: ReplayTrajectory = load_trajectory(path)
    # Before first event not possible (t=0 has entries), but check t just
    # at 0.0 returns the first value for each.
    cmd: dict[str, float] = traj.command_at(t=0.0)
    assert cmd["a"] == pytest.approx(expected=0.1)
    assert cmd["b"] == pytest.approx(expected=-0.1)
    # At t=0.5 motor a advances to 0.5 but b still at -0.1
    cmd = traj.command_at(0.5)
    assert cmd["a"] == pytest.approx(expected=0.5)
    assert cmd["b"] == pytest.approx(expected=-0.1)
    # At t=1.0 b advances to -0.5, a still at 0.5
    cmd = traj.command_at(t=1.0)
    assert cmd["a"] == pytest.approx(expected=0.5)
    assert cmd["b"] == pytest.approx(expected=-0.5)
    # At t=2.0 a advances to 0.9, b still at -0.5
    cmd = traj.command_at(2.0)
    assert cmd["a"] == pytest.approx(expected=0.9)
    assert cmd["b"] == pytest.approx(expected=-0.5)


def test_event_duration_is_last_event(
    tmp_path: Path, write_csv: WriteCsv
) -> None:
    """Duration is the max event timestamp across motors."""
    path: Path = write_csv(
        tmp_path / "traj.csv",
        ["t", "motor", "value"],
        [
            ["0.0", "a", "0.0"],
            ["1.5", "a", "0.1"],
            ["0.5", "b", "0.2"],
        ],
    )
    traj: ReplayTrajectory = load_trajectory(path)
    assert traj.duration() == pytest.approx(expected=1.5)
    assert not traj.is_exhausted(1.5)
    assert traj.is_exhausted(1.51)
