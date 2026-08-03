"""Tests for the replay agent trajectory loader.

The replay agent loads a pre-recorded action sequence and plays it back
against the FlowGames action interface. Two temporization modes are
supported:

- **Fixed-rate**: dense per-motor arrays indexed by ``floor(t * rate_hz)``.
  Sources: ``.npz`` (one 1-D array per motor name) and ``.csv`` whose
  header lists motor names.
- **Per-event**: CSV rows ``t,motor,value`` where each motor's command
  advances independently; on a query at elapsed time ``t`` each motor
  returns the latest event with timestamp ``<= t``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.replay.common.agents.replay import (
    ReplayTrajectory,
    load_trajectory,
)

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    lines: list[str] = [",".join(header)] + [",".join(row) for row in rows]
    path.write_text(data="\n".join(lines) + "\n")
    return path


def _write_fixed_rate(fmt: str, tmp_path: Path, values: list[float]) -> Path:
    """Write a one-motor fixed-rate trajectory in the given format."""
    if fmt == "npz":
        path = tmp_path / "traj.npz"
        np.savez(file=path, a=np.array(values))
        return path
    return _write_csv(
        path=tmp_path / "traj.csv",
        header=["a"],
        rows=[[str(v)] for v in values],
    )


# ──────────────────────────────────────────────────────────────────────────────
# Cross-format validation
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["npz", "csv-fixed"])
def test_fixed_rate_requires_rate_hz(tmp_path: Path, fmt: str) -> None:
    """A fixed-rate trajectory without rate_hz is rejected."""
    path = _write_fixed_rate(fmt, tmp_path, [0.0, 0.1])
    with pytest.raises(ValueError, match="rate_hz"):
        load_trajectory(path)


@pytest.mark.parametrize("fmt", ["npz", "csv-fixed", "csv-event"])
def test_rejects_values_outside_unit_interval(tmp_path: Path, fmt: str) -> None:
    """Values outside [-1, 1] are rejected in every trajectory format."""
    if fmt == "csv-event":
        # Per-event CSVs carry their own timestamps, so no rate_hz.
        path = _write_csv(
            path=tmp_path / "traj.csv",
            header=["t", "motor", "value"],
            rows=[["0.0", "a", "2.0"]],
        )
        rate_hz = None
    else:
        path = _write_fixed_rate(fmt, tmp_path, [0.0, 1.5])
        rate_hz = 10.0
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        load_trajectory(path, rate_hz=rate_hz)


# ──────────────────────────────────────────────────────────────────────────────
# Fixed-rate NPZ
# ──────────────────────────────────────────────────────────────────────────────


def test_npz_fixed_rate_basic(tmp_path: Path) -> None:
    """NPZ loader returns dense commands indexed by elapsed time."""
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


def test_npz_duration_and_exhaustion(tmp_path: Path) -> None:
    """Duration is (N-1)/rate_hz and is_exhausted respects it."""
    path: Path = tmp_path / "traj.npz"
    np.savez(file=path, m=np.zeros(11))  # 11 samples
    traj: ReplayTrajectory = load_trajectory(path, rate_hz=10.0)
    assert traj.duration() == pytest.approx(expected=1.0)
    assert not traj.is_exhausted(t=1.0)
    assert traj.is_exhausted(t=1.01)


def test_motor_names_restricts_and_orders(tmp_path: Path) -> None:
    """motor_names argument restricts and reorders motors."""
    path: Path = tmp_path / "traj.npz"
    np.savez(
        file=path,
        a=np.array([0.1, 0.2]),
        b=np.array([0.3, 0.4]),
        c=np.array([0.5, 0.6]),
    )
    traj: ReplayTrajectory = load_trajectory(
        path, rate_hz=1.0, motor_names=("c", "a")
    )
    assert traj.motor_names == ("c", "a")
    cmd: dict[str, float] = traj.command_at(t=0.0)
    assert list[str](cmd.keys()) == ["c", "a"]
    assert cmd["c"] == pytest.approx(expected=0.5)
    assert cmd["a"] == pytest.approx(expected=0.1)


def test_motor_names_missing_raises(tmp_path: Path) -> None:
    """Requesting a missing motor raises."""
    path: Path = tmp_path / "traj.npz"
    np.savez(file=path, a=np.zeros(2))
    with pytest.raises(ValueError, match="missing"):
        load_trajectory(path, rate_hz=1.0, motor_names=("a", "b"))


# ──────────────────────────────────────────────────────────────────────────────
# Fixed-rate CSV
# ──────────────────────────────────────────────────────────────────────────────


def test_csv_fixed_rate_basic(tmp_path: Path) -> None:
    """CSV with motor-name header loads as fixed-rate trajectory."""
    path: Path = _write_csv(
        path=tmp_path / "traj.csv",
        header=["prop_0", "prop_1"],
        rows=[
            ["0.0", "0.0"],
            ["0.5", "-0.5"],
            ["1.0", "-1.0"],
        ],
    )
    traj: ReplayTrajectory = load_trajectory(path, rate_hz=2.0)
    assert traj.motor_names == ("prop_0", "prop_1")
    assert traj.command_at(t=0.0)["prop_0"] == pytest.approx(expected=0.0)
    assert traj.command_at(t=0.5)["prop_0"] == pytest.approx(expected=0.5)
    assert traj.command_at(t=1.0)["prop_0"] == pytest.approx(expected=1.0)
    # Past end: hold
    assert traj.command_at(t=10.0)["prop_1"] == pytest.approx(expected=-1.0)


# ──────────────────────────────────────────────────────────────────────────────
# Per-event CSV
# ──────────────────────────────────────────────────────────────────────────────


def test_csv_event_per_motor_timing(tmp_path: Path) -> None:
    """Each motor advances independently by its own event stream."""
    path: Path = _write_csv(
        path=tmp_path / "traj.csv",
        header=["t", "motor", "value"],
        rows=[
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


def test_csv_event_duration_is_last_event(tmp_path: Path) -> None:
    """Duration is the max event timestamp across motors."""
    path: Path = _write_csv(
        path=tmp_path / "traj.csv",
        header=["t", "motor", "value"],
        rows=[
            ["0.0", "a", "0.0"],
            ["1.5", "a", "0.1"],
            ["0.5", "b", "0.2"],
        ],
    )
    traj: ReplayTrajectory = load_trajectory(path)
    assert traj.duration() == pytest.approx(expected=1.5)
    assert not traj.is_exhausted(1.5)
    assert traj.is_exhausted(1.51)


def test_csv_event_rejects_rate_hz(tmp_path: Path) -> None:
    """Per-event CSV with rate_hz is rejected."""
    path: Path = _write_csv(
        path=tmp_path / "traj.csv",
        header=["t", "motor", "value"],
        rows=[["0.0", "a", "0.0"]],
    )
    with pytest.raises(ValueError, match="rate_hz"):
        load_trajectory(path, rate_hz=30.0)


def test_csv_event_rejects_negative_time(tmp_path: Path) -> None:
    """Negative event timestamps are rejected."""
    path: Path = _write_csv(
        path=tmp_path / "traj.csv",
        header=["t", "motor", "value"],
        rows=[["-0.1", "a", "0.0"]],
    )
    with pytest.raises(ValueError, match="negative"):
        load_trajectory(path)


def test_csv_event_unsorted_rows_are_sorted(tmp_path: Path) -> None:
    """Events are sorted by timestamp per motor, regardless of file order."""
    path: Path = _write_csv(
        tmp_path / "traj.csv",
        header=["t", "motor", "value"],
        rows=[
            ["1.0", "a", "0.5"],
            ["0.0", "a", "0.0"],
            ["0.5", "a", "0.25"],
        ],
    )
    traj = load_trajectory(path)
    assert traj.command_at(t=0.0)["a"] == pytest.approx(expected=0.0)
    assert traj.command_at(t=0.5)["a"] == pytest.approx(expected=0.25)
    assert traj.command_at(t=1.0)["a"] == pytest.approx(expected=0.5)


# ──────────────────────────────────────────────────────────────────────────────
# General / error paths
# ──────────────────────────────────────────────────────────────────────────────


def test_unsupported_suffix_raises(tmp_path: Path) -> None:
    """Unknown file suffixes raise."""
    path: Path = tmp_path / "traj.txt"
    path.write_text(data="irrelevant")
    with pytest.raises(ValueError, match="suffix"):
        load_trajectory(path)


def test_empty_csv_raises(tmp_path: Path) -> None:
    """Empty CSV is rejected."""
    path: Path = tmp_path / "traj.csv"
    path.write_text(data="")
    with pytest.raises(ValueError, match="[Ee]mpty"):
        load_trajectory(path, rate_hz=10.0)


def test_trajectory_construction_directly() -> None:
    """ReplayTrajectory can be built programmatically for quick use."""
    traj = ReplayTrajectory.from_dense(
        {"m0": np.array([0.0, 1.0])}, rate_hz=1.0
    )
    assert traj.command_at(0.0)["m0"] == 0.0
    assert traj.command_at(1.0)["m0"] == 1.0
    assert traj.command_at(100.0)["m0"] == 1.0
