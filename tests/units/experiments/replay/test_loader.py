"""Check replay file loading, motor mapping, and format validation.

Trajectory timing is covered in test_trajectory.py.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from experiments.shared.agents.replay import (
    ReplayTrajectory,
    load_trajectories,
    load_trajectory,
)

WriteCsv = Callable[[Path, list[str], list[list[str]]], Path]


def _write_fixed_rate(
    fmt: str, tmp_path: Path, values: list[float], write_csv: WriteCsv
) -> Path:
    """Write a one-motor fixed-rate trajectory in the given format."""
    if fmt == "npz":
        path = tmp_path / "traj.npz"
        np.savez(file=path, a=np.array(values))
        return path
    return write_csv(tmp_path / "traj.csv", ["a"], [[str(v)] for v in values])


# ──────────────────────────────────────────────────────────────────────────────
# Cross-format validation
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["npz", "csv-fixed"])
def test_fixed_rate_requires_rate_hz(
    tmp_path: Path, fmt: str, write_csv: WriteCsv
) -> None:
    """A fixed-rate trajectory without rate_hz is rejected."""
    path = _write_fixed_rate(fmt, tmp_path, [0.0, 0.1], write_csv)
    with pytest.raises(ValueError, match="rate_hz"):
        load_trajectory(path)


@pytest.mark.parametrize("fmt", ["npz", "csv-fixed", "csv-event"])
def test_rejects_values_outside_unit_interval(
    tmp_path: Path, fmt: str, write_csv: WriteCsv
) -> None:
    """Values outside [-1, 1] are rejected in every trajectory format."""
    if fmt == "csv-event":
        # Per-event CSVs carry their own timestamps, so no rate_hz.
        path = write_csv(
            tmp_path / "traj.csv",
            ["t", "motor", "value"],
            [["0.0", "a", "2.0"]],
        )
        rate_hz = None
    else:
        path = _write_fixed_rate(fmt, tmp_path, [0.0, 1.5], write_csv)
        rate_hz = 10.0
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        load_trajectory(path, rate_hz=rate_hz)


# ──────────────────────────────────────────────────────────────────────────────
# Motor selection
# ──────────────────────────────────────────────────────────────────────────────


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
    assert traj.motor_names == (
        "c",
        "a",
    ), (
        "motor_names must restrict and reorder the motors, got"
        f" {traj.motor_names}"
    )
    cmd: dict[str, float] = traj.command_at(t=0.0)
    assert list[str](cmd.keys()) == [
        "c",
        "a",
    ], f"The command must follow the requested order, got {list(cmd)}"
    assert cmd["c"] == pytest.approx(
        expected=0.5
    ), f"Each motor must keep its own column, got {cmd}"
    assert cmd["a"] == pytest.approx(
        expected=0.1
    ), f"Each motor must keep its own column, got {cmd}"


def test_motor_names_missing_raises(tmp_path: Path) -> None:
    """Requesting a missing motor raises."""
    path: Path = tmp_path / "traj.npz"
    np.savez(file=path, a=np.zeros(2))
    with pytest.raises(ValueError, match="missing"):
        load_trajectory(path, rate_hz=1.0, motor_names=("a", "b"))


# ──────────────────────────────────────────────────────────────────────────────
# Fixed-rate CSV
# ──────────────────────────────────────────────────────────────────────────────


def test_csv_fixed_rate_basic(tmp_path: Path, write_csv: WriteCsv) -> None:
    """CSV with motor-name header loads as fixed-rate trajectory."""
    path: Path = write_csv(
        tmp_path / "traj.csv",
        ["prop_0", "prop_1"],
        [
            ["0.0", "0.0"],
            ["0.5", "-0.5"],
            ["1.0", "-1.0"],
        ],
    )
    traj: ReplayTrajectory = load_trajectory(path, rate_hz=2.0)
    assert traj.motor_names == (
        "prop_0",
        "prop_1",
    ), f"The CSV header must name the motors, got {traj.motor_names}"
    assert traj.command_at(t=0.0)["prop_0"] == pytest.approx(
        expected=0.0
    ), f"The first row must be at t=0, got {traj.command_at(t=0.0)}"
    assert traj.command_at(t=0.5)["prop_0"] == pytest.approx(
        expected=0.5
    ), f"Fixed-rate rows must be indexed by time, got {traj.command_at(t=0.5)}"
    assert traj.command_at(t=1.0)["prop_0"] == pytest.approx(
        expected=1.0
    ), f"Fixed-rate rows must be indexed by time, got {traj.command_at(t=1.0)}"
    # Past end: hold
    assert traj.command_at(t=10.0)["prop_1"] == pytest.approx(
        expected=-1.0
    ), f"Past the end the last row must hold, got {traj.command_at(t=10.0)}"


# ──────────────────────────────────────────────────────────────────────────────
# Per-event CSV
# ──────────────────────────────────────────────────────────────────────────────


def test_csv_event_rejects_rate_hz(tmp_path: Path, write_csv: WriteCsv) -> None:
    """Per-event CSV with rate_hz is rejected."""
    path: Path = write_csv(
        tmp_path / "traj.csv",
        ["t", "motor", "value"],
        [["0.0", "a", "0.0"]],
    )
    with pytest.raises(ValueError, match="rate_hz"):
        load_trajectory(path, rate_hz=30.0)


def test_csv_event_rejects_negative_time(
    tmp_path: Path, write_csv: WriteCsv
) -> None:
    """Negative event timestamps are rejected."""
    path: Path = write_csv(
        tmp_path / "traj.csv",
        ["t", "motor", "value"],
        [["-0.1", "a", "0.0"]],
    )
    with pytest.raises(ValueError, match="negative"):
        load_trajectory(path)


def test_csv_event_unsorted_rows_are_sorted(
    tmp_path: Path, write_csv: WriteCsv
) -> None:
    """Events are sorted by timestamp per motor, regardless of file order."""
    path: Path = write_csv(
        tmp_path / "traj.csv",
        ["t", "motor", "value"],
        [
            ["1.0", "a", "0.5"],
            ["0.0", "a", "0.0"],
            ["0.5", "a", "0.25"],
        ],
    )
    traj = load_trajectory(path)
    assert traj.command_at(t=0.0)["a"] == pytest.approx(expected=0.0), (
        "Events must be sorted by timestamp, not file order, got"
        f" {traj.command_at(t=0.0)}"
    )
    assert traj.command_at(t=0.5)["a"] == pytest.approx(expected=0.25), (
        "Events must be sorted by timestamp, not file order, got"
        f" {traj.command_at(t=0.5)}"
    )
    assert traj.command_at(t=1.0)["a"] == pytest.approx(expected=0.5), (
        "Events must be sorted by timestamp, not file order, got"
        f" {traj.command_at(t=1.0)}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Unreadable sources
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
    with pytest.raises(ValueError, match=r"[Ee]mpty"):
        load_trajectory(path, rate_hz=10.0)


# ──────────────────────────────────────────────────────────────────────────────
# Folders of per-episode trajectories
# ──────────────────────────────────────────────────────────────────────────────


def test_folder_loads_its_files_in_name_order(tmp_path: Path) -> None:
    """A folder yields one trajectory per file, ordered by file name."""
    for name, value in [("ep001.npz", 0.5), ("ep000.npz", 0.25)]:
        np.savez(file=tmp_path / name, a=np.array([value, value]))
    (tmp_path / "notes.txt").write_text(data="not a trajectory")
    trajectories = load_trajectories(tmp_path, rate_hz=1.0)
    assert [t.command_at(t=0.0)["a"] for t in trajectories] == [
        pytest.approx(0.25),
        pytest.approx(0.5),
    ], "Episode files play in file-name order; other files are ignored"


def test_file_loads_as_a_single_trajectory(tmp_path: Path) -> None:
    """A single file is the same trajectory for every episode."""
    path = tmp_path / "traj.npz"
    np.savez(file=path, a=np.array([0.25, 0.5]))
    trajectories = load_trajectories(path, rate_hz=1.0)
    assert len(trajectories) == 1, "One file is one trajectory"
    assert trajectories[0].command_at(t=1.0)["a"] == pytest.approx(
        0.5
    ), "The file's own commands are played"


def test_folder_without_trajectories_raises(tmp_path: Path) -> None:
    """A folder with no .csv or .npz files is rejected."""
    with pytest.raises(ValueError, match="No trajectory files"):
        load_trajectories(tmp_path, rate_hz=1.0)
