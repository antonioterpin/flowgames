"""File loading for trajectory data."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .trajectory import ReplayTrajectory

_EVENT_HEADER: tuple[str, ...] = ("t", "motor", "value")
_SUFFIXES: tuple[str, ...] = (".csv", ".npz")


def load_trajectories(
    path: str | Path,
    *,
    rate_hz: float | None = None,
    motor_names: tuple[str, ...] | None = None,
) -> list[ReplayTrajectory]:
    """Load the trajectories a replay plays, one per episode.

    A file is one trajectory, played in every episode. A folder holds one
    trajectory per episode: its ``.csv`` and ``.npz`` files in file-name
    order (other files are ignored), so a recorded run saved as
    ``ep000.csv``, ``ep001.csv``, ... replays episode by episode.

    Args:
        path: Trajectory file, or folder of per-episode trajectory files.
        rate_hz: As for :func:`load_trajectory`, applied to every file.
        motor_names: As for :func:`load_trajectory`, applied to every file.

    Raises:
        ValueError: When a folder has no trajectory files, or as
            :func:`load_trajectory` for any file.
    """
    path = Path(path)
    if not path.is_dir():
        return [load_trajectory(path, rate_hz=rate_hz, motor_names=motor_names)]
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in _SUFFIXES)
    if not files:
        raise ValueError(f"No trajectory files (.csv, .npz) in {path}")
    return [
        load_trajectory(file, rate_hz=rate_hz, motor_names=motor_names)
        for file in files
    ]


def load_trajectory(
    path: str | Path,
    *,
    rate_hz: float | None = None,
    motor_names: tuple[str, ...] | None = None,
) -> ReplayTrajectory:
    """Load a :class:`ReplayTrajectory` from a file.

    Format is auto-detected from the file suffix.

    Args:
        path: Trajectory file path.
        rate_hz: Required for fixed-rate formats; must be ``None`` for
            per-event CSV.
        motor_names: Optional subset/ordering of motor names to return.

    Raises:
        ValueError: On unknown suffix, missing or extra ``rate_hz``,
            missing motor names, malformed rows, or values outside
            :math:`[-1, 1]`.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        if rate_hz is None:
            raise ValueError("rate_hz must be provided for .npz trajectories")
        return _load_npz(path, rate_hz=rate_hz, motor_names=motor_names)
    if suffix == ".csv":
        return _load_csv(path, rate_hz=rate_hz, motor_names=motor_names)
    raise ValueError(
        f"Unsupported trajectory file suffix: {suffix!r} (use .csv or .npz)"
    )


def _load_npz(
    path: Path,
    *,
    rate_hz: float,
    motor_names: tuple[str, ...] | None,
) -> ReplayTrajectory:
    data = np.load(path)
    keys = tuple(data.files)
    if not keys:
        raise ValueError(f"Empty .npz file: {path}")
    names = motor_names if motor_names is not None else keys
    missing = [n for n in names if n not in data]
    if missing:
        raise ValueError(f"Motors {missing} missing from {path}")
    return ReplayTrajectory.from_dense(
        {name: np.asarray(data[name]) for name in names},
        rate_hz=rate_hz,
        motor_names=tuple(names),
    )


def _load_csv(
    path: Path,
    *,
    rate_hz: float | None,
    motor_names: tuple[str, ...] | None,
) -> ReplayTrajectory:
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = [col.strip() for col in next(reader)]
        except StopIteration:
            raise ValueError(f"Empty CSV file: {path}") from None
        if not header or header == [""]:
            raise ValueError(f"Empty CSV file: {path}")
        if tuple(header) == _EVENT_HEADER:
            return _load_event_csv(
                path, reader, rate_hz=rate_hz, motor_names=motor_names
            )
        return _load_dense_csv(
            path, reader, header, rate_hz=rate_hz, motor_names=motor_names
        )


def _load_event_csv(
    path: Path,
    reader: Any,
    *,
    rate_hz: float | None,
    motor_names: tuple[str, ...] | None,
) -> ReplayTrajectory:
    if rate_hz is not None:
        raise ValueError("rate_hz must be None for per-event CSV")
    events: dict[str, list[tuple[float, float]]] = {}
    for row_num, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) != 3:
            raise ValueError(
                f"{path}:{row_num}: expected 3 columns, got {len(row)}"
            )
        t_str, motor, val_str = (cell.strip() for cell in row)
        try:
            t = float(t_str)
            value = float(val_str)
        except ValueError as exc:
            raise ValueError(f"{path}:{row_num}: {exc}") from None
        if t < 0.0:
            raise ValueError(f"{path}:{row_num}: negative timestamp {t}")
        if not -1.0 <= value <= 1.0:
            raise ValueError(f"{path}:{row_num}: value {value} outside [-1, 1]")
        events.setdefault(motor, []).append((t, value))
    if not events:
        raise ValueError(f"No events in {path}")
    if motor_names is not None:
        missing = [n for n in motor_names if n not in events]
        if missing:
            raise ValueError(f"Motors {missing} missing from {path}")
    return ReplayTrajectory.from_events(events, motor_names=motor_names)


def _load_dense_csv(
    path: Path,
    reader: Any,
    header: list[str],
    *,
    rate_hz: float | None,
    motor_names: tuple[str, ...] | None,
) -> ReplayTrajectory:
    if rate_hz is None:
        raise ValueError("rate_hz must be provided for fixed-rate CSV")
    columns: dict[str, list[float]] = {name: [] for name in header}
    for row_num, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(
                f"{path}:{row_num}: expected {len(header)} columns, got"
                f" {len(row)}"
            )
        for name, cell in zip(header, row):
            try:
                value = float(cell.strip())
            except ValueError as exc:
                raise ValueError(f"{path}:{row_num}: {exc}") from None
            if not -1.0 <= value <= 1.0:
                raise ValueError(
                    f"{path}:{row_num}: value {value} outside [-1, 1]"
                )
            columns[name].append(value)
    if not any(columns.values()):
        raise ValueError(f"No rows in {path}")
    if motor_names is not None:
        missing = [n for n in motor_names if n not in columns]
        if missing:
            raise ValueError(f"Motors {missing} missing from {path}")
    return ReplayTrajectory.from_dense(
        {name: np.asarray(columns[name], dtype=np.float64) for name in columns},
        rate_hz=rate_hz,
        motor_names=motor_names,
    )
