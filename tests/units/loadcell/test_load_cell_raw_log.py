"""Tests for the load cell's raw log (``flowgames.loadcell.raw_log``).

A run that names a ``raw_log_path`` has its load cell node append every
reading, NaN included, to a CSV with the time it arrived on the machine's
monotonic clock. An agent on the same machine takes every reading of a
measurement window from it, at the load cell's own rate. These tests pin
the file's rows and how a window is read as the file grows: in order,
waiting for the window's last reading, a half-written line left for later.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from flowgames.loadcell.raw_log import (
    RAW_LOG_COLUMNS,
    RawLogWriter,
    RawReadings,
)


def _write(path: Path, rows: list[tuple[float, float, float]]) -> None:
    """Append readings as the node would, opening the log again."""
    writer = RawLogWriter(path)
    for time_s, lift, drag in rows:
        writer.write(time_s, np.array([lift, drag]))
    writer.close()


def test_the_log_has_a_header_then_one_row_per_reading(tmp_path: Path) -> None:
    """Time, lift, drag; a lost reading kept as NaN; reopening appends."""
    path = tmp_path / "run" / "loadcell_raw.csv"

    _write(path, [(10.5, 1.25, -2.0), (10.51, math.nan, math.nan)])
    _write(path, [(10.52, 3.0, 4.0)])

    lines = path.read_text().splitlines()
    assert (
        lines[0] == ",".join(RAW_LOG_COLUMNS) == "time_s,lift_mn,drag_mn"
    ), f"One header, the columns' names, got {lines[0]!r}"
    assert lines[1:] == [
        "10.5,1.25,-2.0",
        "10.51,nan,nan",
        "10.52,3.0,4.0",
    ], f"One row per reading, in order, the lost one as NaN: {lines}"


def test_a_window_holds_every_reading_that_arrived_in_it(
    tmp_path: Path,
) -> None:
    """From its start to its end, both included, timed from its start."""
    path = tmp_path / "raw.csv"
    _write(path, [(float(t), float(t), 10.0 * t) for t in range(10)])

    window = RawReadings(path, wait_s=0.1).window(3.0, 6.0)

    assert np.allclose(
        window,
        [
            [0.0, 3.0, 30.0],
            [1.0, 4.0, 40.0],
            [2.0, 5.0, 50.0],
            [3.0, 6.0, 60.0],
        ],
    ), f"Readings 3 to 6, timed from 3: {window}"


def test_windows_are_read_in_order_as_the_log_grows(tmp_path: Path) -> None:
    """Each window reads only what the log gained since the last."""
    path = tmp_path / "raw.csv"
    _write(path, [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (3.0, 3.0, 3.0)])
    readings = RawReadings(path, wait_s=0.1)

    first = readings.window(1.0, 2.0)
    _write(path, [(4.0, 4.0, 4.0), (5.0, 5.0, 5.0), (6.0, 6.0, 6.0)])
    second = readings.window(4.0, 5.0)

    assert first[:, 1].tolist() == [1.0, 2.0], f"Got {first}"
    assert second[:, 1].tolist() == [4.0, 5.0], f"Got {second}"


def test_a_window_waits_for_its_last_reading(tmp_path: Path) -> None:
    """A reading still on its way is waited for, up to ``wait_s``.

    The window is complete once a reading from after its end is in the
    log: the readings arrive in order.
    """
    path = tmp_path / "raw.csv"
    _write(path, [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)])
    late = threading.Timer(
        0.05, _write, args=(path, [(3.5, 3.5, 3.5), (4.5, 4.5, 4.5)])
    )
    late.start()

    started = time.monotonic()
    window = RawReadings(path, wait_s=2.0).window(1.0, 4.0)
    waited = time.monotonic() - started
    late.join()

    assert window[:, 1].tolist() == [
        1.0,
        2.0,
        3.5,
    ], f"The late reading at 3.5 belongs to the window: {window}"
    assert waited < 1.0, f"It stops waiting once 4.5 arrives, took {waited} s"


def test_a_window_stops_waiting_after_wait_s(tmp_path: Path) -> None:
    """A load cell gone silent leaves the window with what arrived."""
    path = tmp_path / "raw.csv"
    _write(path, [(1.0, 1.0, 1.0)])

    started = time.monotonic()
    window = RawReadings(path, wait_s=0.05).window(0.0, 2.0)
    waited = time.monotonic() - started

    assert window[:, 1].tolist() == [1.0], f"What arrived: {window}"
    assert 0.05 <= waited < 1.0, f"It waits wait_s, took {waited} s"


def test_a_log_not_yet_written_has_no_readings(tmp_path: Path) -> None:
    """No file yet: an empty window of three columns, after waiting."""
    window = RawReadings(tmp_path / "missing.csv", wait_s=0.01).window(0.0, 1.0)

    assert window.shape == (0, 3), f"No readings, got {window}"


def test_a_half_written_line_is_left_for_the_next_window(
    tmp_path: Path,
) -> None:
    """A line read before its end is written is read once it is whole."""
    path = tmp_path / "raw.csv"
    _write(path, [(1.0, 1.0, 1.0)])
    with path.open("a") as f:
        f.write("2.0,2.0")
    readings = RawReadings(path, wait_s=0.01)

    first = readings.window(0.0, 1.5)
    with path.open("a") as f:
        f.write(",2.0\n3.0,3.0,3.0\n")
    second = readings.window(1.5, 2.5)

    assert first[:, 1].tolist() == [1.0], f"Got {first}"
    assert second[:, 1].tolist() == [2.0], f"The line, now whole: {second}"


@pytest.mark.parametrize("wait_s", [0.0, -1.0, math.inf, math.nan])
def test_the_wait_must_be_a_positive_time(
    tmp_path: Path, wait_s: float
) -> None:
    """A window must be able to wait for its last reading, but not forever."""
    with pytest.raises(ValueError, match="wait_s"):
        RawReadings(tmp_path / "raw.csv", wait_s=wait_s)
