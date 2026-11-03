"""Tests for raw load-cell recording and timed window retrieval.

Cover Goggles records, NaN preservation, growing files, window timing,
partial lines and timeout errors.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import goggles as gg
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
    gg.finish()


def test_the_log_appends_one_metric_event_per_reading(tmp_path: Path) -> None:
    """Goggles retains timestamps and NaNs across recorder reopenings."""
    path = tmp_path / "run" / "loadcell_raw/log.jsonl"

    _write(path, [(10.5, 1.25, -2.0), (10.51, math.nan, math.nan)])
    _write(path, [(10.52, 3.0, 4.0)])

    events = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [
        [event["payload"][key] for key in RAW_LOG_COLUMNS] for event in events
    ]
    np.testing.assert_allclose(
        rows,
        [
            [10.5, 1.25, -2.0],
            [10.51, math.nan, math.nan],
            [10.52, 3.0, 4.0],
        ],
        equal_nan=True,
    )
    assert all(
        event["kind"] == "metric" for event in events
    ), "Use Goggles metric records"


def test_a_window_holds_every_reading_that_arrived_in_it(
    tmp_path: Path,
) -> None:
    """From its start to its end, both included, timed from its start."""
    path = tmp_path / "raw/log.jsonl"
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
    path = tmp_path / "raw/log.jsonl"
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
    path = tmp_path / "raw/log.jsonl"
    writer = RawLogWriter(path)
    writer.write(1.0, np.array([1.0, 1.0]))
    writer.write(2.0, np.array([2.0, 2.0]))

    def append_late() -> None:
        writer.write(3.5, np.array([3.5, 3.5]))
        writer.write(4.5, np.array([4.5, 4.5]))

    late = threading.Timer(0.05, append_late)
    late.start()
    started = time.monotonic()
    try:
        window = RawReadings(path, wait_s=2.0).window(1.0, 4.0)
        waited = time.monotonic() - started
    finally:
        late.join()
        writer.close()
        gg.finish()

    assert window[:, 1].tolist() == [
        1.0,
        2.0,
        3.5,
    ], f"The late reading at 3.5 belongs to the window: {window}"
    assert waited < 1.0, f"It stops waiting once 4.5 arrives, took {waited} s"


def test_a_window_stops_waiting_after_wait_s(tmp_path: Path) -> None:
    """An incomplete window must not be scored as a complete measurement."""
    path = tmp_path / "raw/log.jsonl"
    _write(path, [(1.0, 1.0, 1.0)])

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="did not reach"):
        RawReadings(path, wait_s=0.05).window(0.0, 2.0)
    waited = time.monotonic() - started

    assert 0.05 <= waited < 1.0, f"It waits wait_s, took {waited} s"


def test_a_missing_log_times_out(tmp_path: Path) -> None:
    """A missing raw log is reported instead of returning an empty score."""
    with pytest.raises(TimeoutError, match=r"missing/log\.jsonl"):
        RawReadings(tmp_path / "missing/log.jsonl", wait_s=0.01).window(
            0.0, 1.0
        )


def test_a_half_written_line_is_left_for_the_next_window(
    tmp_path: Path,
) -> None:
    """A line read before its end is written is read once it is whole."""
    path = tmp_path / "raw/log.jsonl"
    _write(path, [(1.0, 1.0, 1.0)])
    event = json.dumps(
        {
            "kind": "metric",
            "payload": {"time_s": 2.0, "lift_mn": 2.0, "drag_mn": 2.0},
        }
    )
    with path.open("a") as f:
        f.write(event[:20])
    readings = RawReadings(path, wait_s=0.01)

    with pytest.raises(TimeoutError):
        readings.window(0.0, 1.5)
    with path.open("a") as f:
        f.write(event[20:] + "\n")
        f.write(
            json.dumps(
                {
                    "kind": "metric",
                    "payload": {"time_s": 3.0, "lift_mn": 3.0, "drag_mn": 3.0},
                }
            )
            + "\n"
        )
    second = readings.window(0.0, 2.5)

    assert second[:, 1].tolist() == [
        1.0,
        2.0,
    ], "Retry keeps earlier rows and reads the completed line"


@pytest.mark.parametrize("wait_s", [0.0, -1.0, math.inf, math.nan])
def test_the_wait_must_be_a_positive_time(
    tmp_path: Path, wait_s: float
) -> None:
    """A window must be able to wait for its last reading, but not forever."""
    with pytest.raises(ValueError, match="wait_s"):
        RawReadings(tmp_path / "raw/log.jsonl", wait_s=wait_s)
