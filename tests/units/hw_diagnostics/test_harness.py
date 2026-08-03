"""Tests for the diagnostics harness's full-series data recording.

A benchmark run collects up to 15k samples per metric. ``log_series`` must
record the complete series without flooding W&B: one histogram event
carrying every sample, the verbatim array persisted to disk, and that file
emitted as a run artifact -- and never a per-sample scalar replay.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.hw_diagnostics import _harness


class _RecorderLogger:
    """Fake goggles metrics logger that records every emission."""

    def __init__(self) -> None:
        self.histograms: list[tuple[np.ndarray, str | None]] = []
        self.artifacts: list[tuple[Any, str | None]] = []
        self.scalars: list[tuple[Any, Any]] = []
        self.messages: list[str] = []

    def histogram(
        self, histogram: np.ndarray, step: int, *, name: str | None = None
    ) -> None:
        self.histograms.append((np.asarray(histogram), name))

    def artifact(
        self, data: Any, step: int, *, name: str | None = None, **extra: Any
    ) -> None:
        self.artifacts.append((data, name))

    def scalar(self, *args: Any, **kwargs: Any) -> None:
        self.scalars.append((args, kwargs))

    def info(self, msg: str) -> None:
        self.messages.append(msg)


@pytest.fixture
def series_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the harness's series directory at a temp dir."""
    target = tmp_path / "series"
    monkeypatch.setattr(_harness, "SERIES_DIR", target)
    return target


def test_log_series_keeps_every_sample(series_dir: Path) -> None:
    """The full series reaches the histogram, the file, and the artifact."""
    recorder = _RecorderLogger()
    values = [float(i) for i in range(2000)]

    _harness.log_series(recorder, "delay_ms", values)

    assert len(recorder.histograms) == 1, (
        f"expected exactly one histogram event, got "
        f"{len(recorder.histograms)}"
    )
    hist, hist_name = recorder.histograms[0]
    assert hist.size == len(values), (
        f"the histogram event must carry every sample: got {hist.size} "
        f"of {len(values)}"
    )
    assert hist_name == "delay_ms", f"histogram name wrong: {hist_name!r}"

    assert (
        len(recorder.artifacts) == 1
    ), f"expected exactly one artifact event, got {len(recorder.artifacts)}"
    payload, _ = recorder.artifacts[0]
    path = Path(payload["path"])
    assert path.exists(), f"raw series file must exist: {path}"
    assert (
        path.parent == series_dir
    ), f"series file must land in SERIES_DIR, got {path.parent}"
    np.testing.assert_array_equal(
        np.load(path),
        np.asarray(values, dtype=np.float64),
        err_msg="the persisted array must be the verbatim series",
    )


def test_log_series_never_replays_scalars(series_dir: Path) -> None:
    """No per-sample scalar emissions -- that is the W&B flood."""
    recorder = _RecorderLogger()

    _harness.log_series(recorder, "delay_ms", [1.0, 2.0, 3.0])

    assert recorder.scalars == [], (
        f"log_series must not emit per-sample scalars, got "
        f"{len(recorder.scalars)}"
    )


def test_log_delay_statistics_records_full_series(series_dir: Path) -> None:
    """The delay-stats entry point records everything via log_series."""
    recorder = _RecorderLogger()
    delays_s = [0.001 * (i % 10) for i in range(500)]

    _harness.log_delay_statistics(
        recorder,
        title="Test Delays",
        delays=delays_s,
        ranges=[0.001, 0.01],
        metric_name="test_delay_ms",
    )

    assert (
        recorder.scalars == []
    ), "delay statistics must not emit per-sample scalars"
    assert (
        len(recorder.histograms) == 1
    ), f"expected one histogram event, got {len(recorder.histograms)}"
    hist, _ = recorder.histograms[0]
    assert hist.size == len(
        delays_s
    ), f"histogram must carry all {len(delays_s)} samples, got {hist.size}"
    np.testing.assert_allclose(
        hist,
        np.asarray(delays_s) * 1000.0,
        err_msg="delays must be recorded in milliseconds",
    )
