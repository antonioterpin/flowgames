"""Verify structured benchmark results and compatibility with cached timings."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.channel_tracking import benchmark
from experiments.channel_tracking.iterative_study import read
from experiments.channel_tracking.storage import (
    read_artifact,
    read_events,
    write_json,
)


def test_benchmark_records_new_candidates_and_preserves_cached_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write the same new result to the timing cache and artifact log."""
    write_json(
        tmp_path / "candidates.json",
        [{"id": "cached", "config": {}}, {"id": "measured", "config": {}}],
    )
    timing = tmp_path / "timing"
    cached = {"id": "cached", "qualified": False}
    write_json(timing / "cached.json", cached)
    monkeypatch.setattr(
        benchmark.cv2, "imread", Mock(return_value=np.zeros((2, 3), np.uint8))
    )
    make_estimator = Mock(return_value=Mock())
    monkeypatch.setattr(benchmark, "make_pair_estimator", make_estimator)

    benchmark.benchmark(tmp_path, tmp_path, budget=1000.0)
    benchmark.benchmark(tmp_path, tmp_path, budget=1000.0)

    assert (
        make_estimator.call_count == 1
    ), "Only the uncached candidate should run"
    result = read(timing / "measured.json")
    assert (
        read_artifact(timing, "candidate/measured") == result
    ), "The logged artifact should contain the complete measured result"
    artifacts = [
        event for event in read_events(timing) if event["kind"] == "artifact"
    ]
    assert (
        len(artifacts) == 1
    ), "Resuming should not emit a duplicate timing artifact"
    assert (
        read(timing / "cached.json") == cached
    ), "The prior timing should remain intact"
    assert read(tmp_path / "eligible.json") == [
        "measured"
    ], "Eligibility should use both cached and newly measured results"
