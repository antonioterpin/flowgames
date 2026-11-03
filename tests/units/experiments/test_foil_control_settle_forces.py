"""Reset-force collection uses standard environment metrics and state."""

import math
from typing import Any

import numpy as np
import pytest

from experiments.foil_control.setup_v1 import settle_forces
from experiments.shared import data_collection
from flowgames.environment.state import FlowGamesEnvironmentState


def _record(
    monkeypatch: pytest.MonkeyPatch,
    samples: list[tuple[float, Any]],
    state: FlowGamesEnvironmentState | None = None,
) -> tuple[FlowGamesEnvironmentState, list[dict[str, float]]]:
    """Feed timed samples through a one-second collection."""
    state = state or FlowGamesEnvironmentState(agents={})
    metrics = []
    for timestamp, reading in samples:
        monkeypatch.setattr(
            data_collection.time, "monotonic", lambda: timestamp
        )
        state, scores = settle_forces.record_settle_forces(
            state, reading, duration_s=1.0
        )
        metrics.append(scores)
    return state, metrics


def test_collection_finishes_with_force_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return metrics once the time expires and clear accumulated samples."""
    state, metrics = _record(
        monkeypatch, [(5, [200, 30]), (5.5, [204, 32]), (6, [203, 35])]
    )
    assert metrics[:2] == [{}, {}], "Accumulate until the duration expires"
    assert state.extra == {
        "ready": True
    }, "Release collection state at completion"
    assert metrics[-1] == pytest.approx(
        {
            "settle_n_readings": 3,
            "settle_lift_mn": np.mean([200, 204, 203]),
            "settle_drag_mn": np.mean([30, 32, 35]),
            "settle_lift_std_mn": np.std([200, 204, 203]),
            "settle_drag_std_mn": np.std([30, 32, 35]),
        }
    ), "Return metrics for the environment's standard data collection logger"


def test_successive_resets_collect_independent_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed collection leaves no readings for the next reset."""
    state, _ = _record(monkeypatch, [(0, [10, 1]), (1, [10, 1])])
    state = state.remove_extra_keys(["ready"])
    _, metrics = _record(monkeypatch, [(2, [30, 3]), (3, [30, 3])], state)
    assert (
        metrics[-1]["settle_lift_mn"] == 30
    ), "Use only the new reset's samples"
    assert metrics[-1]["settle_n_readings"] == 2, "Restart the count"


@pytest.mark.parametrize("reading", [[math.nan, 1], [1, math.inf], [1], []])
def test_invalid_readings_still_allow_reset_completion(
    monkeypatch: pytest.MonkeyPatch, reading: list[float]
) -> None:
    """Empty collections finish with a zero count and missing statistics."""
    state, metrics = _record(monkeypatch, [(0, reading), (1, reading)])
    assert state.extra["ready"], "Finish even when every reading is invalid"
    assert metrics[-1]["settle_n_readings"] == 0, "Exclude invalid force pairs"
    assert math.isnan(
        metrics[-1]["settle_lift_mn"]
    ), "Represent an empty collection"
