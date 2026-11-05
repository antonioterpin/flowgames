"""Topic reference means and stability-based reset collection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from experiments.shared import data_collection
from experiments.shared.data_collection import (
    collect_reference,
    reference_metrics,
)
from flowgames.environment.state import FlowGamesEnvironmentState

_KW: dict[str, Any] = {
    "topic": "torque",
    "output_key": "ref",
    "window_size": 3,
    "stable_after": 1.0,
    "stability_range": (4.0, 6.0),
}


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """A mutable monotonic clock patched into data_collection.

    Args:
        monkeypatch: pytest monkeypatch fixture, used to replace
            ``data_collection.time.monotonic`` with a reader of the mutable
            clock dict.

    Returns:
        A single-key dict ``{"t": <seconds>}`` whose value the test mutates to
        advance the patched monotonic clock.
    """
    c = {"t": 0.0}
    monkeypatch.setattr(data_collection.time, "monotonic", lambda: c["t"])
    return c


def test_becomes_ready_after_stable_for_stable_after(
    clock: dict[str, float],
) -> None:
    """Reference = window mean once stable for stable_after seconds.

    Args:
        clock: the mutable monotonic-clock fixture, advanced to drive the
            stability timer past ``stable_after``.
    """
    state = FlowGamesEnvironmentState(agents={})
    # Fill the window with in-range samples; not ready until the timer elapses.
    for t in (0.0, 0.1, 0.2):
        clock["t"] = t
        state, metric = collect_reference(state, 5.0, **_KW)
        assert (
            metric == {}
        ), f"Nothing is reported before the timer elapses, got {metric}"
        assert "ready" not in state.extra, (
            "The reference is not ready before the timer elapses, got"
            f" {state.extra}"
        )

    # One more stable sample past stable_after -> ready, reference set.
    clock["t"] = 1.5
    state, metric = collect_reference(state, 5.0, **_KW)
    assert (
        state.extra["ready"] is True
    ), f"Stability for stable_after must flip ready, got {state.extra}"
    assert state.extra["ref"] == pytest.approx(
        5.0
    ), f"The reference must be the window mean, got {state.extra['ref']}"
    assert metric == {
        "ref": pytest.approx(5.0)
    }, f"The reference must be reported once, got {metric}"
    # Internal bookkeeping keys are cleaned up on ready.
    assert (
        "ref_samples" not in state.extra
    ), f"The sliding window must be dropped once ready, got {state.extra}"
    assert (
        "ref_start" not in state.extra
    ), f"The stability timer must be dropped once ready, got {state.extra}"


def test_out_of_range_never_becomes_ready(clock: dict[str, float]) -> None:
    """A mean outside the stability range never sets the reference.

    Args:
        clock: the mutable monotonic-clock fixture, advanced across samples that
            all stay outside the stability range.
    """
    state = FlowGamesEnvironmentState(agents={})
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        clock["t"] = t
        state, metric = collect_reference(state, 100.0, **_KW)
        assert (
            metric == {}
        ), f"An out-of-range mean must report nothing, got {metric}"
    assert (
        "ready" not in state.extra
    ), f"An out-of-range mean must never set the reference, got {state.extra}"


def test_reference_tracks_the_sliding_window(clock: dict[str, float]) -> None:
    """Eviction works: the reference is the mean of the last window only.

    Args:
        clock: the mutable monotonic-clock fixture, advanced as samples are fed
            through the sliding window.
    """
    kw = {
        **_KW,
        "window_size": 2,
        "stable_after": 0.0,
        "stability_range": (0.0, 5.0),
    }
    state = FlowGamesEnvironmentState(agents={})
    metric: dict[str, float] = {}
    # window evicts: [10,10] out, [10,2] out, [2,2] mean 2 in -> ready
    for t, value in ((0.0, 10.0), (0.1, 10.0), (0.2, 2.0), (0.3, 2.0)):
        clock["t"] = t
        state, metric = collect_reference(state, value, **kw)
    assert state.extra["ready"] is True, (
        "The window must go stable once the old samples are evicted, got"
        f" {state.extra}"
    )
    assert metric == {
        "ref": pytest.approx(2.0)
    }, f"The reference must be the last window's mean only, got {metric}"


def test_unstable_readings_restart_the_reference_timer(
    clock: dict[str, float],
) -> None:
    """Require a continuous stable interval after a disturbance."""
    state = FlowGamesEnvironmentState(agents={})
    settings = {**_KW, "window_size": 1}
    for timestamp, value in ((0.0, 5.0), (0.8, 100.0), (1.2, 5.0), (1.9, 5.0)):
        clock["t"] = timestamp
        state, metrics = collect_reference(state, value, **settings)
        assert (
            metrics == {}
        ), "Restart the stable interval after the disturbance"
    clock["t"] = 2.3
    state, metrics = collect_reference(state, 5.0, **settings)
    assert metrics == {"ref": 5.0}, "Complete after a full stable interval"
    assert state.extra == {
        "ready": True,
        "ref": 5.0,
    }, "Release temporary sample state"


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([0.25, np.nan, 0.75, np.inf], 0.5),
        ([[2.0], [4.0]], 3.0),
        ([[1, 2, 3], [np.nan, 100, 200], [3, 4, 5]], [2.0, 3.0, 4.0]),
    ],
)
def test_reference_mean_accepts_scalar_and_vector_topics(
    samples: list, expected: float | list[float]
) -> None:
    """Use complete finite samples regardless of units or vector width."""
    metrics = reference_metrics(samples, output_key="baseline")
    assert set(metrics) == {"baseline"}, "Return the requested reference key"
    np.testing.assert_allclose(metrics["baseline"], expected)
    if isinstance(expected, float):
        assert isinstance(
            metrics["baseline"], float
        ), "Keep scalar baselines scalar"
    else:
        assert isinstance(
            metrics["baseline"], np.ndarray
        ), "Use array metric logging"


@pytest.mark.parametrize(
    "samples", [[], [np.nan], [[np.nan, 2.0]], [[1.0, np.inf]]]
)
def test_empty_or_nonfinite_reference_fails(samples: list) -> None:
    """A baseline requires at least one complete finite sample."""
    with pytest.raises(ValueError, match="No finite readings"):
        reference_metrics(samples, output_key="baseline")


def test_reference_rejects_changing_sample_shape() -> None:
    """Different payload shapes cannot describe the same reference."""
    with pytest.raises(ValueError, match="inhomogeneous"):
        reference_metrics([[1.0], [2.0, 3.0]], output_key="baseline")


def test_stable_vector_reference_uses_all_components(
    clock: dict[str, float],
) -> None:
    """All components must stay in range for the complete stable interval."""
    state = FlowGamesEnvironmentState(agents={})
    settings = {**_KW, "topic": "dimensionless", "window_size": 1}
    for timestamp, sample in (
        (0.0, [5.0, 5.0]),
        (0.8, [5.0, 9.0]),
        (1.2, [4.0, 6.0]),
    ):
        clock["t"] = timestamp
        state, metrics = collect_reference(state, sample, **settings)
        assert not metrics, "An out-of-range component restarts the timer"
    clock["t"] = 2.3
    state, metrics = collect_reference(state, [4.0, 6.0], **settings)
    np.testing.assert_allclose(metrics["ref"], [4.0, 6.0])
    np.testing.assert_allclose(state.extra["ref"], metrics["ref"])
    assert set(state.extra) == {"ref", "ready"}, "Release temporary state"


def test_stable_collection_copies_reused_payloads(
    clock: dict[str, float],
) -> None:
    """A producer mutating its buffer cannot rewrite previous samples."""
    settings = {**_KW, "window_size": 2, "stable_after": 0.0}
    sample = np.array([4.0, 4.0])
    state, _ = collect_reference(
        FlowGamesEnvironmentState(agents={}), sample, **settings
    )
    sample[:] = 6.0
    _, metrics = collect_reference(state, sample, **settings)
    np.testing.assert_allclose(metrics["ref"], [5.0, 5.0])


def test_stable_collection_accepts_scalar_encodings(
    clock: dict[str, float],
) -> None:
    """Scalar transport values and singleton arrays share one rolling window."""
    state = FlowGamesEnvironmentState(agents={})
    for sample in (5.0, np.array([5.0]), [[5.0]]):
        state, metrics = collect_reference(
            state, sample, **{**_KW, "stable_after": 0.0}
        )
    assert metrics == {
        "ref": 5.0
    }, "Preserve the torque topic's scalar encodings"
