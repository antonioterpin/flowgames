"""Unit tests for flowgames.viewer.streams numeric-series helpers."""

from __future__ import annotations

import numpy as np
import pytest

from flowgames.viewer.streams import SeriesSpec, StreamConfig, _extract_scalar


def _series(kind: str, **kw) -> SeriesSpec:
    """Build a SeriesSpec with sensible defaults for the given kind."""
    return SeriesSpec(
        name="p/s", panel="p", label="s", topic="t", kind=kind, **kw
    )


def test_extract_scalar_reads_a_plain_float() -> None:
    """A 'scalar' series casts the message straight to float."""
    assert (
        _extract_scalar(_series("scalar"), 1.5) == 1.5
    ), "A scalar series must cast the message straight to float."


def test_extract_action_indexes_by_motor_id() -> None:
    """An 'action' series reads the message dict by motor id (string key)."""
    spec = _series("action", motor_id=1)
    assert _extract_scalar(spec, {"0": 0.1, "1": 0.42}) == pytest.approx(
        0.42
    ), "An action series must index the payload by motor id."


def test_extract_feedback_indexes_into_the_array() -> None:
    """A 'feedback' series reads the configured index of the array."""
    spec = _series("feedback", index=1)
    assert _extract_scalar(spec, np.array([0.0, 0.3])) == pytest.approx(
        0.3
    ), "A feedback series must read its configured index."


def test_extract_returns_none_on_bad_payload() -> None:
    """Malformed payloads are dropped (None) rather than raising."""
    assert (
        _extract_scalar(_series("action", motor_id=9), {"1": 0.4}) is None
    ), "A missing motor id must drop the sample, not raise."
    assert (
        _extract_scalar(_series("feedback", index=5), np.array([0.1])) is None
    ), "An out-of-range index must drop the sample, not raise."
    assert (
        _extract_scalar(_series("scalar"), "not-a-number") is None
    ), "An uncastable payload must drop the sample, not raise."


def test_stream_config_rejects_action_without_motor_id() -> None:
    """An 'action' series must declare a motor id."""
    with pytest.raises(ValueError, match="requires 'motor_id'"):
        StreamConfig(streams=[], series=[_series("action")])


def test_stream_config_topics_unions_streams_and_series() -> None:
    """The topics property unions stream and series topics."""
    cfg = StreamConfig(streams=[], series=[_series("scalar")])
    assert cfg.topics == {
        "t"
    }, f"topics must union the stream and series topics, got {cfg.topics}"
