"""Observation logging bounds metric volume without changing feedback data."""

from __future__ import annotations

from typing import Any

import goggles as gg
import numpy as np
import pytest

from flowgames.environment.env import FlowGamesEnvironment


@pytest.mark.parametrize("shape", [(65,), (1026,), (16, 16, 4)])
def test_large_observations_emit_bounded_summary_metrics(
    shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A packed vision vector must not expand into one event per value."""
    env = object.__new__(FlowGamesEnvironment)
    packet = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    before = packet.copy()
    values = {"vision": packet, "reward": 1.0}
    sanitized = env._sanitize_log_dict(values)
    logger = gg.get_logger("test", with_metrics=True)
    emitted: dict[str, float] = {}

    def scalar(name: str, value: float, **_: Any) -> None:
        emitted[name] = value

    monkeypatch.setattr(logger, "scalar", scalar)
    logger.dictionary("agent0", sanitized, step=1)
    assert 4 <= len(emitted) <= 6, "Log summaries, not one event per element"
    assert emitted["agent0/vision_mean"] == pytest.approx(
        float(packet.mean())
    ), "Summaries must describe the complete packet"
    assert emitted["agent0/reward"] == 1.0, "Keep scalar reward metrics"
    assert (
        values["vision"] is packet
    ), "Logging must preserve observation ownership"
    np.testing.assert_array_equal(packet, before)


@pytest.mark.parametrize("size", [0, 1, 5, 64])
def test_small_feedback_vectors_keep_element_values(size: int) -> None:
    """Short action and motor-feedback vectors retain per-channel logging."""
    env = object.__new__(FlowGamesEnvironment)
    value = np.arange(size, dtype=np.float32)
    sanitized = env._sanitize_log_dict({"motors": value})
    assert sanitized["motors"] is value, "Preserve small vector metric keys"


@pytest.mark.parametrize("size", [16384, 16385, 65536, 65537])
def test_vector_summaries_bound_expensive_reductions(size: int) -> None:
    """Median and standard deviation use the existing payload-size budgets."""
    env = object.__new__(FlowGamesEnvironment)
    summary = env._sanitize_log_dict({"packet": np.zeros(size)})
    assert ("packet_median" in summary) == (
        size <= 128 * 128
    ), "Median must obey the small-payload budget"
    assert ("packet_std" in summary) == (
        size <= 256 * 256
    ), "Standard deviation must obey the medium-payload budget"


def test_boolean_vector_uses_numeric_summaries() -> None:
    """Packed validity masks remain loggable when they exceed the budget."""
    env = object.__new__(FlowGamesEnvironment)
    value = np.tile([True, False], 40)
    summary = env._sanitize_log_dict({"mask": value})
    assert (
        summary["mask_mean"] == 0.5
    ), "Summarize the fraction of valid entries"
    assert summary["mask_min"] == 0.0, "Keep the mask's minimum"
    assert summary["mask_max"] == 1.0, "Keep the mask's maximum"


def test_large_nonnumeric_vector_rejected() -> None:
    """Unsupported packed values fail explicitly instead of flooding metrics."""
    env = object.__new__(FlowGamesEnvironment)
    with pytest.raises(TypeError, match="Non-numeric numpy arrays"):
        env._sanitize_log_dict({"packet": np.full(65, "text")})
