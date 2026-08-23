"""Tests for the derived episode-relative phase-clock observation."""

import numpy as np
import pytest

import flowgames.environment.env as env_module
from flowgames.agents.types import AgentConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.phase_clock import (
    phase_clock_observation,
)
from flowgames.types import PHASE_CLOCK_OBS_KEY


@pytest.mark.parametrize(
    ("elapsed_s", "expected"),
    [
        (0.0, [0.0, 1.0]),
        (0.25, [1.0, 0.0]),
        (0.5, [0.0, -1.0]),
        (0.75, [-1.0, 0.0]),
    ],
)
def test_phase_clock_observation_uses_physical_elapsed_time(
    elapsed_s: float, expected: list[float]
) -> None:
    """A 1 Hz clock follows elapsed seconds, independent of step cadence."""
    observation = phase_clock_observation(1.0, elapsed_s)

    assert observation.shape == (
        2,
    ), "Phase-clock observation must be a 2D vector"
    assert (
        observation.dtype == np.float32
    ), "Phase-clock observation must be a float32 vector"
    np.testing.assert_allclose(observation, expected, atol=1e-6)


def test_phase_clock_observation_respects_frequency() -> None:
    """Different physical frequencies yield different phase at one time."""
    np.testing.assert_allclose(
        phase_clock_observation(2.0, 0.125),
        [1.0, 0.0],
        atol=1e-6,
    )


def test_environment_appends_clock_from_existing_episode_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment delivery uses perf_counter minus its existing t0."""
    environment = FlowGamesEnvironment.__new__(FlowGamesEnvironment)
    environment._t0_episode = 10.0
    monkeypatch.setattr(env_module.time, "perf_counter", lambda: 10.25)
    observation = {"sensor": np.float32(3.0)}

    environment._append_phase_clock(
        observation, AgentConfig(phase_clock_hz=1.0)
    )

    np.testing.assert_allclose(
        observation[PHASE_CLOCK_OBS_KEY], [1.0, 0.0], atol=1e-6
    )


def test_environment_leaves_disabled_observation_unchanged() -> None:
    """No configured frequency means no additional observation key."""
    environment = FlowGamesEnvironment.__new__(FlowGamesEnvironment)
    environment._t0_episode = 10.0
    observation = {"sensor": np.float32(3.0)}

    environment._append_phase_clock(observation, AgentConfig())

    assert set(observation) == {
        "sensor"
    }, "No phase-clock key should be added when disabled"
