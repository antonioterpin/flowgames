"""Shared episode execution for fixed and time-varying policies."""

from typing import Any

import numpy as np
import pytest

from experiments.shared.agents.episode import constant_policy, episode_steps
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class _Environment:
    """Return two measurements, followed by a repeated terminal sample."""

    def __init__(self, *, truncated: bool = False) -> None:
        self.truncated = truncated
        self.actions: list[float] = []
        self.resets = 0

    def reset(self) -> None:
        """Start a fresh episode."""
        self.resets += 1
        self.step_index = 0

    def step(self, action: dict[str, Any]) -> tuple:
        """Record the action and return a measurement or terminal flag."""
        self.actions.append(float(action["motor"][0]))
        action["motor"][0] = -100
        self.step_index += 1
        done = self.step_index == 3
        return (
            {"sensor": self.step_index},
            float(self.step_index),
            done and not self.truncated,
            done and self.truncated,
            {},
        )


@pytest.mark.parametrize("truncated", [False, True])
def test_constant_policy_excludes_terminal_samples(truncated: bool) -> None:
    """Both terminal flags stop measurement without modifying the action."""
    env = _Environment(truncated=truncated)
    action = {"motor": np.array([0.5])}
    policy = constant_policy(action)
    action["motor"][0] = 0.0

    samples = list(episode_steps(env, policy))

    assert env.resets == 1, "One reset starts the episode"
    assert env.actions == [0.5] * 3, "Every step holds the original action"
    assert [sample.reward for sample in samples] == [1, 2], "Fresh rewards"
    assert [sample.observation for sample in samples] == [
        {"sensor": 1},
        {"sensor": 2},
    ], "The repeated terminal observation is excluded"


def test_time_varying_policy_restarts_each_episode() -> None:
    """Step indices start at zero on every episode."""
    env = _Environment()
    for _ in range(2):
        list(episode_steps(env, lambda step: {"motor": np.array([step])}))

    assert env.actions == [0, 1, 2, 0, 1, 2], "Restart the policy clock"
    assert env.resets == 2, "Each invocation runs exactly one episode"


def test_run_completion_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller owns run shutdown when no further episode can start."""
    env = _Environment()

    def run_done() -> None:
        raise FlowGamesRunDoneError()

    monkeypatch.setattr(env, "reset", run_done)
    with pytest.raises(FlowGamesRunDoneError):
        list(episode_steps(env, constant_policy({"motor": np.array([0])})))
