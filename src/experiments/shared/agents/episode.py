"""Execute open-loop policies through the standard Gymnasium environment."""

from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, TypeAlias

Policy: TypeAlias = Callable[[int], dict[str, Any]]


@dataclass(frozen=True)
class EpisodeStep:
    """A fresh observation and reward from a nonterminal environment step."""

    observation: dict[str, Any]
    reward: float


def constant_policy(action: dict[str, Any]) -> Policy:
    """Build a policy holding a copy of the supplied action at every step.

    Args:
        action: Topic values to hold throughout an episode.

    Returns:
        A policy whose commands cannot be changed by the environment.
    """
    action = deepcopy(action)
    return lambda _: deepcopy(action)


def episode_steps(env: Any, policy: Policy) -> Iterator[EpisodeStep]:
    """Reset the environment and yield measurements until the episode ends.

    The FlowGames wrapper repeats the last observation and reward on its
    terminal step. Those values are excluded. Run completion and other
    environment exceptions propagate to the caller, which owns shutdown.

    Args:
        env: Gymnasium experiment environment.
        policy: Action as a function of the zero-based episode step.

    Yields:
        Fresh observations and rewards, excluding the reset sample.
    """
    env.reset()
    step = 0
    while True:
        observation, reward, terminated, truncated, _ = env.step(policy(step))
        if terminated or truncated:
            return
        yield EpisodeStep(observation, float(reward))
        step += 1
