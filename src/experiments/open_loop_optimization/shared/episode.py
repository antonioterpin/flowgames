"""Evaluate a fixed policy over the rewards returned by an episode."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
)


class EpisodeSample(NamedTuple):
    """One environment observation, reward and metadata delivery."""

    observation: dict[str, Any]
    reward: float
    info: dict[str, Any]


class IncompleteEpisodeError(Exception):
    """The environment ended an episode without delivering any rewards."""


class EpisodeEvaluator:
    """Hold a parameterized action until the environment ends the episode."""

    def __init__(
        self,
        env: Any,
        *,
        policy: Callable[[Params], dict[str, Any]],
        summarize: (
            Callable[[Sequence[EpisodeSample]], TeamScores] | None
        ) = None,
        reset_steps: Callable[[Params], list] | None = None,
    ) -> None:
        """Configure actions, reset inputs and trajectory statistics."""
        self.env = env
        self.policy = policy
        self.summarize = summarize
        self.reset_steps = reset_steps

    def __call__(self, params: Params) -> TeamScores:
        """Return mean reward and any requested trajectory statistics."""
        samples = self.samples(params)
        scores = {"mean_reward": float(np.mean([s.reward for s in samples]))}
        if self.summarize is not None:
            scores.update(self.summarize(samples))
        return scores

    def samples(self, params: Params) -> list[EpisodeSample]:
        """Collect rewards until completion, excluding the terminal repeat."""
        action = self.policy(params)
        options = (
            {"reset_steps": self.reset_steps(params)}
            if self.reset_steps
            else None
        )
        observation, info = self.env.reset(options=options)
        samples = []
        if info.get("reward") is not None:
            samples.append(
                EpisodeSample(observation, float(info["reward"]), info)
            )
        while True:
            observation, reward, terminated, truncated, info = self.env.step(
                action
            )
            if terminated or truncated:
                break
            samples.append(EpisodeSample(observation, reward, info))
        if not samples:
            raise IncompleteEpisodeError("The episode produced no rewards.")
        return samples
