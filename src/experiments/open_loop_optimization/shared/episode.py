"""Evaluate policies over complete experiment episodes."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
)


class IncompleteEpisodeError(Exception):
    """The environment ended an episode before delivering observations."""


class EpisodeEvaluator:
    """Run a parameterized policy and summarize the whole episode."""

    def __init__(
        self,
        env: Any,
        *,
        policy: Callable[[Params, int], dict[str, Any]],
        summarize: Callable[[Sequence[dict[str, Any]]], TeamScores],
        reset_steps: Callable[[Params], list] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure a policy, reset steps, and episode score calculation."""
        self.env = env
        self.policy = policy
        self.summarize = summarize
        self.reset_steps = reset_steps
        self.clock = clock
        self.started_s = self.ended_s = 0.0

    def __call__(self, params: Params) -> TeamScores:
        """Return scores from every observation in a completed episode."""
        return self.summarize([obs for _, obs, _ in self.samples(params)])

    def samples(
        self, params: Params
    ) -> Iterator[tuple[float, dict[str, Any], float]]:
        """Yield all episode observations and their recorded rewards.

        The FlowGames terminal response repeats the last observation, so it
        ends iteration. Motion and settling are handled by the reset sequence.
        """
        options = (
            {"reset_steps": self.reset_steps(params)}
            if self.reset_steps
            else None
        )
        observation, info = self.env.reset(options=options)
        self.ended_s = self.clock()
        start = info.get("episode_started_s")
        self.started_s = self.ended_s if start is None else float(start)
        count = 0
        if observation:
            count += 1
            yield self.ended_s - self.started_s, observation, float(
                info.get("reward", 0.0)
            )
        step = 0
        while True:
            observation, reward, terminated, truncated, _ = self.env.step(
                self.policy(params, step)
            )
            if terminated or truncated:
                break
            self.ended_s = self.clock()
            count += 1
            yield self.ended_s - self.started_s, observation, reward
            step += 1
        if not count:
            raise IncompleteEpisodeError(
                "The episode produced no observations."
            )
