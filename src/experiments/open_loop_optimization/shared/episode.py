"""Evaluate an open-loop policy through the standard experiment environment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
)


class IncompleteEpisodeError(Exception):
    """An episode ended before its measurement window completed."""


class EpisodeEvaluator:
    """Run one parameterized policy per episode and reduce its observations.

    The experiment supplies the policy and score calculation. The evaluator
    owns episode timing and ignores the wrapper's repeated terminal sample.
    It works with either backend and has no foil or solver dependencies.
    """

    def __init__(
        self,
        env: Any,
        *,
        policy: Callable[[Params, int], dict[str, Any]],
        summarize: Callable[[Sequence[dict[str, Any]]], TeamScores],
        settle_steps: int,
        window_steps: int,
    ) -> None:
        """Configure an episode's policy, measurement window and reduction.

        Args:
            env: Gymnasium experiment environment.
            policy: Map parameters and episode step index to an action.
            summarize: Compute named scores from the measurement window.
            settle_steps: Steps before recording observations.
            window_steps: Number of observations to record.

        Raises:
            ValueError: If settling is negative or the window is empty.
        """
        if settle_steps < 0 or window_steps < 1:
            raise ValueError(
                "settle_steps must be nonnegative and window_steps positive."
            )
        self.env = env
        self.policy = policy
        self.summarize = summarize
        self.settle_steps = settle_steps
        self.window_steps = window_steps

    def __call__(self, params: Params) -> TeamScores:
        """Evaluate parameters in a fresh episode, returning measured scores.

        Args:
            params: Parameters held fixed throughout the episode.

        Returns:
            Named scores computed from the completed measurement window.

        Raises:
            IncompleteEpisodeError: If termination interrupts measurement.
        """
        self.env.reset()
        observations: list[dict[str, Any]] = []
        step = 0
        while True:
            observation, _, terminated, truncated, _ = self.env.step(
                self.policy(params, step)
            )
            if terminated or truncated:
                break
            if (
                self.settle_steps
                <= step
                < self.settle_steps + self.window_steps
            ):
                observations.append(observation)
            step += 1
        if len(observations) != self.window_steps:
            raise IncompleteEpisodeError(
                "The episode ended before the measurement window completed."
            )
        return self.summarize(observations)
