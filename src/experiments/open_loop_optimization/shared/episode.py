"""Evaluate an open-loop policy through the standard experiment environment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from experiments.open_loop_optimization.shared.solver_types import (
    Params,
    TeamScores,
)
from experiments.shared.agents.episode import Policy, episode_steps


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
        policy: Callable[[Params], Policy],
        summarize: Callable[[Sequence[dict[str, Any]]], TeamScores],
        settle_steps: int,
        window_steps: int,
    ) -> None:
        """Configure an episode's policy, measurement window and reduction.

        Args:
            env: Gymnasium experiment environment.
            policy: Build an open-loop policy from trial parameters.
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
        observations: list[dict[str, Any]] = []
        for step, sample in enumerate(
            episode_steps(self.env, self.policy(params))
        ):
            if (
                self.settle_steps
                <= step
                < self.settle_steps + self.window_steps
            ):
                observations.append(sample.observation)
        if len(observations) != self.window_steps:
            raise IncompleteEpisodeError(
                "The episode ended before the measurement window completed."
            )
        return self.summarize(observations)
