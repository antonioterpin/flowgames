"""Evaluate an open-loop policy through the standard experiment environment."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
)
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class IncompleteEpisodeError(Exception):
    """An episode ended before its measurement window completed."""


@dataclass(frozen=True)
class MeasurementWindow:
    """Observations and monotonic timestamps from a completed window.

    Attributes:
        observations: Nonterminal observations from measurement steps.
        timestamps: Time each observation was received.
        start_s: Time immediately before the first measurement step.
        end_s: Time immediately after the last measurement step.
    """

    observations: list[dict[str, Any]]
    timestamps: list[float]
    start_s: float
    end_s: float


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
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure an episode's policy, measurement window and reduction.

        Args:
            env: Gymnasium experiment environment.
            policy: Map parameters and episode step index to an action.
            summarize: Compute named scores from the measurement window.
            settle_steps: Steps before recording observations.
            window_steps: Number of observations to record.
            clock: Monotonic clock shared with any external measurements.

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
        self.clock = clock

    def __call__(self, params: Params) -> TeamScores:
        """Evaluate parameters in a fresh episode, returning measured scores.

        Args:
            params: Parameters held fixed throughout the episode.

        Returns:
            Named scores computed from the completed measurement window.

        Raises:
            IncompleteEpisodeError: If termination interrupts measurement.
        """
        return self.summarize(self.measure(params).observations)

    def measure(self, params: Params) -> MeasurementWindow:
        """Run one episode and retain its measurement timing.

        Args:
            params: Parameters held fixed throughout the episode.

        Returns:
            The completed window, excluding the repeated terminal sample.
            A run ending after measurement preserves the completed window.

        Raises:
            IncompleteEpisodeError: If termination interrupts measurement.
            FlowGamesRunDoneError: If the run stops before measurement ends.
        """
        self.env.reset()
        observations: list[dict[str, Any]] = []
        timestamps: list[float] = []
        start_s = end_s = self.clock()
        step = 0
        while True:
            if step == self.settle_steps:
                start_s = self.clock()
            try:
                observation, _, terminated, truncated, _ = self.env.step(
                    self.policy(params, step)
                )
            except FlowGamesRunDoneError:
                if len(observations) == self.window_steps:
                    break
                raise
            if terminated or truncated:
                break
            if (
                self.settle_steps
                <= step
                < self.settle_steps + self.window_steps
            ):
                observations.append(observation)
                end_s = self.clock()
                timestamps.append(end_s)
            step += 1
        if len(observations) != self.window_steps:
            raise IncompleteEpisodeError(
                "The episode ended before the measurement window completed."
            )
        return MeasurementWindow(observations, timestamps, start_s, end_s)
