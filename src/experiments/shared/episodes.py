"""Execute open-loop episodes and retain selected observation windows."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class IncompleteEpisodeError(Exception):
    """An episode ended before its measurement window completed."""


@dataclass(frozen=True)
class MeasurementWindow:
    """Nonterminal observations and their monotonic measurement times."""

    observations: list[dict[str, Any]]
    timestamps: list[float]
    start_s: float
    end_s: float


def run_episode(
    env: Any,
    policy: Callable[[int, float], dict[str, Any] | None],
    *,
    settle_steps: int = 0,
    window_steps: int | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> MeasurementWindow:
    """Reset, execute a policy until termination, and collect a window.

    Args:
        env: Environment with Gymnasium reset and step methods.
        policy: Action at an episode step and elapsed monotonic time. A
            replay transport may accept None to wait without sending.
        settle_steps: Steps to discard before measurement.
        window_steps: Required measurement steps, or None to collect none.
        clock: Monotonic clock shared with external measurement sources.

    Returns:
        The completed window, excluding the repeated terminal observation.

    Raises:
        ValueError: If settling is negative or the window is empty.
        IncompleteEpisodeError: If termination interrupts measurement.
        FlowGamesRunDoneError: If the run ends before measurement completes.
    """
    if settle_steps < 0 or (window_steps is not None and window_steps < 1):
        raise ValueError(
            "settle_steps must be nonnegative and window_steps positive."
        )
    env.reset()
    origin = start_s = end_s = clock()
    observations: list[dict[str, Any]] = []
    timestamps: list[float] = []
    step = 0
    while True:
        if step == settle_steps:
            start_s = clock()
        try:
            observation, _, terminated, truncated, _ = env.step(
                policy(step, 0.0 if step == 0 else clock() - origin)
            )
        except FlowGamesRunDoneError:
            if window_steps is not None and len(observations) == window_steps:
                break
            raise
        if terminated or truncated:
            break
        if window_steps is not None and (
            settle_steps <= step < settle_steps + window_steps
        ):
            observations.append(observation)
            end_s = clock()
            timestamps.append(end_s)
        step += 1
    if window_steps is not None and len(observations) != window_steps:
        raise IncompleteEpisodeError(
            "The episode ended before the measurement window completed."
        )
    return MeasurementWindow(observations, timestamps, start_s, end_s)
