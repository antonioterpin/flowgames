"""Shared data collection functions for FlowGames experiments.

This module provides reusable data collection callbacks commonly used across
experiments.
Data collection functions are called during environment reset to calibrate or
collect
baseline measurements (e.g., establishing a torque reference).
"""

from __future__ import annotations

import time
from typing import Any

import goggles as gg
import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState

logger = gg.get_logger(
    "flowgames.experiments.shared.data_collection",
    scope="flowgames.experiments.shared.data_collection",
    with_metrics=True,
)


def collect_torque_reference(
    state: FlowGamesEnvironmentState,
    msg: Any,
    *,
    torque_topic: str,
    output_key: str,
    window_size: int,
    stable_after: float,
    stability_range: tuple[float, float],
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Collect torque samples and check stability in a sliding window.

    This function is called by FlowGamesEnvironment during reset through the
    `data_collection` command. It maintains a sliding window of torque
    measurements,
    monitors stability, and sets a reference torque once stability is achieved.

    Maintains a sliding window of the last `window_size` samples. Once the
    window
    is full and the mean is within the stability range for the specified
    duration,
    sets the reference and marks ready. Uses a running sum for efficient
    computation.

    When enough samples achieve stability:
        state.extra[output_key] = mean_value
        state.extra["ready"] = True

    Args:
        state: Environment state (mutable reference).
        msg: Incoming torque measurement.
        torque_topic: The topic name to use as the key in logging (for context).
        output_key: The key in state.extra where the reference torque will be
        stored.
        window_size: Number of samples for the sliding window (e.g., 30 for 1
        second at 30Hz).
        stable_after: Number of seconds of stable measurements required before
        ready.
        stability_range: (min, max) tuple defining the stability bounds.

    Returns:
        Tuple containing:
            - Updated environment state (with reference torque when ready).
            - A metric dictionary; non-empty only when ready is set.
    """
    try:
        value = float(np.asarray(msg).item())
    except Exception:
        value = float(msg)

    # Internal keys for maintaining state
    _window_key = f"{output_key}_window"
    _running_sum_key = f"{output_key}_running_sum"
    _stable_start_time_key = f"{output_key}_stable_start_time"

    # Get the current window samples, running sum, and stable start time
    window = list(state.extra.get(_window_key, []))
    running_sum = state.extra.get(_running_sum_key, 0.0)
    stable_start_time = state.extra.get(_stable_start_time_key, None)

    # If window is full, remove the oldest sample from sum
    if len(window) == window_size:
        running_sum -= window[0]
        window = window[1:]

    # Add new sample
    window.append(value)
    running_sum += value

    # Current time for stability timing
    now = time.monotonic()

    # Check if we have a full window and if it's stable
    if len(window) == window_size:
        mean_value = running_sum / window_size
        is_stable = stability_range[0] <= mean_value <= stability_range[1]

        if is_stable:
            # Record start time if this is the first stable window
            if stable_start_time is None:
                stable_start_time = now

            # Check if we've been stable for long enough
            elapsed_time = now - stable_start_time
            if elapsed_time >= stable_after:
                # Stability achieved: set reference and mark ready
                state = state.update_extra(
                    **{output_key: mean_value, "ready": True}
                )
                state = state.remove_extra_keys(
                    [_window_key, _running_sum_key, _stable_start_time_key]
                )
                logger.info(
                    f"Torque ({torque_topic}) stable for {stable_after}s. "
                    f"Reference: {mean_value:.4f}"
                )
                metric_dict: dict[str, float] = {output_key: float(mean_value)}
                return state, metric_dict
        else:
            # Reset start time if stability is lost
            stable_start_time = None

    # Update the window, running sum, and stable start time in state for next
    # call
    state = state.update_extra(
        **{
            _window_key: window,
            _running_sum_key: running_sum,
            _stable_start_time_key: stable_start_time,
        }
    )
    return state, {}
