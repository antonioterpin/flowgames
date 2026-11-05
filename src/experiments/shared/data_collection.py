"""Reset-time sensor collection and reference measurements."""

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
    """Collect a torque reference once its rolling mean remains in range.

    Args:
        state: Environment state holding the collection.
        msg: Incoming torque reading.
        torque_topic: Sensor topic for the completion log.
        output_key: Reference key in state.extra and the returned metrics.
        window_size: Samples in the rolling mean.
        stable_after: Required stable duration in seconds.
        stability_range: Inclusive bounds on the rolling mean.

    Returns:
        Updated state and the completed reference metric.
    """
    samples_key, start_key = f"{output_key}_samples", f"{output_key}_start"
    now = time.monotonic()
    samples = list(state.extra.get(samples_key, []))
    sample = np.asarray(msg, dtype=float).reshape(-1)
    valid = sample.shape == (1,) and bool(np.isfinite(sample).all())
    samples = [*samples, float(sample[0])][-window_size:] if valid else []
    mean = float(np.mean(samples)) if samples else np.nan
    lower, upper = stability_range
    in_range = len(samples) == window_size and lower <= mean <= upper
    start = state.extra.get(start_key)
    start = (now if start is None else start) if in_range else None
    if start is not None and now - start >= stable_after:
        metrics = {output_key: mean}
        state = state.remove_extra_keys([samples_key, start_key])
        logger.info(f"Torque reference ({torque_topic}): {mean:.4f}")
        return state.update_extra(ready=True, **metrics), metrics
    return state.update_extra(**{samples_key: samples, start_key: start}), {}
