"""Reset-time sensor collection and reference measurements."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import goggles as gg
import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState

logger = gg.get_logger(
    "flowgames.experiments.shared.data_collection",
    scope="flowgames.experiments.shared.data_collection",
    with_metrics=True,
)


def collect_reference_samples(
    state: FlowGamesEnvironmentState,
    msg: Any,
    *,
    key: str,
    shape: tuple[int, ...],
    window_size: int,
    stable_after: float,
    stability_range: Any,
    summarize: Callable[[np.ndarray], dict[str, float]],
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Collect sensor samples and complete an environment reset stage.

    Args:
        state: Environment state containing collection progress.
        msg: Incoming sensor sample.
        key: Prefix for the collection's temporary state.
        shape: Expected sample shape, after flattening.
        summarize: Convert completed samples to metrics.
        window_size: Number of recent samples in the reference.
        stable_after: Seconds the full window mean must remain in range.
        stability_range: Inclusive lower and upper bounds, scalar or per axis.

    Returns:
        Updated state and metrics when collection completes.
    """
    samples_key, start_key = f"{key}_samples", f"{key}_start"
    now = time.monotonic()
    samples = list(state.extra.get(samples_key, []))
    sample = np.asarray(msg, dtype=float).reshape(-1)
    valid = sample.shape == shape and bool(np.isfinite(sample).all())
    samples = [*samples, sample.copy()][-window_size:] if valid else []
    rows = np.asarray(samples, dtype=float).reshape(-1, *shape)
    start = state.extra.get(start_key)
    lower, upper = np.asarray(stability_range, dtype=float)
    in_range = len(samples) == window_size and bool(
        np.all((lower <= rows.mean(axis=0)) & (rows.mean(axis=0) <= upper))
    )
    start = (now if start is None else start) if in_range else None
    if start is not None and now - start >= stable_after:
        metrics = summarize(rows)
        state = state.remove_extra_keys([samples_key, start_key])
        return state.update_extra(ready=True, **metrics), metrics
    return state.update_extra(**{samples_key: samples, start_key: start}), {}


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
    state, metrics = collect_reference_samples(
        state,
        msg,
        key=output_key,
        shape=(1,),
        stable_after=stable_after,
        window_size=window_size,
        stability_range=stability_range,
        summarize=lambda samples: {output_key: float(samples.mean())},
    )
    if metrics:
        logger.info(
            f"Torque reference ({torque_topic}): {metrics[output_key]:.4f}"
        )
    return state, metrics
