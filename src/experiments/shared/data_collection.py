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


def collect_samples(
    state: FlowGamesEnvironmentState,
    msg: Any,
    *,
    key: str,
    shape: tuple[int, ...],
    duration_s: float,
    summarize: Callable[[np.ndarray], dict[str, float]],
    window_size: int | None = None,
    stable: Callable[[np.ndarray], bool] | None = None,
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Collect sensor samples and complete an environment reset stage.

    Args:
        state: Environment state containing collection progress.
        msg: Incoming sensor sample.
        key: Prefix for the collection's temporary state.
        shape: Expected sample shape, after flattening.
        duration_s: Collection duration, or required stable duration.
        summarize: Convert completed samples to metrics.
        window_size: Retain this many recent samples; None retains all.
        stable: Optional stability condition applied to a full window.

    Returns:
        Updated state and metrics when collection completes.
    """
    samples_key, start_key = f"{key}_samples", f"{key}_start"
    now = time.monotonic()
    samples = list(state.extra.get(samples_key, []))
    sample = np.asarray(msg, dtype=float).reshape(-1)
    valid = sample.shape == shape and bool(np.isfinite(sample).all())
    if valid:
        samples.append(sample)
    if window_size is not None:
        samples = samples[-window_size:]
    rows = np.asarray(samples, dtype=float).reshape(-1, *shape)
    start = state.extra.get(start_key)
    if stable is None:
        start = now if start is None else start
    elif (
        valid
        and (window_size is None or len(samples) == window_size)
        and stable(rows)
    ):
        start = now if start is None else start
    else:
        start = None
    if start is not None and now - start >= duration_s:
        metrics = summarize(rows)
        state = state.remove_extra_keys([samples_key, start_key])
        return state.update_extra(ready=True), metrics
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
    state, metrics = collect_samples(
        state,
        msg,
        key=output_key,
        shape=(1,),
        duration_s=stable_after,
        window_size=window_size,
        stable=lambda samples: bool(
            stability_range[0] <= samples.mean() <= stability_range[1]
        ),
        summarize=lambda samples: {output_key: float(samples.mean())},
    )
    if metrics:
        state = state.update_extra(**metrics)
        logger.info(
            f"Torque reference ({torque_topic}): {metrics[output_key]:.4f}"
        )
    return state, metrics
