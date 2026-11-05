"""Reset-time sensor collection and reference measurements."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import goggles as gg
import numpy as np

from flowgames.environment.state import FlowGamesEnvironmentState

logger = gg.get_logger(
    "flowgames.experiments.shared.data_collection",
    scope="flowgames.experiments.shared.data_collection",
    with_metrics=True,
)


def reference_metrics(
    samples: Sequence[Any], *, output_key: str
) -> dict[str, Any]:
    """Return the mean of finite scalar or array samples under output_key."""
    values = np.asarray(samples, dtype=float)
    if not values.size:
        raise ValueError("No finite readings collected for the reference")
    finite = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not finite.any():
        raise ValueError("No finite readings collected for the reference")
    mean = values[finite].mean(axis=0)
    return {output_key: float(mean.item()) if mean.size == 1 else mean}


def collect_reference(
    state: FlowGamesEnvironmentState,
    msg: Any,
    *,
    topic: str,
    output_key: str,
    window_size: int,
    stable_after: float,
    stability_range: tuple[float, float],
) -> tuple[FlowGamesEnvironmentState, dict[str, Any]]:
    """Collect a topic reference once its rolling mean remains in range.

    Args:
        state: Environment state holding the collection.
        msg: Incoming scalar or array reading.
        topic: Collection topic for the completion log.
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
    sample = np.asarray(msg, dtype=float)
    if sample.size == 1:
        sample = sample.reshape(())
    valid = sample.size > 0 and bool(np.isfinite(sample).all())
    samples = [*samples, sample.copy()][-window_size:] if valid else []
    metrics = (
        reference_metrics(samples, output_key=output_key) if samples else {}
    )
    mean = np.asarray(metrics.get(output_key, np.nan))
    lower, upper = stability_range
    in_range = len(samples) == window_size and bool(
        np.all((lower <= mean) & (mean <= upper))
    )
    start = state.extra.get(start_key)
    start = (now if start is None else start) if in_range else None
    if start is not None and now - start >= stable_after:
        state = state.remove_extra_keys([samples_key, start_key])
        logger.info(f"Reference ({topic}): {metrics[output_key]}")
        return state.update_extra(ready=True, **metrics), metrics
    return state.update_extra(**{samples_key: samples, start_key: start}), {}
