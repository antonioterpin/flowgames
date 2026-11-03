"""Measure neutral-force statistics during the environment's reset."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.metrics import force_statistics
from flowgames.environment.state import FlowGamesEnvironmentState

_START_KEY = "settle_forces_start"
_READINGS_KEY = "settle_forces_readings"


def record_settle_forces(
    state: FlowGamesEnvironmentState, msg: Any, *, duration_s: float
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Collect forces until the duration expires and return metrics to log.

    Args:
        state: Environment state holding the current collection.
        msg: Lift and drag in mN.
        duration_s: Collection duration from the first received sample.

    Returns:
        Updated state and final statistics. The environment's standard
        data_collection handler records the metrics and completes the reset.
    """
    now = time.monotonic()
    start = state.extra.get(_START_KEY, now)
    readings = list(state.extra.get(_READINGS_KEY, []))
    forces = np.asarray(msg, dtype=float).reshape(-1)
    if forces.shape == (2,) and np.isfinite(forces).all():
        readings.append(tuple(forces))
    if now - start < duration_s:
        return (
            state.update_extra(
                **{
                    _START_KEY: start,
                    _READINGS_KEY: readings,
                }
            ),
            {},
        )
    scores = force_statistics(np.asarray(readings))
    metrics = {
        f"settle_{key}": value
        for key, value in scores.items()
        if key == "n_readings" or key.endswith("_mn")
    }
    state = state.remove_extra_keys([_START_KEY, _READINGS_KEY])
    return state.update_extra(ready=True), metrics
