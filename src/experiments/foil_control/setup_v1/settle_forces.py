"""Neutral-force references collected through the shared reset callback."""

from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.metrics import force_statistics
from experiments.shared.data_collection import collect_samples
from flowgames.environment.state import FlowGamesEnvironmentState


def _metrics(samples: np.ndarray) -> dict[str, float]:
    """Name force statistics for the environment's data-collection logger."""
    return {
        f"settle_{key}": value
        for key, value in force_statistics(samples).items()
        if key == "n_readings" or key.endswith("_mn")
    }


def record_settle_forces(
    state: FlowGamesEnvironmentState, msg: Any, *, duration_s: float
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Collect lift and drag for the configured neutral-reference duration.

    Args:
        state: Environment state holding collection progress.
        msg: Lift and drag in mN.
        duration_s: Collection duration in seconds.

    Returns:
        Updated state and force statistics for the standard reset logger.
    """
    return collect_samples(
        state,
        msg,
        key="settle_forces",
        shape=(2,),
        duration_s=duration_s,
        summarize=_metrics,
    )
