"""Neutral-force references collected through the shared reset callback."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.metrics import force_statistics
from experiments.shared.data_collection import collect_reference_samples
from flowgames.environment.state import FlowGamesEnvironmentState


def _metrics(samples: np.ndarray) -> dict[str, float]:
    """Name force statistics for the environment's data-collection logger."""
    return {
        f"force_reference_{key}": value
        for key, value in force_statistics(samples).items()
        if key == "n_readings" or key.endswith("_mn")
    }


def collect_force_reference(
    state: FlowGamesEnvironmentState,
    msg: Any,
    *,
    window_size: int,
    stable_after: float,
    stability_range: Any,
) -> tuple[FlowGamesEnvironmentState, dict[str, float]]:
    """Collect a force reference once the rolling means remain in range.

    Args:
        state: Environment state holding collection progress.
        msg: Lift and drag in mN.
        window_size: Samples in the lift and drag reference.
        stable_after: Seconds both rolling means must remain in range.
        stability_range: Lower and upper [lift, drag] bounds in mN.

    Returns:
        Updated state and force statistics for the standard reset logger.
    """
    return collect_reference_samples(
        state,
        msg,
        key="force_reference",
        shape=(2,),
        window_size=window_size,
        stable_after=stable_after,
        stability_range=stability_range,
        summarize=_metrics,
    )


def validate_force_reference(force_reference: Mapping[str, Any]) -> None:
    """Reject invalid baseline settings before starting the experiment."""
    window_size = force_reference["window_size"]
    stable_after = force_reference["stable_after"]
    bounds = np.asarray(force_reference["stability_range"], dtype=float)
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, int)
        or window_size <= 0
    ):
        raise ValueError(
            "force_reference.window_size must be a positive integer"
        )
    if not np.isfinite(stable_after) or stable_after < 0:
        raise ValueError(
            "force_reference.stable_after must be finite and nonnegative"
        )
    if (
        bounds.shape != (2, 2)
        or np.isnan(bounds).any()
        or np.any(bounds[0] > bounds[1])
    ):
        raise ValueError(
            "force_reference.stability_range needs ordered "
            "lower and upper [lift, drag] bounds"
        )
