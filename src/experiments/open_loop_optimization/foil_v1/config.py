"""Foil parameter bounds and outputs for BEACON.

The search parameters are the seven joint angles, ``joint_1`` to
``joint_7``, in geometric degrees within the actuator limits. The outputs
are ``lift_mn`` and ``drag_mn``. Pose limits come from the shared actuator
configuration. The experiment environment supplies the measurements.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from experiments.foil_control.setup_v1.metrics import DRAG_FLOOR_MN
from experiments.open_loop_optimization.shared.solvers import SOLVER_CONFIGS
from experiments.open_loop_optimization.shared.solvers._io import (
    read_trials as read_recorded_trials,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolverConfig,
    Objective,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.shared.kstx06plus import N_JOINTS

JOINTS: tuple[str, ...] = tuple(f"joint_{i + 1}" for i in range(N_JOINTS))
OUTPUTS: tuple[str, str] = ("lift_mn", "drag_mn")
SPREAD_OUTPUTS: tuple[str, str] = ("lift_log_spread", "drag_log_spread")


def load_foil_config(**overrides: Any) -> ActuatorConfigKstx06Plus:
    """Load the shared foil actuator configuration with optional overrides.

    Args:
        **overrides: Actuator settings replacing the shared configuration.

    Returns:
        Validated actuator configuration for the complete foil.
    """
    return ActuatorConfigKstx06Plus.from_config(
        {**load_shared_config("kstx06plus"), **overrides}
    )


def joint_box(
    foil: ActuatorConfigKstx06Plus | None = None,
) -> dict[str, dict[str, float]]:
    """Return the configured angle limits for each joint.

    Args:
        foil: Actuator configuration; load the shared config when omitted.

    Returns:
        ``{joint: {"low": ..., "high": ...}}``, joint 1 first.

    Raises:
        ValueError: If the configuration does not list all joints in order.
    """
    foil = foil or load_foil_config()
    if foil.joint_nodes != FOIL_JOINT_NODES:
        raise ValueError("The foil search requires all joints in joint order.")
    return {
        joint: {"low": -limit, "high": limit}
        for joint, limit in zip(
            JOINTS, cast(tuple[float, ...], foil.max_angle_deg)
        )
    }


def beacon_config(
    artifacts_dir: Path,
    *,
    foil: ActuatorConfigKstx06Plus | None = None,
    outputs: Sequence[str] = OUTPUTS,
    **overrides: Any,
) -> BeaconSolverConfig:
    """Configure BEACON to search joint angles for lift and drag.

    Args:
        artifacts_dir: Output directory for the search results.
        foil: Actuator configuration used for the joint bounds.
        outputs: Names of the measured scores modeled by the solver.
        **overrides: Overrides for :class:`BeaconSolverConfig` defaults.

    Returns:
        The solver configuration with the requested overrides.
    """
    return SOLVER_CONFIGS["beacon"](
        params=joint_box(foil),
        outputs=list(outputs),
        artifacts_dir=artifacts_dir,
        **overrides,
    )


def lift_to_drag(outcomes: np.ndarray) -> np.ndarray:
    """Compute lift-to-drag ratios using the experiment reward's drag floor.

    Args:
        outcomes: Rows of (lift, drag), mN, in ``OUTPUTS``' order.

    Returns:
        One ratio per row.
    """
    rows = np.asarray(outcomes, dtype=float).reshape(-1, 2)
    return rows[:, 0] / np.maximum(rows[:, 1], DRAG_FLOOR_MN)


def lift_spread(outcomes: np.ndarray) -> np.ndarray:
    """Select the modeled log of lift spread as the objective.

    Args:
        outcomes: Rows of the logs of lift's and drag's spreads, in
            ``SPREAD_OUTPUTS``' order.

    Returns:
        One log of lift's spread per row.
    """
    return np.asarray(outcomes, dtype=float).reshape(-1, 2)[:, 0]


OBJECTIVES: dict[str, Objective] = {
    "lift_to_drag": lift_to_drag,
    "lift_spread": lift_spread,
}


def read_trials(run: Path) -> list[Trial]:
    """A BEACON run's trials, in the order measured.

    Args:
        run: The run's output folder containing recorded trial artifacts.

    Returns:
        Its trials.

    Raises:
        ValueError: If the folder has no recorded trials.
    """
    trials = read_recorded_trials(Path(run))
    if not trials:
        raise ValueError(
            f"{run} has no recorded trials: name a BEACON run's output folder."
        )
    return trials
