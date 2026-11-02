"""Foil parameter bounds and outputs for BEACON.

The search parameters are the seven joint angles, ``joint_1`` to
``joint_7``, in geometric degrees within the actuator limits. The outputs
are ``lift_mn`` and ``drag_mn``. Pose limits come from the shared actuator
configuration. The experiment environment supplies the measurements.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

import numpy as np

from experiments.foil_control.setup_v1 import optimum
from experiments.open_loop_optimization.shared.solvers import SOLVER_CONFIGS
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    Params,
    TeamScores,
)
from experiments.open_loop_optimization.shared.solvers.beacon import (
    Admissible,
    BeaconSolverConfig,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.shared.kstx06plus import N_JOINTS

JOINTS: tuple[str, ...] = tuple(f"joint_{i + 1}" for i in range(N_JOINTS))
OUTPUTS: tuple[str, str] = ("lift_mn", "drag_mn")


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
    **overrides: Any,
) -> BeaconSolverConfig:
    """Configure BEACON to search joint angles for lift and drag.

    Args:
        artifacts_dir: Output directory for the search results.
        foil: Actuator configuration used for the joint bounds.
        **overrides: Overrides for :class:`BeaconSolverConfig` defaults.

    Returns:
        The solver configuration with the requested overrides.
    """
    return SOLVER_CONFIGS["beacon"](
        params=joint_box(foil),
        outputs=list(OUTPUTS),
        artifacts_dir=artifacts_dir,
        **overrides,
    )


def confident(
    confidence_floor: float = optimum.CONFIDENCE_FLOOR,
    *,
    water_speed_m_s: float = optimum.WATER_SPEED_M_S,
) -> Admissible:
    """Filter offline poses by their NeuralFoil confidence score.

    A confidence threshold restricts the modeled search; it does not
    establish the accuracy of the predicted forces.

    Args:
        confidence_floor: The least confidence a pose may have.
        water_speed_m_s: The water speed the law is run at.

    Returns:
        A filter from poses, ``(n, 7)`` in joint order, to whether each
        is admissible.
    """
    settings = optimum.law_settings(water_speed_m_s)

    def sure(poses: np.ndarray) -> np.ndarray:
        return np.array(
            [
                optimum.evaluate(settings, pose).confidence >= confidence_floor
                for pose in np.asarray(poses, dtype=float)
            ],
            dtype=bool,
        )

    return sure


def all_of(*checks: Admissible) -> Admissible:
    """Combine admissibility checks, evaluating only surviving candidates.

    Place expensive checks last to avoid unnecessary evaluations.

    Args:
        *checks: The checks, in the order they are asked.

    Returns:
        A filter from poses, ``(n, 7)`` in joint order, to whether each
        is admissible.
    """

    def admitted(poses: np.ndarray) -> np.ndarray:
        poses = np.asarray(poses, dtype=float)
        keep = np.ones(len(poses), dtype=bool)
        for check in checks:
            if keep.any():
                keep[keep] = np.asarray(check(poses[keep]), dtype=bool)
        return keep

    return admitted


def lift_to_drag(outcomes: np.ndarray) -> np.ndarray:
    """Compute lift-to-drag ratios using the experiment reward's drag floor.

    Args:
        outcomes: Rows of (lift, drag), mN, in ``OUTPUTS``' order.

    Returns:
        One ratio per row.
    """
    rows = np.asarray(outcomes, dtype=float).reshape(-1, 2)
    return rows[:, 0] / np.maximum(rows[:, 1], optimum.DRAG_FLOOR_MN)


def offline_evaluator(
    water_speed_m_s: float = optimum.WATER_SPEED_M_S,
) -> Evaluator:
    """Scores each pose with the ``foil_force`` law.

    Args:
        water_speed_m_s: The water speed the law is run at.

    Returns:
        An evaluator from a pose, ``{joint: angle}``, to its ``lift_mn``,
        ``drag_mn`` and the model's ``confidence``.
    """
    settings = optimum.law_settings(water_speed_m_s)

    def evaluate(params: Params) -> TeamScores:
        pose = optimum.evaluate(settings, [float(params[j]) for j in JOINTS])
        return {
            "lift_mn": pose.lift_mn,
            "drag_mn": pose.drag_mn,
            "confidence": pose.confidence,
        }

    return evaluate


def reporting(evaluator: Evaluator, budget: int) -> Evaluator:
    """The evaluator, printing one line per pose as it is scored.

    Args:
        evaluator: The evaluator to wrap.
        budget: The campaign's budget, for the count.

    Returns:
        The same evaluator, reporting.
    """
    start = time.monotonic()
    count = 0

    def evaluate(params: Params) -> TeamScores:
        nonlocal count
        scores = evaluator(params)
        count += 1
        print(
            f"[beacon] {count}/{budget}: lift {scores['lift_mn']:.1f} mN, "
            f"drag {scores['drag_mn']:.1f} mN, "
            f"{time.monotonic() - start:.0f} s",
            flush=True,
        )
        return scores

    return evaluate
