"""The foil's BEACON campaign: its box, its wall and its offline evaluator.

The parameters are the KSTX06plus foil's seven joint angles, ``joint_1``
to ``joint_7``, in geometric degrees, each within the joints' ceiling;
the outputs are the load cell's ``lift_mn`` and ``drag_mn``. A pose is
admissible while link 7's tip stays within ``WALL_LIMIT_MM`` of the
centreline, either side. Offline, a pose is scored with the
``foil_force`` law, as the offline optimum scores it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1 import optimum
from experiments.open_loop_optimization.shared.solvers.base import (
    Evaluator,
    Params,
    TeamScores,
)
from experiments.open_loop_optimization.shared.solvers.beacon import (
    Admissible,
    BeaconSolverConfig,
)
from flowgames.actuation.hw.kstx06plus.config import JOINT_ANGLE_LIMIT_DEG
from flowgames.actuation.sim.kstx06plus.foil import N_JOINTS, link_tip_mm

JOINTS: tuple[str, ...] = tuple(f"joint_{i + 1}" for i in range(N_JOINTS))
OUTPUTS: tuple[str, str] = ("lift_mn", "drag_mn")
# How far link 7's tip may reach across the channel, either side of the
# centreline, mm.
WALL_LIMIT_MM = 25.0


def joint_box() -> dict[str, dict[str, float]]:
    """Each joint's range: its ceiling, either way.

    Returns:
        ``{joint: {"low": ..., "high": ...}}``, joint 1 first.
    """
    return {
        joint: {"low": -JOINT_ANGLE_LIMIT_DEG, "high": JOINT_ANGLE_LIMIT_DEG}
        for joint in JOINTS
    }


def beacon_config(artifacts_dir: Path, **overrides: Any) -> BeaconSolverConfig:
    """The campaign's BEACON settings: the joints' box, lift and drag.

    Args:
        artifacts_dir: Where the campaign's files are written.
        **overrides: Any other setting of :class:`BeaconSolverConfig`.

    Returns:
        The settings, the solver's defaults where not overridden.
    """
    return BeaconSolverConfig(
        params=joint_box(),
        outputs=list(OUTPUTS),
        artifacts_dir=artifacts_dir,
        **overrides,
    )


def trailing_edge_clear(wall_limit_mm: float = WALL_LIMIT_MM) -> Admissible:
    """Admits the poses whose link 7 tip stays within the wall.

    Args:
        wall_limit_mm: How far the tip may reach either side of the
            centreline, mm.

    Returns:
        A filter from poses, ``(n, 7)`` in joint order, to whether each
        is admissible.
    """

    def clear(poses: np.ndarray) -> np.ndarray:
        return np.abs(link_tip_mm(poses)[:, 1]) <= wall_limit_mm

    return clear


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
