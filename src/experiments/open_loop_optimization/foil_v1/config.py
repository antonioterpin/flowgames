"""Normalized foil controls and measured force objectives for BEACON.

Actions range from -1 to 1. The receiving actuator maps them to joint
angles using its configuration; agents and trial records retain controls.
Outputs are lift and drag, or mean reward for reward optimization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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
from flowgames.actuation.kstx06plus.kinematics import N_JOINTS

ACTIONS: tuple[str, ...] = tuple(f"action_{i + 1}" for i in range(N_JOINTS))
OUTPUTS: tuple[str, str] = ("lift_mn", "drag_mn")


def action_array(action: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate one finite control in [-1, 1] for each action channel."""
    values = np.asarray(action, dtype=float)
    if (
        values.shape != (len(ACTIONS),)
        or not np.isfinite(values).all()
        or np.any(np.abs(values) > 1)
    ):
        raise ValueError("action must contain seven finite values in [-1, 1]")
    return values


def trial_action(params: Mapping[str, float]) -> np.ndarray:
    """Read normalized trial controls, rejecting degree-based joint records."""
    if set(params) != set(ACTIONS):
        raise ValueError(
            "Trials must contain normalized action_1 through action_7; "
            "degree-based joint parameters cannot be reused as controls"
        )
    return action_array([params[name] for name in ACTIONS])


def action_box() -> dict[str, dict[str, float]]:
    """The complete normalized action box, in command order."""
    return {name: {"low": -1.0, "high": 1.0} for name in ACTIONS}


def beacon_config(
    artifacts_dir: Path,
    *,
    outputs: Sequence[str] = OUTPUTS,
    **overrides: Any,
) -> BeaconSolverConfig:
    """Configure BEACON to explore normalized controls and measured outcomes.

    Args:
        artifacts_dir: Output directory for the search results.
        outputs: Names of the measured scores modeled by the solver.
        **overrides: Overrides for the shared solver defaults.

    Returns:
        The solver configuration with the requested overrides.
    """
    return SOLVER_CONFIGS["beacon"](
        params=action_box(),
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


def mean_reward(outcomes: np.ndarray) -> np.ndarray:
    """Select the environment's mean episode reward as the objective.

    Args:
        outcomes: Rows containing one modeled mean reward each.

    Returns:
        One reward per row.
    """
    return np.asarray(outcomes, dtype=float).reshape(-1)


OBJECTIVES: dict[str, Objective] = {
    "lift_to_drag": lift_to_drag,
    "mean_reward": mean_reward,
}


def read_trials(run: Path) -> list[Trial]:
    """A BEACON run's trials, in the order measured.

    Args:
        run: The run's output folder containing recorded trial artifacts.

    Returns:
        Its trials.

    Raises:
        ValueError: If no trials exist or their controls are not normalized.
    """
    trials = read_recorded_trials(Path(run))
    if not trials:
        raise ValueError(
            f"{run} has no recorded trials: name a BEACON run's output folder."
        )
    for trial in trials:
        trial_action(trial.params)
    return trials
