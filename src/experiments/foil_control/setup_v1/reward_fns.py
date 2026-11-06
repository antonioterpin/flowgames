"""Bind the shared force objectives to the foil's load cell."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.foil_control.setup_v1.metrics import DRAG_FLOOR_MN
from experiments.shared.force_rewards import build_force_reward_fns
from flowgames.environment.state import FlowGamesEnvironmentState


def _forces(state: FlowGamesEnvironmentState) -> tuple[float, float]:
    """Read finite lift and drag in mN for every foil reward."""
    forces = state.latest_measurements.get(Topics.LOADCELL_FORCES)
    if forces is None:
        raise ValueError(
            f"Foil rewards need the load cell's forces on "
            f"{Topics.LOADCELL_FORCES!r}, but none have arrived."
        )
    lift, drag = (float(force) for force in np.asarray(forces, dtype=float))
    if not (np.isfinite(lift) and np.isfinite(drag)):
        raise ValueError(
            f"Foil rewards need finite forces, got lift {lift} and drag "
            f"{drag} mN."
        )
    return lift, drag


def build_reward_fns(
    config: Mapping[str, Any],
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Keep foil settings in mN while sharing the objective definitions."""
    return build_force_reward_fns(
        config,
        read_forces=_forces,
        agent_id=Agents.AGENT_0,
        min_drag=DRAG_FLOOR_MN,
        history_prefix="foil",
    )
