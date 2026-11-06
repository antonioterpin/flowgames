"""Reward function registry for multielementwing_control (setup_v1)."""

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from experiments.multielementwing_control.setup_v1.configs.network import (
    Topics,
)
from experiments.multielementwing_control.setup_v1.forces import WingForces
from experiments.shared.force_rewards import build_force_reward_fns
from flowgames.environment.state import FlowGamesEnvironmentState


def build_reward_fns(
    *,
    agent_id: str,
    active_elements: int,
    min_drag: float,
    lift_sign: float = 1.0,
    drag_sign: float = 1.0,
    elements: Sequence[int] | None = None,
    average_readings: int = 5,
    window_readings: int = 100,
    lift_constraint: Mapping[str, Any] | None = None,
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Build the reward registry of a run from the ``reward`` section.

    Shared foil objectives use selected force sums in mN.

    Args:
        agent_id: The agent the reward is computed for.
        active_elements: Number of controlled elements available for selection.
        min_drag: Positive drag denominator floor in mN.
        lift_sign: Factor on the measured lift, 1 or -1.
        drag_sign: Factor on the measured drag, 1 or -1.
        elements: Wing IDs to sum; None selects all active elements.
        average_readings: Moving-average length for fluctuation objectives.
        window_readings: Standard-deviation window length.
        lift_constraint: Optional soft lift target in mN.

    Returns:
        Instantaneous, fluctuation-minimizing and constrained objectives.
    """
    selection = WingForces.make(
        active_elements, elements, lift_sign=lift_sign, drag_sign=drag_sign
    )
    config: dict[str, Any] = {
        "average_readings": average_readings,
        "window_readings": window_readings,
    }
    if lift_constraint is not None:
        config["lift_constraint"] = lift_constraint
    prefix = "wing:" + ",".join(map(str, selection.elements))

    def read_forces(state: FlowGamesEnvironmentState) -> tuple[float, float]:
        forces = selection.read(
            state.latest_measurements.get(Topics.FEEDBACK, [])
        )
        if forces is None:
            raise ValueError("Selected wing forces are invalid")
        return forces

    objectives = build_force_reward_fns(
        config,
        read_forces=read_forces,
        agent_id=agent_id,
        min_drag=min_drag,
        history_prefix=prefix,
    )
    return {
        name: partial(
            _valid_reward,
            reward=reward,
            selection=selection,
            history_prefix=prefix,
        )
        for name, reward in objectives.items()
    }


def _valid_reward(
    state: FlowGamesEnvironmentState,
    *,
    reward: Callable[[FlowGamesEnvironmentState], float],
    selection: WingForces,
    history_prefix: str,
) -> float:
    """Clear fluctuation history at invalid readings."""
    if (
        selection.read(state.latest_measurements.get(Topics.FEEDBACK, []))
        is None
    ):
        for key in list(state.extra):
            if key.startswith(history_prefix + ":"):
                del state.extra[key]
        return 0.0
    return reward(state)
