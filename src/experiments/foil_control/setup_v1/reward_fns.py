"""Foil objectives using instantaneous forces or episode force means."""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Topics
from experiments.foil_control.setup_v1.metrics import DRAG_FLOOR_MN
from experiments.shared.force_rewards import build_force_reward_fns
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.validation import is_number


def _forces(state: FlowGamesEnvironmentState) -> tuple[float, float]:
    """Read finite lift and drag in mN for the shared force objectives."""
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


def _initial_potential(
    state: FlowGamesEnvironmentState, *, min_drag_mn: float
) -> float:
    """Read the neutral force ratio collected before this episode."""
    reference = np.asarray(
        state.extra.get(f"{Topics.LOADCELL_FORCES}_reference"), dtype=float
    )
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError("Mean L/D needs a finite neutral force reference")
    lift, drag = reference
    if drag <= min_drag_mn:
        raise ValueError(
            f"Mean L/D needs neutral mean drag > {min_drag_mn} mN; "
            f"got {drag} mN"
        )
    return float(lift / drag)


def _mean_lift_to_drag(
    state: FlowGamesEnvironmentState,
    *,
    min_readings: int,
    min_drag_mn: float,
    subtract_initial_potential: bool,
) -> float:
    """Credit the eligible ratio, optionally relative to the neutral ratio."""
    agent = state.agents[Agents.AGENT_0]
    initial = (
        _initial_potential(state, min_drag_mn=min_drag_mn)
        if subtract_initial_potential
        else 0.0
    )
    potential = 0.0
    if agent.n_observations:
        values = np.asarray(
            state.latest_measurements.get(Topics.FORCE_MEAN), dtype=float
        )
        if (
            values.shape != (3,)
            or not np.isfinite(values).all()
            or values[2] < 0
            or values[2] != int(values[2])
        ):
            raise ValueError(
                "Mean L/D needs finite force means and sample count"
            )
        lift, drag, count = values
        if count >= min_readings:
            if drag <= min_drag_mn:
                raise ValueError(
                    f"Mean L/D needs mean drag > {min_drag_mn} mN; "
                    f"got {drag} mN after {int(count)} readings"
                )
            potential = float(lift / drag) - initial
    return potential - agent.cumulative_reward


def build_reward_fns(
    config: Mapping[str, Any],
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Keep foil settings in mN while sharing the objective definitions."""
    rewards = build_force_reward_fns(
        config,
        read_forces=_forces,
        agent_id=Agents.AGENT_0,
        min_drag=DRAG_FLOOR_MN,
        history_prefix="foil",
    )
    settings = config.get("mean_lift_to_drag", {})
    min_readings = settings.get("min_readings", 30)
    min_drag = settings.get("min_drag_mn", DRAG_FLOOR_MN)
    subtract_initial = settings.get("subtract_initial_potential", False)
    if (
        isinstance(min_readings, bool)
        or not isinstance(min_readings, int)
        or min_readings < 1
    ):
        raise ValueError(
            "reward.mean_lift_to_drag.min_readings must be positive integer"
        )
    if not is_number(min_drag) or min_drag < 0:
        raise ValueError(
            "reward.mean_lift_to_drag.min_drag_mn must be finite "
            "and nonnegative"
        )
    if not isinstance(subtract_initial, bool):
        raise ValueError(
            "reward.mean_lift_to_drag.subtract_initial_potential "
            "must be a bool"
        )
    rewards["mean_lift_to_drag"] = partial(
        _mean_lift_to_drag,
        min_readings=min_readings,
        min_drag_mn=min_drag,
        subtract_initial_potential=subtract_initial,
    )
    return rewards
