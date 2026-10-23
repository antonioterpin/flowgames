"""Reward function registry for multielementwing_control (setup_v1)."""

from collections.abc import Callable

from experiments.multielementwing_control.setup_v1.configs.network import (
    Topics,
)
from experiments.shared.rewards import make_lift_to_drag_reward
from flowgames.actuation.hw.multielementwing.actuator import FEEDBACK_NAMES
from flowgames.environment.state import FlowGamesEnvironmentState


def window_steps(window_s: float, control_hz: float) -> int:
    """Number of steps in a window of ``window_s`` at the control rate.

    Args:
        window_s: Window length in seconds.
        control_hz: Environment step rate.

    Returns:
        The rounded step count, at least 1.
    """
    return max(1, round(window_s * control_hz))


def build_reward_fns(
    *,
    agent_id: str,
    control_hz: float,
    window_s: float,
    min_drag: float,
    lift_sign: float = 1.0,
    drag_sign: float = 1.0,
) -> dict[str, Callable[[FlowGamesEnvironmentState], float]]:
    """Build the reward registry of a run from the ``reward`` section.

    The reward keeps a window of samples, so every run builds its own.

    Args:
        agent_id: The agent the reward is computed for.
        control_hz: Environment step rate.
        window_s: Window the lift and drag means are taken over, in
            seconds.
        min_drag: Lower bound on the drag mean, in the firmware's force
            units.
        lift_sign: Factor on the measured lift, 1 or -1.
        drag_sign: Factor on the measured drag, 1 or -1.

    Returns:
        Registry mapping ``"lift_to_drag"`` to the reward of elements 1
        and 2.
    """
    return {
        "lift_to_drag": make_lift_to_drag_reward(
            feedback_topic=Topics.FEEDBACK,
            agent_id=agent_id,
            lift_indices=[FEEDBACK_NAMES.index(n) for n in ("L1", "L2")],
            drag_indices=[FEEDBACK_NAMES.index(n) for n in ("D1", "D2")],
            error_index=FEEDBACK_NAMES.index("adc_error"),
            window_steps=window_steps(window_s, control_hz),
            min_drag=min_drag,
            lift_sign=lift_sign,
            drag_sign=drag_sign,
        )
    }
