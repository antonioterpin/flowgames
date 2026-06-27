"""Shared reward function registry for open_loop_optimization.

Both setup_v0's ``build_base_configs`` and setup_v1's
``build_base_configs`` register the exact same three modes --
``zero_reward``, ``drag_reduction``, and ``drag_increase``--bound to
:func:`experiments.shared.rewards.reward_zero`,
:func:`experiments.shared.rewards.reward_drag_reduction`, and
:func:`experiments.shared.rewards.reward_drag_increase` with a
setup-specific torque topic and reference key.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from experiments.shared.rewards import (
    reward_drag_increase,
    reward_drag_reduction,
    reward_zero,
)
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.sim_water_channel.laws import resonant_drag_law

__all__ = ["build_open_loop_reward_fns", "make_resonance_reward"]

_RewardFn = Callable[[FlowGamesEnvironmentState], float]


def make_resonance_reward(
    *,
    speed_topic: str,
    resonant_freq_hz: float = 1.0,
    update_hz: float = 30.0,
    window_s: float = 2.0,
) -> _RewardFn:
    """Reward = the resonant amplitude of the actuator's commanded speed.

    Applies the ``resonant_drag_law`` matched filter to the actuator speed read
    from ``state.latest_measurements[speed_topic]``. In simulation the actuator
    publishes its applied command as feedback, so that speed equals the sine
    command -- making this reward peak when the agent drives at
    ``resonant_freq_hz``. The open-loop experiment's optimum is then the known
    resonant frequency, so the whole sweep returns a predictable value. One
    reward per team (each reads its own speed topic) keeps it multi-team ready.

    Args:
        speed_topic: Measurement key holding the actuator's commanded speed
            (e.g. the motor's ``"cylinder.speed"``).
        resonant_freq_hz: The rewarded drive frequency.
        update_hz: Control rate used for the matched filter's time base.
        window_s: Sliding-window length in seconds.

    Returns:
        A ``state -> float`` reward returning the running resonant amplitude
        (0.0 until the sliding window fills).
    """
    sim_params: dict[str, Any] = {
        "actuator_key": "u",
        "resonant_freq_hz": resonant_freq_hz,
        "update_hz": update_hz,
        "window_s": window_s,
    }
    holder: dict[str, dict[str, Any]] = {"law_state": {}}

    def reward(state: FlowGamesEnvironmentState) -> float:
        """Return the running resonant amplitude of the actuator speed.

        Args:
            state: Env state; the speed is read from ``latest_measurements``.

        Returns:
            The matched-filter amplitude at the resonant frequency.
        """
        speed = state.latest_measurements.get(speed_topic, 0.0)
        u = float(np.atleast_1d(speed)[0])
        sensors, holder["law_state"] = resonant_drag_law(
            sim_params, {"u": [u]}, {}, holder["law_state"]
        )
        torque = sensors["torque"]
        return 0.0 if torque is None else float(torque)

    return reward


def build_open_loop_reward_fns(
    *,
    torque_topic: str,
    reference_key: str | None,
    speed_topic: str | None = None,
    resonant_freq_hz: float = 1.0,
) -> dict[str, _RewardFn]:
    """Return the open_loop_optimization reward registry.

    Args:
        torque_topic: Torque topic the drag rewards read.
        reference_key: Env-state key holding the baseline torque, or ``None``
            to use a fixed 0 baseline (e.g. in sim, where the no-actuation
            torque is exactly 0 and no calibration step runs).
        speed_topic: Actuator speed topic the ``resonance`` reward reads; when
            ``None`` the ``resonance`` mode is not registered.
        resonant_freq_hz: The rewarded frequency for the ``resonance`` mode.

    Returns:
        Registry mapping each open-loop reward mode name (``zero_reward``,
        ``drag_reduction``, ``drag_increase``, plus ``resonance`` when
        ``speed_topic`` is given) to its reward function.
    """
    fns: dict[str, _RewardFn] = {
        "zero_reward": reward_zero,
        "drag_reduction": functools.partial(
            reward_drag_reduction,
            torque_topic=torque_topic,
            reference_key=reference_key,
        ),
        "drag_increase": functools.partial(
            reward_drag_increase,
            torque_topic=torque_topic,
            reference_key=reference_key,
        ),
    }
    if speed_topic is not None:
        fns["resonance"] = make_resonance_reward(
            speed_topic=speed_topic, resonant_freq_hz=resonant_freq_hz
        )
    return fns
