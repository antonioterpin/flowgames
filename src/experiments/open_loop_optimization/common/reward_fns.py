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
# A per-team reward factory: given an agent id, return a fresh reward for that
# team. Stateful modes (``resonance``) return an independent instance per call
# so no two teams share matched-filter state; stateless modes ignore the id and
# return their shared singleton.
_RewardFactory = Callable[[str], _RewardFn]


def make_resonance_reward(
    *,
    speed_topic: str,
    resonant_freq_hz: float = 1.0,
    update_hz: float = 30.0,
    window_s: float = 2.0,
) -> _RewardFn:
    """Reward = the resonant amplitude of the actuator's commanded speed.

    Applies the ``resonant_drag_law`` matched filter to the actuator speed read
    from ``state.latest_measurements[speed_topic]``. The actuator reports its
    measured speed in RPM on both backends (in simulation an ideal tracker of
    the sine command), so this reward peaks when the agent drives at
    ``resonant_freq_hz`` and its magnitude scales with the motor's speed cap.
    The open-loop experiment's optimum is then the known resonant frequency,
    so the whole sweep returns a predictable value. One reward per team (each
    reads its own speed topic) keeps it multi-team ready.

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
    speed_topics: dict[str, str] | None = None,
    resonant_freq_hz: float = 1.0,
) -> dict[str, _RewardFactory]:
    """Return the open_loop_optimization reward registry as per-team factories.

    Each mode maps to a factory ``agent_id -> reward`` rather than to a single
    shared reward, so a caller instantiates one reward per team. This matters
    for the stateful ``resonance`` mode: every team gets a **fresh**
    :func:`make_resonance_reward` instance (its own matched-filter
    ``law_state``) reading its own speed topic. Binding several teams to one
    shared closure would advance that single ``law_state`` once per team per env
    step -- e.g. twice per step for two teams -- halving the filter's effective
    time base and shifting the detected frequency; distinct instances avoid
    that. The stateless drag/zero modes hold no per-call state, so their factory
    returns one shared function object regardless of the agent id.

    Args:
        torque_topic: Torque topic the drag rewards read.
        reference_key: Env-state key holding the baseline torque, or ``None``
            to use a fixed 0 baseline (e.g. in sim, where the no-actuation
            torque is exactly 0 and no calibration step runs).
        speed_topic: Default actuator speed topic the ``resonance`` reward
            reads for any team without a ``speed_topics`` entry. When both this
            and ``speed_topics`` are ``None`` the ``resonance`` mode is not
            registered.
        speed_topics: Optional per-agent override mapping an agent id to the
            speed topic its ``resonance`` reward reads; entries take precedence
            over ``speed_topic``, letting each team read its own topic.
        resonant_freq_hz: The rewarded frequency for the ``resonance`` mode.

    Returns:
        Registry mapping each open-loop reward mode name (``zero_reward``,
        ``drag_reduction``, ``drag_increase``, plus ``resonance`` when a speed
        topic is given) to a factory ``agent_id -> reward``.
    """

    def _shared(fn: _RewardFn) -> _RewardFactory:
        """Wrap a stateless reward as a factory that ignores the agent id.

        Args:
            fn: The stateless reward every team can safely share.

        Returns:
            A factory returning ``fn`` for any agent id.
        """

        def factory(agent_id: str) -> _RewardFn:
            """Return the shared stateless reward for ``agent_id``.

            Args:
                agent_id: Requesting team's agent id (unused; stateless).

            Returns:
                The shared reward function.
            """
            return fn

        return factory

    fns: dict[str, _RewardFactory] = {
        "zero_reward": _shared(reward_zero),
        "drag_reduction": _shared(
            functools.partial(
                reward_drag_reduction,
                torque_topic=torque_topic,
                reference_key=reference_key,
            )
        ),
        "drag_increase": _shared(
            functools.partial(
                reward_drag_increase,
                torque_topic=torque_topic,
                reference_key=reference_key,
            )
        ),
    }

    per_team_topics = speed_topics or {}
    if speed_topic is not None or per_team_topics:

        def resonance_factory(agent_id: str) -> _RewardFn:
            """Build a fresh resonance reward for ``agent_id``.

            Args:
                agent_id: Team's agent id, selecting its per-team speed topic.

            Returns:
                A new :func:`make_resonance_reward` with its own ``law_state``,
                reading the agent's own speed topic.

            Raises:
                ValueError: If no speed topic is configured for ``agent_id``.
            """
            topic = per_team_topics.get(agent_id, speed_topic)
            if topic is None:
                raise ValueError(
                    f"No resonance speed topic for agent {agent_id!r}; pass "
                    "speed_topic or add the agent to speed_topics."
                )
            return make_resonance_reward(
                speed_topic=topic, resonant_freq_hz=resonant_freq_hz
            )

        fns["resonance"] = resonance_factory

    return fns
