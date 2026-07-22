"""The resonance reward peaks when the actuator is driven at the resonant freq.

make_resonance_reward applies resonant_drag_law to the actuator's commanded
speed (read from the env state), so an open-loop sweep over the drive frequency
has a known optimum -- the resonant frequency -- making the experiment's result
predictable end-to-end. These drive sine speeds through the reward and assert
the steady value is exactly the matched-filter amplitude: maximal at the
resonant frequency, ~0 off-resonance, and linear in amplitude. One reward per
team (each reads its own speed topic) keeps it multi-team ready.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.open_loop_optimization.common.reward_fns import (
    build_open_loop_reward_fns,
    make_resonance_reward,
)
from flowgames.environment.state import FlowGamesEnvironmentState

_HZ = 30.0
_TOPIC = "cylinder.speed"
_N = int(2.0 * _HZ) * 2


def _steady_reward(freq: float, amp: float = 1.0) -> float:
    """Drive a sine speed through a fresh resonance reward; return the last.

    Args:
        freq: Drive frequency in Hz of the actuator speed.
        amp: Drive amplitude of the actuator speed.

    Returns:
        The reward after a two-window sine drive at ``(freq, amp)``.
    """
    reward = make_resonance_reward(
        speed_topic=_TOPIC, resonant_freq_hz=1.0, update_hz=_HZ, window_s=2.0
    )
    last = 0.0
    for k in range(_N):
        u = amp * np.sin(2.0 * np.pi * freq * k / _HZ)
        state = FlowGamesEnvironmentState(
            agents={}, latest_measurements={_TOPIC: u}
        )
        last = reward(state)
    return last


def test_resonance_reward_peaks_at_the_resonant_frequency() -> None:
    """Maximal at the resonant freq; off-resonance drives score ~0."""
    assert _steady_reward(1.0) == pytest.approx(1.0)
    assert _steady_reward(0.5) == pytest.approx(0.0)
    assert _steady_reward(2.0) == pytest.approx(0.0)


def test_resonance_reward_is_linear_in_amplitude() -> None:
    """At resonance the reward scales with the drive amplitude."""
    full = _steady_reward(1.0, 1.0)
    half = _steady_reward(1.0, 0.5)
    assert full == pytest.approx(2.0 * half)


def test_resonance_reward_zero_without_a_speed_measurement() -> None:
    """A missing speed measurement yields ~0 reward (no resonant content)."""
    reward = make_resonance_reward(
        speed_topic=_TOPIC, resonant_freq_hz=1.0, update_hz=_HZ, window_s=2.0
    )
    last = 0.0
    for _ in range(_N):
        last = reward(FlowGamesEnvironmentState(agents={}))
    assert last == pytest.approx(0.0)


def test_two_resonance_teams_keep_independent_state_and_topics() -> None:
    """Two ``resonance`` teams each recover their own single-team baseline.

    ``build_open_loop_reward_fns`` returns a per-mode factory; instantiating
    the ``resonance`` factory once per agent id gives every team its own
    matched-filter state and its own speed topic. Driving both rewards every
    simulated step (a shared closure would advance one law state twice per
    step, halving its time base and shifting the detected frequency) must
    leave each team scoring exactly what it scores on its own: team ``a`` on
    resonance, team ``b`` off resonance and reading a different topic.
    """
    topic_a, topic_b = "speed.a", "speed.b"
    factories = build_open_loop_reward_fns(
        torque_topic="torque",
        reference_key="baseline_torque",
        speed_topics={"agent_a": topic_a, "agent_b": topic_b},
        resonant_freq_hz=1.0,
    )
    reward_a = factories["resonance"]("agent_a")
    reward_b = factories["resonance"]("agent_b")
    assert reward_a is not reward_b

    freq_a, freq_b = 1.0, 2.0
    last_a = last_b = 0.0
    for k in range(_N):
        u_a = np.sin(2.0 * np.pi * freq_a * k / _HZ)
        u_b = np.sin(2.0 * np.pi * freq_b * k / _HZ)
        state = FlowGamesEnvironmentState(
            agents={}, latest_measurements={topic_a: u_a, topic_b: u_b}
        )
        last_a = reward_a(state)
        last_b = reward_b(state)

    assert last_a == pytest.approx(_steady_reward(freq_a))
    assert last_b == pytest.approx(_steady_reward(freq_b))


def test_stateless_reward_factories_share_one_function_object() -> None:
    """Stateless modes are safe to share: the factory ignores the agent id."""
    factories = build_open_loop_reward_fns(
        torque_topic="torque", reference_key="baseline_torque"
    )
    assert "resonance" not in factories
    for mode in ("zero_reward", "drag_reduction", "drag_increase"):
        assert factories[mode]("agent_a") is factories[mode]("agent_b")
