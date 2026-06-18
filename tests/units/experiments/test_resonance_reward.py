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
