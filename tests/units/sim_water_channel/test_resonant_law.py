"""The resonant drag law has a known optimum: a sinusoid at its resonant freq.

Calls the law directly with command sinusoids at several frequencies and
amplitudes and asserts the steady-state torque is maximized by a pure sinusoid
at ``resonant_freq_hz`` at maximum amplitude, while off-frequency and constant
commands score ~0. This is the ground truth both the open-loop optimizer and an
RL agent should converge to. (The actuator->channel->sensor coupling is covered
by test_coupling; here we test only the law's optimum, pure-function and fast.)
"""

from __future__ import annotations

import numpy as np
import pytest

from flowgames.sim_water_channel.laws import resonant_drag_law

_HZ = 30.0
_WINDOW_S = 2.0
_PARAMS = {"resonant_freq_hz": 1.0, "update_hz": _HZ, "window_s": _WINDOW_S}
_N = int(_WINDOW_S * _HZ) * 2


def _steady_torque(command: np.ndarray) -> float:
    """Feed a command sequence through the law; return the last torque.

    Args:
        command: Per-step cylinder command samples to drive the law.

    Returns:
        The most recent non-None steady-state torque, as a float.
    """
    state: dict = {}
    last = 0.0
    for u in command:
        sensors, state = resonant_drag_law(
            _PARAMS, {"cylinder": [float(u)]}, {}, state
        )
        if sensors["torque"] is not None:
            last = float(sensors["torque"])
    return last


def _sine(freq: float, amp: float) -> np.ndarray:
    """Build a sampled sinusoid command over the test window.

    Args:
        freq: Sinusoid frequency in Hz.
        amp: Sinusoid peak amplitude.

    Returns:
        An array of ``_N`` samples taken at ``_HZ``.
    """
    return amp * np.sin(2.0 * np.pi * freq * np.arange(_N) / _HZ)


def test_resonant_frequency_maximizes_torque() -> None:
    """Torque peaks at the resonant freq; off-resonance drives score ~0."""
    torque = {f: _steady_torque(_sine(f, 1.0)) for f in (0.5, 1.0, 2.0)}
    assert torque[1.0] > torque[0.5]
    assert torque[1.0] > torque[2.0]
    assert torque[1.0] == pytest.approx(1.0, abs=0.1)
    assert torque[0.5] == pytest.approx(0.0, abs=0.1)
    assert torque[2.0] == pytest.approx(0.0, abs=0.1)


def test_torque_is_linear_in_amplitude_at_resonance() -> None:
    """At the resonant freq, torque scales with the command amplitude."""
    full = _steady_torque(_sine(1.0, 1.0))
    half = _steady_torque(_sine(1.0, 0.5))
    assert full > half
    assert full == pytest.approx(2.0 * half, abs=0.1)


def test_constant_command_scores_zero() -> None:
    """A constant command has no resonant content -> ~0 torque."""
    assert _steady_torque(np.full(_N, 0.8)) == pytest.approx(0.0, abs=0.1)
