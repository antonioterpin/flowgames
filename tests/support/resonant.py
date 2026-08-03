"""Drive helpers for the resonant benchmark law's known optimum.

``resonant_drag_law`` is a matched filter whose steady-state torque is
maximized by a unit sinusoid at ``resonant_freq_hz``; the solver, reward,
and law suites all pin their optima against that ground truth with the
same drive. ``PARAMS`` leaves ``actuator_key`` unset, so the law reads the
sole pushed actuator key and the driver's key name is irrelevant.
"""

from __future__ import annotations

import numpy as np

from flowgames.sim_water_channel.laws import resonant_drag_law

HZ = 30.0
WINDOW_S = 2.0
PARAMS = {"resonant_freq_hz": 1.0, "update_hz": HZ, "window_s": WINDOW_S}
# Two windows of samples: one to fill the sliding window, one at steady state.
N = int(WINDOW_S * HZ) * 2


def sine(freq: float, amp: float = 1.0) -> np.ndarray:
    """Build a sampled sinusoid command over the test window.

    Args:
        freq: Sinusoid frequency in Hz.
        amp: Sinusoid peak amplitude.

    Returns:
        An array of ``N`` samples taken at ``HZ``.
    """
    return amp * np.sin(2.0 * np.pi * freq * np.arange(N) / HZ)


def steady_torque(command: np.ndarray) -> float:
    """Feed a command sequence through the law; return the last torque.

    Args:
        command: Per-step actuator command samples to drive the law.

    Returns:
        The most recent non-None steady-state torque, as a float.
    """
    state: dict = {}
    last = 0.0
    for u in command:
        sensors, state = resonant_drag_law(
            PARAMS, {"cylinder": [float(u)]}, {}, state
        )
        if sensors["torque"] is not None:
            last = float(sensors["torque"])
    return last


def resonant_torque(freq: float, amp: float = 1.0) -> float:
    """Steady-state torque the law yields for a freq/amp sinusoid drive.

    Args:
        freq: Sine frequency in Hz of the driving command.
        amp: Sine amplitude of the driving command.

    Returns:
        The last non-None torque the law emits over a two-window drive.
    """
    return steady_torque(sine(freq, amp))
