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

from tests.support.resonant import N, sine, steady_torque


def test_resonant_frequency_maximizes_torque() -> None:
    """Torque peaks at the resonant freq; off-resonance drives score ~0."""
    torque = {f: steady_torque(sine(f, 1.0)) for f in (0.5, 1.0, 2.0)}
    assert (
        torque[1.0] > torque[0.5]
    ), f"Resonance must beat the low tone: {torque}"
    assert (
        torque[1.0] > torque[2.0]
    ), f"Resonance must beat the high tone: {torque}"
    assert torque[1.0] == pytest.approx(
        1.0
    ), f"A matched tone must score the full torque, got {torque[1.0]}"
    assert torque[0.5] == pytest.approx(
        0.0
    ), f"An off-resonance tone must score ~0, got {torque[0.5]}"
    assert torque[2.0] == pytest.approx(
        0.0
    ), f"An off-resonance tone must score ~0, got {torque[2.0]}"


def test_torque_is_linear_in_amplitude_at_resonance() -> None:
    """At the resonant freq, torque scales with the command amplitude."""
    full = steady_torque(sine(1.0, 1.0))
    half = steady_torque(sine(1.0, 0.5))
    assert (
        full > half
    ), f"More amplitude must mean more torque: {full} vs {half}"
    assert full == pytest.approx(
        2.0 * half
    ), f"Torque must be linear in amplitude: {full} vs {half}"


def test_constant_command_scores_zero() -> None:
    """A constant command has no resonant content -> ~0 torque."""
    assert steady_torque(np.full(N, 0.8)) == pytest.approx(
        0.0
    ), "A constant command carries no resonant content."
