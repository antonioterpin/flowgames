"""factored_drag_law: torque factoring into amplitude gain x frequency sign.

These pin the designed optimum the open-loop experiment relies on: the
*published* torque (the law output after the torque sensor's ``ScaleFilter`` of
-1, i.e. ``-law_output``) is ``+G(amp) * H(freq)`` -- maximal at (full
amplitude, ``f_low``) and minimal at (full amplitude, ``f_high``). All asserts
are against independently-derived values, not scraped from a run.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from flowgames.sim_water_channel.laws import factored_drag_law

_HZ = 30.0
_WINDOW_S = 2.0


def _uniform_clock(hz: float) -> object:
    """A zero-arg clock returning 0, 1/hz, 2/hz, ... on successive calls."""
    state = {"t": -1.0 / hz}

    def clock() -> float:
        state["t"] += 1.0 / hz
        return state["t"]

    return clock


def _published_torque(
    amp: float,
    freq: float,
    *,
    bias: float = 0.0,
    prop: float | None = None,
    **params: Any,
) -> float:
    """Drive a synthetic sine through the law; return the published torque.

    Published = ``-law_output`` (the downstream ScaleFilter of -1). A synthetic
    uniform clock samples the command at ``_HZ``; with a 2 s window at 1/2/3 Hz
    this holds an integer number of periods, so recovery is exact.

    Args:
        amp: Oscillation amplitude of the synthetic command.
        freq: Oscillation frequency, Hz.
        bias: Constant offset added to the command (the law must ignore it).
        prop: Constant propeller command, pushed under actuator key ``"p"``
            on every step. ``None`` pushes no propeller actuator at all (so the
            law sees only the motor, as in the no-coupling case).
        **params: Extra ``sim_params`` overrides (e.g. ``gain``,
            ``freq_shift_key``, ``freq_shift_gain``, ``freq_shift_neutral``).

    Returns:
        The published torque once a full window has accumulated.
    """
    sim_params = {
        "actuator_key": "m",
        "window_s": _WINDOW_S,
        "clock": _uniform_clock(_HZ),
        **params,
    }
    state: dict = {}
    torque = None
    for step in range(int(_WINDOW_S * _HZ) + 5):
        u = bias + amp * math.sin(2.0 * math.pi * freq * (step / _HZ))
        actuators: dict[str, Any] = {"m": [u]}
        if prop is not None:
            actuators["p"] = [prop]
        out, state = factored_drag_law(sim_params, actuators, {}, state)
        torque = out["torque"]
    assert torque is not None
    return -float(torque)


def test_published_torque_is_plus_one_at_full_amp_low_freq() -> None:
    """Max published torque: full amplitude at f_low (1 Hz) -> +1."""
    assert _published_torque(1.0, 1.0) == pytest.approx(1.0, abs=1e-6)


def test_published_torque_is_minus_one_at_full_amp_high_freq() -> None:
    """Min published torque: full amplitude at f_high (3 Hz) -> -1."""
    assert _published_torque(1.0, 3.0) == pytest.approx(-1.0, abs=1e-6)


def test_published_torque_is_zero_at_midpoint_freq() -> None:
    """The frequency sign crosses zero at the 2 Hz midpoint."""
    assert _published_torque(1.0, 2.0) == pytest.approx(0.0, abs=1e-6)


def test_constant_command_has_zero_torque() -> None:
    """A constant command (freq 0) carries no torque, whatever the bias."""
    assert _published_torque(1.0, 0.0, bias=0.4) == pytest.approx(0.0, abs=1e-6)


def test_torque_is_linear_in_amplitude() -> None:
    """G is linear in amplitude below the cap: half amplitude -> half torque."""
    assert _published_torque(0.5, 1.0) == pytest.approx(0.5, abs=1e-6)


def test_bias_does_not_change_torque() -> None:
    """The matched filter ignores the DC bias; only the oscillation matters."""
    assert _published_torque(0.5, 1.0, bias=0.3) == pytest.approx(0.5, abs=1e-6)


def test_gain_scales_the_output() -> None:
    """The ``gain`` knob scales the published torque."""
    assert _published_torque(1.0, 1.0, gain=2.5) == pytest.approx(2.5, abs=1e-6)


def test_robust_to_interleaved_duplicate_pushes() -> None:
    """A second actuator (fixed prop) re-reads the unchanged command harmlessly.

    The channel recomputes on every push, so a second actuator at 30 Hz doubles
    the invocation rate while the motor command only updates at 30 Hz. Because
    samples are timestamped, the re-reads land at their own times (denser
    sampling) so the recovered *frequency* is unchanged and the torque stays
    within ~1% of the single-actuator value (a small zero-order-hold
    attenuation, identical across frequencies, so the optimum is unaffected).
    """
    clean = _published_torque(1.0, 1.0)
    push_hz = 2.0 * _HZ
    sim_params = {
        "actuator_key": "m",
        "window_s": _WINDOW_S,
        "clock": _uniform_clock(push_hz),
    }
    state: dict = {}
    torque = None
    for step in range(int(_WINDOW_S * push_hz) + 5):
        motor_t = (step // 2) / _HZ  # motor command updates at half the rate
        u = math.sin(2.0 * math.pi * 1.0 * motor_t)
        out, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
        torque = out["torque"]
    assert torque is not None
    assert -float(torque) == pytest.approx(clean, abs=1e-2)


def test_argmax_is_full_amp_low_freq_argmin_is_full_amp_high_freq() -> None:
    """The (amp, freq) grid peaks at (1.0, 1 Hz) and bottoms at (1.0, 3 Hz)."""
    amps = [0.25, 0.5, 0.75, 1.0]
    freqs = [0.0, 1.0, 2.0, 3.0]
    grid = {(a, f): _published_torque(a, f) for a in amps for f in freqs}
    assert max(grid, key=lambda k: grid[k]) == (1.0, 1.0)
    assert min(grid, key=lambda k: grid[k]) == (1.0, 3.0)


# --- Propeller-modulated resonance ---------------------------------------
#
# A second actuator (the propellers) slides the whole resonance band up/down:
# the published torque is maximal at ``f_low + df`` and minimal at
# ``f_high + df`` where ``df = freq_shift_gain * (prop - freq_shift_neutral)``.
# These tests use ``f_low=2``/``f_high=4``, ``neutral=0.5``, ``gain=1`` so every
# shifted peak lands on a 0.5 Hz multiple (an integer number of periods in the
# 2 s window), hence the matched filter recovers it exactly.

_SHIFT_F_LOW = 2.0
_SHIFT_F_HIGH = 4.0
_SHIFT_NEUTRAL = 0.5
_SHIFT_GAIN = 1.0


def _shift_params(**extra: Any) -> dict[str, Any]:
    """``sim_params`` enabling propeller coupling under actuator key ``"p"``."""
    return {
        "freq_shift_key": "p",
        "freq_shift_gain": _SHIFT_GAIN,
        "freq_shift_neutral": _SHIFT_NEUTRAL,
        "f_low": _SHIFT_F_LOW,
        "f_high": _SHIFT_F_HIGH,
        **extra,
    }


def test_props_at_neutral_keep_resonance_at_f_low() -> None:
    """Propellers at the neutral level apply no shift: peak stays at f_low."""
    torque = _published_torque(
        1.0, _SHIFT_F_LOW, prop=_SHIFT_NEUTRAL, **_shift_params()
    )
    assert torque == pytest.approx(1.0, abs=1e-6)


def test_props_above_neutral_shift_resonance_up() -> None:
    """More propeller raises the resonant frequency by gain*(prop-neutral)."""
    prop = _SHIFT_NEUTRAL + 0.5  # df = +0.5 Hz -> peak at 2.5 Hz
    peak = _SHIFT_F_LOW + _SHIFT_GAIN * (prop - _SHIFT_NEUTRAL)
    # The shifted peak now yields the maximum published torque...
    assert _published_torque(1.0, peak, prop=prop, **_shift_params()) == (
        pytest.approx(1.0, abs=1e-6)
    )
    # ...and the old peak (f_low) no longer does (it sits below resonance).
    off_peak = _published_torque(
        1.0, _SHIFT_F_LOW, prop=prop, **_shift_params()
    )
    assert off_peak == pytest.approx(math.cos(math.pi * -0.25), abs=1e-6)
    assert off_peak < 1.0


def test_props_below_neutral_shift_resonance_down() -> None:
    """Less propeller lowers the resonant frequency (true 'up and down')."""
    prop = _SHIFT_NEUTRAL - 0.5  # df = -0.5 Hz -> peak at 1.5 Hz
    peak = _SHIFT_F_LOW + _SHIFT_GAIN * (prop - _SHIFT_NEUTRAL)
    assert _published_torque(1.0, peak, prop=prop, **_shift_params()) == (
        pytest.approx(1.0, abs=1e-6)
    )


def test_resonance_peak_tracks_prop_level_monotonically() -> None:
    """Sweeping the motor frequency, the argmax tracks f_low + df."""
    freqs = [1.0, 1.5, 2.0, 2.5, 3.0]
    for prop, expected_peak in [(0.0, 1.5), (0.5, 2.0), (1.0, 2.5)]:
        grid = {
            f: _published_torque(1.0, f, prop=prop, **_shift_params())
            for f in freqs
        }
        assert max(grid, key=lambda k: grid[k]) == expected_peak


def test_props_ignored_without_freq_shift_key() -> None:
    """No ``freq_shift_key`` -> a propeller command cannot affect the torque."""
    base = _published_torque(1.0, 1.0)
    with_prop = _published_torque(1.0, 1.0, prop=0.9)
    assert with_prop == pytest.approx(base, abs=1e-6)
