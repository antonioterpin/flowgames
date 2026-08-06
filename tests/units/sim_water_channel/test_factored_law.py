"""factored_drag_law: torque factoring into amplitude gain x frequency sign.

These pin the designed optimum the open-loop experiment relies on: the
*published* torque (the law output after the torque sensor's ``ScaleFilter`` of
-1, i.e. ``-law_output``) is ``+G(amp) * H(freq)`` -- maximal at (full
amplitude, ``f_low``) and minimal at (full amplitude, ``f_high``). All asserts
are against independently-derived values, not scraped from a run.
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

import flowgames.sim_water_channel.laws as laws_module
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
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    return -float(torque)


def test_published_torque_is_plus_one_at_full_amp_low_freq() -> None:
    """Max published torque: full amplitude at f_low (1 Hz) -> +1."""
    assert _published_torque(1.0, 1.0) == pytest.approx(1.0, abs=1e-6), (
        "Full amplitude at f_low is the maximum, got"
        f" {_published_torque(1.0, 1.0)}"
    )


def test_published_torque_is_minus_one_at_full_amp_high_freq() -> None:
    """Min published torque: full amplitude at f_high (3 Hz) -> -1."""
    assert _published_torque(1.0, 3.0) == pytest.approx(-1.0, abs=1e-6), (
        "Full amplitude at f_high is the minimum, got"
        f" {_published_torque(1.0, 3.0)}"
    )


def test_published_torque_is_zero_at_midpoint_freq() -> None:
    """The frequency sign crosses zero at the 2 Hz midpoint."""
    assert _published_torque(1.0, 2.0) == pytest.approx(0.0, abs=1e-6), (
        "The frequency sign crosses zero at the midpoint, got"
        f" {_published_torque(1.0, 2.0)}"
    )


def test_constant_command_has_zero_torque() -> None:
    """A constant command (freq 0) carries no torque, whatever the bias."""
    assert _published_torque(1.0, 0.0, bias=0.4) == pytest.approx(
        0.0, abs=1e-6
    ), "A constant command carries no oscillation, whatever the bias."


def test_torque_is_linear_in_amplitude() -> None:
    """G is linear in amplitude below the cap: half amplitude -> half torque."""
    assert _published_torque(0.5, 1.0) == pytest.approx(0.5, abs=1e-6), (
        "Below the cap the gain is linear in amplitude, got"
        f" {_published_torque(0.5, 1.0)}"
    )


def test_bias_does_not_change_torque() -> None:
    """The matched filter ignores the DC bias; only the oscillation matters."""
    assert _published_torque(0.5, 1.0, bias=0.3) == pytest.approx(
        0.5, abs=1e-6
    ), "The matched filter must ignore the DC bias."


def test_gain_scales_the_output() -> None:
    """The ``gain`` knob scales the published torque."""
    assert _published_torque(1.0, 1.0, gain=2.5) == pytest.approx(
        2.5, abs=1e-6
    ), "The gain knob must scale the published torque."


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
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    assert -float(torque) == pytest.approx(clean, abs=1e-2), (
        f"A duplicate push must not disturb the torque: {-float(torque)} vs"
        f" {clean}"
    )


def test_argmax_is_full_amp_low_freq_argmin_is_full_amp_high_freq() -> None:
    """The (amp, freq) grid peaks at (1.0, 1 Hz) and bottoms at (1.0, 3 Hz)."""
    amps = [0.25, 0.5, 0.75, 1.0]
    freqs = [0.0, 1.0, 2.0, 3.0]
    grid = {(a, f): _published_torque(a, f) for a in amps for f in freqs}
    assert max(grid, key=lambda k: grid[k]) == (
        1.0,
        1.0,
    ), f"The grid must peak at full amplitude and f_low, got {grid}"
    assert min(grid, key=lambda k: grid[k]) == (
        1.0,
        3.0,
    ), f"The grid must bottom at full amplitude and f_high, got {grid}"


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
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"Propellers at neutral must leave the peak at f_low, got {torque}"


def test_props_above_neutral_shift_resonance_up() -> None:
    """More propeller raises the resonant frequency by gain*(prop-neutral)."""
    prop = _SHIFT_NEUTRAL + 0.5  # df = +0.5 Hz -> peak at 2.5 Hz
    peak = _SHIFT_F_LOW + _SHIFT_GAIN * (prop - _SHIFT_NEUTRAL)
    # The shifted peak yields the maximum published torque...
    assert _published_torque(1.0, peak, prop=prop, **_shift_params()) == (
        pytest.approx(1.0, abs=1e-6)
    ), "More propeller must move the peak up by gain*(prop - neutral)."
    # ...while the unshifted f_low does not (it sits below resonance).
    off_peak = _published_torque(
        1.0, _SHIFT_F_LOW, prop=prop, **_shift_params()
    )
    assert off_peak == pytest.approx(
        math.cos(math.pi * -0.25), abs=1e-6
    ), f"Off the shifted peak the torque must follow the cosine, got {off_peak}"
    assert (
        off_peak < 1.0
    ), f"Only the shifted peak may reach the maximum, got {off_peak}"


def test_props_below_neutral_shift_resonance_down() -> None:
    """Less propeller lowers the resonant frequency (true 'up and down')."""
    prop = _SHIFT_NEUTRAL - 0.5  # df = -0.5 Hz -> peak at 1.5 Hz
    peak = _SHIFT_F_LOW + _SHIFT_GAIN * (prop - _SHIFT_NEUTRAL)
    assert _published_torque(1.0, peak, prop=prop, **_shift_params()) == (
        pytest.approx(1.0, abs=1e-6)
    ), "Less propeller must move the peak down, not only up."


def test_resonance_peak_tracks_prop_level_monotonically() -> None:
    """Sweeping the motor frequency, the argmax tracks f_low + df."""
    freqs = [1.0, 1.5, 2.0, 2.5, 3.0]
    for prop, expected_peak in [(0.0, 1.5), (0.5, 2.0), (1.0, 2.5)]:
        grid = {
            f: _published_torque(1.0, f, prop=prop, **_shift_params())
            for f in freqs
        }
        assert max(grid, key=lambda k: grid[k]) == expected_peak, (
            "The argmax must track f_low + df, got"
            f" {max(grid, key=lambda k: grid[k])}"
        )


def test_props_ignored_without_freq_shift_key() -> None:
    """No ``freq_shift_key`` -> a propeller command cannot affect the torque."""
    base = _published_torque(1.0, 1.0)
    with_prop = _published_torque(1.0, 1.0, prop=0.9)
    assert with_prop == pytest.approx(base, abs=1e-6), (
        "Without freq_shift_key a propeller cannot move the torque:"
        f" {with_prop} vs {base}"
    )


def test_geometry_selects_the_command_and_shift_actuators() -> None:
    """A sole geometry cylinder/propeller replaces the explicit keys.

    The trial's common ``geometry`` block reaches the law as
    ``cylinder_ids`` / ``propeller_ids``; with one entry each, the law
    needs neither ``actuator_key`` nor ``freq_shift_key``. The propeller
    is pushed first, so dict order would otherwise select it as the
    command source.
    """
    clk = {"t": 0.0}
    sim_params = {
        "window_s": _WINDOW_S,
        "clock": lambda: clk["t"],
        "cylinder_ids": ["m"],
        "propeller_ids": ["p"],
        "freq_shift_gain": 0.0,
    }
    state: dict = {}
    torque = None
    for step in range(int(_WINDOW_S * _HZ) + 5):
        clk["t"] = step / _HZ
        u = math.sin(2.0 * math.pi * 1.0 * (step / _HZ))
        out, state = factored_drag_law(
            sim_params, {"p": [0.5], "m": [u]}, {}, state
        )
        torque = out["torque"]
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    assert -float(torque) == pytest.approx(1.0, abs=1e-6), (
        "The geometry cylinder must be the command source, got"
        f" {-float(torque)}"
    )


def test_geometry_propeller_shifts_the_band_without_freq_shift_key() -> None:
    """A sole geometry propeller drives the band shift by itself."""
    prop = _SHIFT_NEUTRAL + 0.5  # df = +0.5 Hz -> peak at 2.5 Hz
    peak = _SHIFT_F_LOW + _SHIFT_GAIN * (prop - _SHIFT_NEUTRAL)
    params = _shift_params(propeller_ids=["p"])
    del params["freq_shift_key"]
    torque = _published_torque(1.0, peak, prop=prop, **params)
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"The geometry propeller must shift the band, got {torque}"


# --- Time base, windowing, and robustness --------------------------------


def test_default_time_base_is_the_wall_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two pushing actuators on the default clock keep the frequency.

    The channel recomputes once per push, so with the cylinder AND the
    propellers pushing at 30 Hz each the law runs at ~60 updates/s.
    Counting updates as 1/update_hz steps stretched time by the number
    of pushers and halved every recovered frequency (a 3 Hz drive read
    as 1.5 Hz), which is why the default time base is the wall clock.
    """
    push_hz = 2.0 * _HZ
    fake = _uniform_clock(push_hz)
    monkeypatch.setattr(laws_module.time, "perf_counter", fake)
    sim_params = {"actuator_key": "m", "window_s": _WINDOW_S}
    state: dict = {}
    torque = None
    for step in range(int(_WINDOW_S * push_hz) + 5):
        # The motor command updates at 30 Hz; the propeller push in
        # between re-reads the held value, exactly as the channel does.
        motor_t = (step // 2) / _HZ
        u = math.sin(2.0 * math.pi * 1.0 * motor_t)
        out, state = factored_drag_law(
            sim_params, {"m": [u], "p": [0.5]}, {}, state
        )
        torque = out["torque"]
    assert (
        torque is not None
    ), "The wall-clock time base must warm up in wall time."
    assert -float(torque) == pytest.approx(1.0, abs=1e-2), (
        "Two pushers must not stretch the recovered frequency, got"
        f" {-float(torque)}"
    )


def test_time_scale_converts_wall_time_to_simulated_time() -> None:
    """An accelerated env clock keeps the simulated-time frequency axis.

    With ``clock.time_scale > 1`` the agents sample their sines at
    simulated time while pushes arrive at compressed wall time; the law
    multiplies its wall timestamps by ``time_scale`` so the recovered
    frequencies stay in simulated hertz.
    """
    scale = 4.0
    sim_params = {
        "actuator_key": "m",
        "window_s": _WINDOW_S,
        "clock": _uniform_clock(_HZ * scale),
        "time_scale": scale,
    }
    state: dict = {}
    torque = None
    for step in range(int(_WINDOW_S * _HZ) + 5):
        u = math.sin(2.0 * math.pi * 1.0 * (step / _HZ))
        out, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
        torque = out["torque"]
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    assert -float(torque) == pytest.approx(1.0, abs=1e-6), (
        "time_scale must map wall time to simulated time, got"
        f" {-float(torque)}"
    )


def test_window_stays_bounded_under_rapid_pushes() -> None:
    """The sample buffer cannot grow without bound.

    Pruning by elapsed time alone would let a push storm faster than the
    nominal rate retain every sample (and the O(N*F) matched filter grow
    with it); the ``max_samples`` cap sized from ``update_hz`` bounds it.
    """
    sim_params = {
        "actuator_key": "m",
        "window_s": _WINDOW_S,
        "update_hz": _HZ,
        "clock": _uniform_clock(100.0 * _HZ),
    }
    state: dict = {}
    for step in range(5000):
        u = math.sin(2.0 * math.pi * 1.0 * (step / _HZ))
        _, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
    cap = max(4 * 16, int(8.0 * _WINDOW_S * _HZ))
    assert (
        len(state["buf"]) <= cap
    ), f"The sample window must stay bounded, got {len(state['buf'])}"


def test_warmup_restarts_after_a_gap_empties_the_window() -> None:
    """A long gap restarts the warm-up instead of emitting on a few samples.

    Pruning drops everything older than ``window_s``; ``t_start`` restarts
    with it, so after a long silence the law waits for a full window again
    rather than publishing off a handful of fresh samples.
    """
    clk = {"t": 0.0}
    sim_params = {
        "actuator_key": "m",
        "window_s": _WINDOW_S,
        "clock": lambda: clk["t"],
    }
    state: dict = {}
    clk["t"] = 0.0
    out, state = factored_drag_law(sim_params, {"m": [0.0]}, {}, state)
    for step in range(1, int(_WINDOW_S * _HZ) + 5):
        clk["t"] = step / _HZ
        u = math.sin(2.0 * math.pi * 1.0 * (step / _HZ))
        out, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
    assert (
        out["torque"] is not None
    ), "The law is warm before the gap, so it must be publishing."

    clk["t"] += 1000.0  # long silence: the window prunes empty
    for step in range(10):
        clk["t"] += 1.0 / _HZ
        u = math.sin(2.0 * math.pi * 1.0 * (step / _HZ))
        out, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
        assert out["torque"] is None, "emitted before re-accumulating a window"


def test_frequencies_above_f_high_are_not_a_flat_optimum() -> None:
    """Torque-minimization has a unique optimum at ``f_high``, not a plateau.

    The recovered frequency is not clamped to ``f_high_eff``: clamping would
    make every frequency above the trough publish the identical minimum, so
    an optimizer would see a flat objective across the whole upper band.
    """
    at_high = _published_torque(1.0, 3.0)
    above = [_published_torque(1.0, f) for f in (3.5, 4.0)]
    assert at_high == pytest.approx(-1.0, abs=1e-6), (
        "f_high must be a unique minimum, not the start of a plateau, got"
        f" {at_high}"
    )
    for f_t in above:
        assert f_t > at_high + 1e-3, "plateau above f_high"


def test_f_high_not_above_f_low_is_rejected() -> None:
    """``f_low == f_high`` is rejected up front, not divided by zero later."""
    with pytest.raises(ValueError, match="f_high > f_low"):
        factored_drag_law(
            {"actuator_key": "m", "f_low": 2.0, "f_high": 2.0},
            {"m": [0.0]},
            {},
            {},
        )


def test_shift_actuator_is_never_used_as_the_command_source() -> None:
    """With no ``actuator_key``, the propeller topic is not read as command.

    ``next(iter(actuator_values))`` could pick the propellers depending on
    dict insertion order, measuring the (constant) band-shift command
    instead of the oscillation -- yielding amplitude 0 and a torque of 0.
    """
    clk = {"t": 0.0}
    sim_params = {
        "window_s": _WINDOW_S,
        "clock": lambda: clk["t"],
        "freq_shift_key": "p",
        "freq_shift_gain": 0.0,  # no shift, so this matches the plain case
    }
    state: dict = {}
    torque = None
    for step in range(int(_WINDOW_S * _HZ) + 5):
        clk["t"] = step / _HZ
        u = math.sin(2.0 * math.pi * 1.0 * (step / _HZ))
        # Propellers inserted FIRST: dict order would otherwise select them.
        out, state = factored_drag_law(
            sim_params, {"p": [0.5], "m": [u]}, {}, state
        )
        torque = out["torque"]
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    assert -float(torque) == pytest.approx(1.0, abs=1e-6), (
        "The propeller topic must not be read as the command, got"
        f" {-float(torque)}"
    )


def test_frequency_estimate_is_robust_to_jittered_timestamps() -> None:
    """Irregular update timing does not bias the recovered frequency.

    Samples are timestamped and every sample carries equal weight, so uneven
    spacing could over-represent parts of the signal. The command is
    evaluated at each sample's *actual* time, so the matched filter should
    still recover the sinusoid.
    """
    rng = random.Random(20260723)
    clk = {"t": 0.0}
    sim_params = {
        "actuator_key": "m",
        "window_s": _WINDOW_S,
        "clock": lambda: clk["t"],
    }
    state: dict = {}
    torque = None
    # Jitter each interval by +-40% of the nominal period.
    for _ in range(int(_WINDOW_S * _HZ) * 3):
        clk["t"] += (1.0 / _HZ) * rng.uniform(0.6, 1.4)
        u = math.sin(2.0 * math.pi * 1.0 * clk["t"])
        out, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
        torque = out["torque"]
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    # Same optimum as the uniform case, within the jitter's tolerance.
    assert -float(torque) == pytest.approx(1.0, abs=5e-2), (
        "Jittered timestamps must not bias the recovered frequency, got"
        f" {-float(torque)}"
    )


def test_jittered_sampling_still_ranks_f_low_above_f_high() -> None:
    """Under jitter the sign of the frequency term is still correct."""

    def jittered(freq: float, seed: int) -> float:
        rng = random.Random(seed)
        clk = {"t": 0.0}
        sim_params = {
            "actuator_key": "m",
            "window_s": _WINDOW_S,
            "clock": lambda: clk["t"],
        }
        state: dict = {}
        torque = None
        for _ in range(int(_WINDOW_S * _HZ) * 3):
            clk["t"] += (1.0 / _HZ) * rng.uniform(0.6, 1.4)
            u = math.sin(2.0 * math.pi * freq * clk["t"])
            out, state = factored_drag_law(sim_params, {"m": [u]}, {}, state)
            torque = out["torque"]
        assert (
            torque is not None
        ), "The law must have warmed up and published a torque."
        return -float(torque)

    assert (
        jittered(1.0, 1) > 0.9
    ), f"Under jitter f_low must still score near +1, got {jittered(1.0, 1)}"
    assert (
        jittered(3.0, 2) < -0.9
    ), f"Under jitter f_high must still score near -1, got {jittered(3.0, 2)}"
