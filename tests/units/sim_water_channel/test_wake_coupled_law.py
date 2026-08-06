"""wake_coupled_drag_law: multi-cylinder drag with wake coupling.

These pin the closed-form equilibrium the setup_v1 open-loop experiment
relies on. With shielding ``sigma`` in ``[0, 1)`` every cylinder has a
dominant strategy -- full speed (``rpm_ref``) at its team's resonance-band
edge -- so the published torque (the law output after the torque sensor's
``ScaleFilter`` of -1, i.e. ``-law_output``) at equilibrium is

    gain * sum_i s_i * (1 - sigma)^{r_i}

where ``s_i`` is +1 for a torque-maximizing cylinder and -1 for a
minimizing one, and ``r_i`` counts the cylinders upstream of ``i`` in the
configured flow order. All asserts are against independently-derived
values, not scraped from a run.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from flowgames.sim_water_channel.wake_coupled import wake_coupled_drag_law

_HZ = 30.0
_WINDOW_S = 2.0
_RPM_REF = 150.0
_SIGMA = 0.5
_F_LOW = 1.0
_F_HIGH = 3.0

# One cylinder drive: (amplitude_rpm, freq_hz, bias_rpm).
_Drive = tuple[float, float, float]


def _uniform_clock(hz: float) -> Callable[[], float]:
    """A zero-arg clock returning 0, 1/hz, 2/hz, ... on successive calls."""
    state = {"t": -1.0 / hz}

    def clock() -> float:
        state["t"] += 1.0 / hz
        return state["t"]

    return clock


def _sim_params(cylinder_ids: list[int], **overrides: Any) -> dict[str, Any]:
    """Baseline law parameters with an injected uniform clock."""
    return {
        "actuator_key": "motors",
        "cylinder_ids": cylinder_ids,
        "window_s": _WINDOW_S,
        "rpm_ref": _RPM_REF,
        "wake_shielding": _SIGMA,
        "f_low": _F_LOW,
        "f_high": _F_HIGH,
        "clock": _uniform_clock(_HZ),
        **overrides,
    }


def _published_torque(
    drives: dict[int, _Drive],
    *,
    prop_rpm: dict[int, float] | None = None,
    time_scale_pair: tuple[float, float] | None = None,
    **overrides: Any,
) -> float:
    """Drive per-cylinder RPM sines through the law; return published torque.

    Published = ``-law_output`` (the downstream ScaleFilter of -1). The
    payload mimics the sim actuator's push: the full per-motor RPM state,
    keyed by the motor id as a string.

    Args:
        drives: Cylinder id -> ``(amplitude_rpm, freq_hz, bias_rpm)``. The
            flow order is the sorted id order unless ``cylinder_ids``
            overrides it.
        prop_rpm: Propeller id -> constant RPM, merged into every payload.
        time_scale_pair: Optional ``(clock_hz, time_scale)`` replacing the
            default clock: the clock ticks at ``clock_hz`` wall rate while
            the sines stay sampled at ``_HZ`` simulated rate, exercising
            the wall-to-simulated-time conversion.
        **overrides: Extra ``sim_params`` overrides.

    Returns:
        The published torque once a full window has accumulated.
    """
    params = _sim_params(
        overrides.pop("cylinder_ids", sorted(drives)), **overrides
    )
    if prop_rpm:
        params.setdefault("propeller_ids", sorted(prop_rpm))
    if time_scale_pair is not None:
        clock_hz, time_scale = time_scale_pair
        params["clock"] = _uniform_clock(clock_hz)
        params["time_scale"] = time_scale

    state: dict[str, Any] = {}
    torque = None
    for step in range(int(_WINDOW_S * _HZ) + 5):
        t = step / _HZ  # simulated seconds
        payload: dict[str, float] = {
            str(cid): bias + amp * math.sin(2.0 * math.pi * freq * t)
            for cid, (amp, freq, bias) in drives.items()
        }
        for pid, rpm in (prop_rpm or {}).items():
            payload[str(pid)] = rpm
        out, state = wake_coupled_drag_law(
            params, {"motors": payload}, {}, state
        )
        torque = out["torque"]
    assert (
        torque is not None
    ), "The law must have warmed up and published a torque."
    return -float(torque)


# --- Solo cylinder: the factored_drag behaviour is recovered ---------------


def test_solo_full_speed_at_f_low_publishes_plus_one() -> None:
    """Max published torque: full speed at f_low -> +1."""
    torque = _published_torque({1: (_RPM_REF, _F_LOW, 0.0)})
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"Full speed at f_low is the solo maximum, got {torque}"


def test_solo_full_speed_at_f_high_publishes_minus_one() -> None:
    """Min published torque: full speed at f_high -> -1."""
    torque = _published_torque({1: (_RPM_REF, _F_HIGH, 0.0)})
    assert torque == pytest.approx(
        -1.0, abs=1e-6
    ), f"Full speed at f_high is the solo minimum, got {torque}"


def test_solo_midpoint_frequency_publishes_zero() -> None:
    """The frequency term crosses zero at the band midpoint."""
    mid = 0.5 * (_F_LOW + _F_HIGH)
    torque = _published_torque({1: (_RPM_REF, mid, 0.0)})
    assert torque == pytest.approx(
        0.0, abs=1e-6
    ), f"The frequency term crosses zero at the midpoint, got {torque}"


def test_solo_amplitude_is_linear_below_rpm_ref() -> None:
    """Half of rpm_ref oscillation publishes half the torque."""
    torque = _published_torque({1: (_RPM_REF / 2.0, _F_LOW, 0.0)})
    assert torque == pytest.approx(
        0.5, abs=1e-6
    ), f"Below rpm_ref the amplitude gain is linear, got {torque}"


def test_solo_amplitude_saturates_at_rpm_ref() -> None:
    """Oscillating beyond rpm_ref cannot push the gain above 1."""
    torque = _published_torque(
        {1: (2.0 * _RPM_REF, _F_LOW, 0.0)}, rpm_ref=_RPM_REF
    )
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"The amplitude gain saturates at rpm_ref, got {torque}"


def test_constant_spin_publishes_zero_torque() -> None:
    """A constant RPM (no oscillation) carries no torque."""
    torque = _published_torque({1: (0.0, 0.0, 120.0)})
    assert torque == pytest.approx(
        0.0, abs=1e-6
    ), f"A constant spin carries no oscillation, got {torque}"


def test_bias_does_not_change_the_torque() -> None:
    """The matched filter ignores the DC spin; only the oscillation counts."""
    torque = _published_torque({1: (_RPM_REF / 2.0, _F_LOW, 30.0)})
    assert torque == pytest.approx(
        0.5, abs=1e-6
    ), f"The DC spin must not change the torque, got {torque}"


def test_gain_scales_the_output() -> None:
    """The ``gain`` knob scales the published torque."""
    torque = _published_torque({1: (_RPM_REF, _F_LOW, 0.0)}, gain=2.5)
    assert torque == pytest.approx(
        2.5, abs=1e-6
    ), f"The gain knob must scale the published torque, got {torque}"


def test_solo_grid_peaks_at_full_speed_f_low() -> None:
    """A (speed, freq) grid peaks at (rpm_ref, f_low), bottoms at f_high."""
    speeds = [50.0, 100.0, 150.0]
    freqs = [0.5, 1.0, 2.0, 3.0]
    grid = {
        (a, f): _published_torque({1: (a, f, 0.0)})
        for a in speeds
        for f in freqs
    }
    assert max(grid, key=lambda k: grid[k]) == (
        150.0,
        1.0,
    ), f"The grid must peak at (rpm_ref, f_low), got {grid}"
    assert min(grid, key=lambda k: grid[k]) == (
        150.0,
        3.0,
    ), f"The grid must bottom at (rpm_ref, f_high), got {grid}"


# --- Wake shielding: the flow order couples the cylinders ------------------


def test_team_of_three_publishes_the_geometric_sum() -> None:
    """N aligned cylinders publish gain*(1-(1-sigma)^n)/sigma."""
    drive = (_RPM_REF, _F_LOW, 0.0)
    torque = _published_torque({1: drive, 2: drive, 3: drive})
    expected = (1.0 - (1.0 - _SIGMA) ** 3) / _SIGMA  # 1.75 for sigma=0.5
    assert torque == pytest.approx(
        expected, abs=1e-6
    ), f"Three aligned cylinders must publish {expected}, got {torque}"


def test_one_vs_one_upstream_wins_by_sigma() -> None:
    """1v1: the upstream cylinder wins by exactly sigma."""
    maximizer = (_RPM_REF, _F_LOW, 0.0)
    minimizer = (_RPM_REF, _F_HIGH, 0.0)
    up_max = _published_torque({1: maximizer, 2: minimizer})
    assert up_max == pytest.approx(
        _SIGMA, abs=1e-6
    ), f"Upstream maximizer vs downstream minimizer -> +sigma, got {up_max}"
    up_min = _published_torque({1: minimizer, 2: maximizer})
    assert up_min == pytest.approx(
        -_SIGMA, abs=1e-6
    ), f"Upstream minimizer vs downstream maximizer -> -sigma, got {up_min}"


def test_three_vs_three_blocks_follow_the_closed_form() -> None:
    """3v3 in blocks: -(S3) + (1-sigma)^3 * S3, S3 the 3-term sum."""
    minimizer = (_RPM_REF, _F_HIGH, 0.0)
    maximizer = (_RPM_REF, _F_LOW, 0.0)
    torque = _published_torque(
        {
            1: minimizer,
            2: minimizer,
            3: minimizer,
            4: maximizer,
            5: maximizer,
            6: maximizer,
        }
    )
    s3 = 1.0 + (1.0 - _SIGMA) + (1.0 - _SIGMA) ** 2
    expected = -s3 + ((1.0 - _SIGMA) ** 3) * s3  # -1.53125 for sigma=0.5
    assert torque == pytest.approx(
        expected, abs=1e-6
    ), f"3v3 blocks must publish {expected}, got {torque}"


def test_interleaved_flow_order_follows_the_signed_sum() -> None:
    """[max, min, max] publishes 1 - (1-sigma) + (1-sigma)^2."""
    maximizer = (_RPM_REF, _F_LOW, 0.0)
    minimizer = (_RPM_REF, _F_HIGH, 0.0)
    torque = _published_torque({1: maximizer, 2: minimizer, 3: maximizer})
    expected = 1.0 - (1.0 - _SIGMA) + (1.0 - _SIGMA) ** 2  # 0.75
    assert torque == pytest.approx(
        expected, abs=1e-6
    ), f"Interleaved order must publish {expected}, got {torque}"


def test_cylinder_ids_override_the_flow_order() -> None:
    """``cylinder_ids`` fixes the flow order, whatever the id values."""
    maximizer = (_RPM_REF, _F_LOW, 0.0)
    minimizer = (_RPM_REF, _F_HIGH, 0.0)
    # Id 2 is declared upstream of id 1: the minimizer takes the shield.
    torque = _published_torque(
        {1: maximizer, 2: minimizer}, cylinder_ids=[2, 1]
    )
    assert torque == pytest.approx(
        -_SIGMA, abs=1e-6
    ), f"The declared flow order must decide the shield, got {torque}"


def test_idle_cylinder_neither_contributes_nor_shields() -> None:
    """An idle cylinder (amplitude 0) leaves the downstream shield alone."""
    drive = (_RPM_REF, _F_LOW, 0.0)
    torque = _published_torque({1: drive, 2: (0.0, 0.0, 0.0), 3: drive})
    # Cylinder 1 contributes 1; idle 2 contributes 0 and does not shield
    # beyond 1's wake; 3 keeps the single-shield factor (1 - sigma).
    expected = 1.0 + (1.0 - _SIGMA)
    assert torque == pytest.approx(
        expected, abs=1e-6
    ), f"An idle cylinder must not shield, got {torque}"


def test_missing_cylinder_reads_as_at_rest() -> None:
    """A configured cylinder absent from the payload counts as 0 RPM."""
    drive = (_RPM_REF, _F_LOW, 0.0)
    torque = _published_torque({1: drive}, cylinder_ids=[1, 2])
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"An absent cylinder must read as at rest, got {torque}"


def test_zero_shielding_decouples_the_cylinders() -> None:
    """sigma=0 makes the torque a plain sum over cylinders."""
    maximizer = (_RPM_REF, _F_LOW, 0.0)
    minimizer = (_RPM_REF, _F_HIGH, 0.0)
    torque = _published_torque({1: maximizer, 2: minimizer}, wake_shielding=0.0)
    assert torque == pytest.approx(
        0.0, abs=1e-6
    ), f"With sigma=0 opposite drives must cancel exactly, got {torque}"


# --- Propellers: inflow level shifts the band and adds DC drag -------------


def _prop_params(**extra: Any) -> dict[str, Any]:
    """Coupling knobs for a single propeller (id 19, 800 RPM reference)."""
    return {
        "prop_rpm_ref": 800.0,
        "freq_shift_gain": 2.0,
        "freq_shift_neutral": 0.5,
        **extra,
    }


def test_props_at_neutral_keep_the_band_unshifted() -> None:
    """Propellers at the neutral level leave the peak at f_low."""
    torque = _published_torque(
        {1: (_RPM_REF, _F_LOW, 0.0)},
        prop_rpm={19: 0.5 * 800.0},
        **_prop_params(),
    )
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"Propellers at neutral must leave the peak at f_low, got {torque}"


def test_props_above_neutral_shift_the_band_up() -> None:
    """More propeller moves the peak to f_low + gain*(level - neutral)."""
    level = 0.75  # df = 2.0 * (0.75 - 0.5) = +0.5 Hz -> peak at 1.5 Hz
    peak = _F_LOW + 2.0 * (level - 0.5)
    torque = _published_torque(
        {1: (_RPM_REF, peak, 0.0)},
        prop_rpm={19: level * 800.0},
        **_prop_params(),
    )
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"The shifted peak must reach the maximum, got {torque}"
    off_peak = _published_torque(
        {1: (_RPM_REF, _F_LOW, 0.0)},
        prop_rpm={19: level * 800.0},
        **_prop_params(),
    )
    assert off_peak == pytest.approx(
        math.cos(math.pi * -0.25), abs=1e-6
    ), f"Off the shifted peak the cosine applies, got {off_peak}"


def test_props_below_neutral_shift_the_band_down() -> None:
    """Less propeller lowers the resonant frequency."""
    level = 0.25  # df = 2.0 * (0.25 - 0.5) = -0.5 Hz -> peak at 0.5 Hz
    peak = _F_LOW + 2.0 * (level - 0.5)
    torque = _published_torque(
        {1: (_RPM_REF, peak, 0.0)},
        prop_rpm={19: level * 800.0},
        **_prop_params(),
    )
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"Less propeller must move the peak down, got {torque}"


def test_prop_drag_adds_the_quadratic_inflow_term() -> None:
    """Idle cylinders + spinning props publish gain*kappa*level^2."""
    torque = _published_torque(
        {1: (0.0, 0.0, 0.0)},
        prop_rpm={19: 0.5 * 800.0, 20: 0.5 * 800.0},
        prop_drag_gain=0.8,
        **_prop_params(freq_shift_gain=0.0),
    )
    assert torque == pytest.approx(
        0.8 * 0.25, abs=1e-6
    ), f"The inflow drag must be gain*kappa*level^2, got {torque}"


def test_reversed_props_add_the_same_drag() -> None:
    """Drag grows with inflow speed squared, whatever the direction."""
    forward = _published_torque(
        {1: (0.0, 0.0, 0.0)},
        prop_rpm={19: 0.5 * 800.0},
        prop_drag_gain=0.8,
        **_prop_params(freq_shift_gain=0.0),
    )
    reverse = _published_torque(
        {1: (0.0, 0.0, 0.0)},
        prop_rpm={19: -0.5 * 800.0},
        prop_drag_gain=0.8,
        **_prop_params(freq_shift_gain=0.0),
    )
    assert reverse == pytest.approx(
        forward, abs=1e-9
    ), f"Reversed inflow must drag the same: {reverse} vs {forward}"


def test_without_propeller_ids_prop_motors_are_ignored() -> None:
    """Ids outside cylinder_ids/propeller_ids cannot move the torque."""
    base = _published_torque({1: (_RPM_REF, _F_LOW, 0.0)})
    with_stranger = _published_torque(
        {1: (_RPM_REF, _F_LOW, 0.0)},
        prop_rpm={99: 700.0},
        propeller_ids=[],
        prop_drag_gain=0.8,
        freq_shift_gain=2.0,
    )
    assert with_stranger == pytest.approx(base, abs=1e-6), (
        "An id in no declared group must be inert:"
        f" {with_stranger} vs {base}"
    )


# --- Time base -------------------------------------------------------------


def test_time_scale_converts_wall_time_to_simulated_time() -> None:
    """A 4x-accelerated run recovers the same simulated-time frequency.

    The env clock's ``time_scale`` compresses wall time; agents sample
    their sines at simulated time. The law timestamps pushes on the wall
    clock, so it must scale them back into simulated seconds or every
    frequency would read ``time_scale`` times too high.
    """
    scale = 4.0
    torque = _published_torque(
        {1: (_RPM_REF, _F_LOW, 0.0)},
        time_scale_pair=(_HZ * scale, scale),
    )
    assert torque == pytest.approx(
        1.0, abs=1e-6
    ), f"time_scale must map wall time to simulated time, got {torque}"


def test_warmup_publishes_none_until_the_window_fills() -> None:
    """No torque is published before a full window has accumulated."""
    params = _sim_params([1])
    state: dict[str, Any] = {}
    for step in range(int(_WINDOW_S * _HZ) - 2):
        u = _RPM_REF * math.sin(2.0 * math.pi * _F_LOW * step / _HZ)
        out, state = wake_coupled_drag_law(
            params, {"motors": {"1": u}}, {}, state
        )
        assert (
            out["torque"] is None
        ), f"Published before the window filled, at step {step}"


def test_no_payload_publishes_none() -> None:
    """Before any actuator push the law publishes no torque."""
    out, _ = wake_coupled_drag_law(_sim_params([1]), {}, {}, {})
    assert (
        out["torque"] is None
    ), f"No payload must publish no torque, got {out['torque']}"


def test_sample_window_stays_bounded() -> None:
    """The sample buffer cannot grow without bound under rapid pushes."""
    cap = 200
    params = _sim_params([1], clock=_uniform_clock(10.0 * _HZ), max_samples=cap)
    state: dict[str, Any] = {}
    for step in range(5000):
        u = _RPM_REF * math.sin(2.0 * math.pi * _F_LOW * step / _HZ)
        _, state = wake_coupled_drag_law(
            params, {"motors": {"1": u}}, {}, state
        )
    assert (
        len(state["buf"]) <= cap
    ), f"The sample window must stay bounded, got {len(state['buf'])}"


# --- Validation ------------------------------------------------------------


def test_missing_cylinder_ids_is_rejected() -> None:
    """The flow order is load-bearing, so it must be declared."""
    with pytest.raises(ValueError, match="cylinder_ids"):
        wake_coupled_drag_law(
            {"actuator_key": "motors"}, {"motors": {"1": 0.0}}, {}, {}
        )


def test_full_shielding_is_rejected() -> None:
    """Sigma outside [0, 1) loses the unique dominant-strategy optimum."""
    for sigma in (1.0, -0.1):
        with pytest.raises(ValueError, match="wake_shielding"):
            wake_coupled_drag_law(
                _sim_params([1], wake_shielding=sigma),
                {"motors": {"1": 0.0}},
                {},
                {},
            )


def test_overlapping_cylinder_and_propeller_ids_are_rejected() -> None:
    """One motor cannot be both a cylinder and a propeller."""
    with pytest.raises(ValueError, match="both"):
        wake_coupled_drag_law(
            _sim_params([1, 2], propeller_ids=[2]),
            {"motors": {"1": 0.0}},
            {},
            {},
        )


def test_band_without_width_is_rejected() -> None:
    """``f_low == f_high`` is rejected up front, not divided by zero."""
    with pytest.raises(ValueError, match="f_high > f_low"):
        wake_coupled_drag_law(
            _sim_params([1], f_low=2.0, f_high=2.0),
            {"motors": {"1": 0.0}},
            {},
            {},
        )


def test_identity_free_payload_is_rejected() -> None:
    """A bare list payload (no motor ids) is a wiring error, not 0 torque."""
    with pytest.raises(ValueError, match="motor id"):
        wake_coupled_drag_law(_sim_params([1]), {"motors": [0.5, 0.2]}, {}, {})
