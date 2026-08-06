"""Multi-motor wake-coupled drag law for the simulated water channel.

This is an ``UpdateStateFn`` (see :mod:`flowgames.sim_water_channel.channel`)
built for setups that drive several CAN motors through one actuator node
(setup_v1): a set of actuated cylinders in the flow, with propellers
setting the inflow. The actuator sim backend pushes its
**physical output** -- the per-motor speed in RPM, keyed by the motor id --
and the law turns those trajectories into a scalar ``torque`` with a known
closed-form equilibrium, so the same simulation can verify single-team
optimization, team-vs-team games, and cylinders-vs-propellers games.

**Model.** Over a sliding window the law recovers each cylinder's
oscillation amplitude ``A_i`` (RPM) and dominant frequency ``f_i`` (a
matched-filter scan, as in ``factored_drag_law``). With
``a_i = clip(A_i / rpm_ref, 0, 1)`` and the resonance response
``H(f) = cos(pi * (f - f_low_eff) / (f_high - f_low))``, the *published*
torque (after the torque sensor's ``ScaleFilter`` of -1; the law returns
its negative to pre-compensate) is::

    gain * ( sum_i  prod_{j<i} (1 - sigma * a_j)  *  a_i * H(f_i)
             + prop_drag_gain * p^2 )

where ``i`` runs over ``cylinder_ids`` in flow order (upstream first),
``sigma`` is the ``wake_shielding`` coefficient, and ``p`` is the mean
propeller speed divided by ``prop_rpm_ref``. The three couplings:

- **Wake shielding**: an oscillating upstream cylinder washes out the
  effect of everything downstream by ``(1 - sigma * a_j)`` -- position in
  the flow matters.
- **Resonance-band shift**: the propeller level slides the whole band by
  ``df = freq_shift_gain * (p - freq_shift_neutral)``, so
  ``f_low_eff = f_low + df`` (``factored_drag_law``'s coupling, in
  physical units).
- **Inflow drag**: a quadratic ``prop_drag_gain * p^2`` term -- faster
  flow drags more, whatever its direction.

**Closed-form equilibria.** For ``sigma`` in ``[0, 1)`` every cylinder has
a *dominant* strategy: full amplitude (``A_i = rpm_ref``) at its team's
band edge (``f_low_eff`` to maximize torque, ``f_high_eff`` to minimize).
Dominance holds because a cylinder's own term is linear in ``a_i`` with
slope ``|H| <= 1`` while its shielding effect on the downstream sum is
bounded by ``sigma * (1 - (1 - sigma)^m) / sigma < 1``. The equilibrium
value is therefore order-driven::

    torque* = gain * sum_i s_i * (1 - sigma)^{r_i}

with ``s_i = +-1`` the cylinder's objective sign and ``r_i`` the number of
cylinders upstream of it. Useful instances (``sigma = 0.5``):

- solo team of ``n`` maximizers: ``(1 - (1 - sigma)^n) / sigma``;
- 1 vs 1: the upstream cylinder wins by exactly ``sigma``;
- 3 vs 3 in blocks: ``-S3 + (1 - sigma)^3 * S3`` with
  ``S3 = 1 + (1-sigma) + (1-sigma)^2``.

Adversarial propellers move the band (the cylinders must re-tune to the
shifted edge) and buy drag through ``p^2``; fixed propellers at the
``freq_shift_neutral`` level leave the band at ``(f_low, f_high)``.

**Time base.** Several team agents push commands concurrently and the
channel recomputes once per push, so a per-push step counter is no time
base at all. Samples are timestamped with a wall clock (``clock``,
defaulting to ``time.perf_counter``) multiplied by ``time_scale`` -- the
environment clock's wall-speedup factor -- so frequencies are recovered
in *simulated* seconds even in accelerated validation runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class _WakeCoupledConfig:
    """Normalized parameters for the wake-coupled drag law."""

    cylinder_ids: tuple[str, ...]
    propeller_ids: tuple[str, ...]
    window_s: float
    gain: float
    rpm_ref: float
    prop_rpm_ref: float
    f_low: float
    f_high: float
    f_scan_max: float
    wake_shielding: float
    freq_shift_gain: float
    freq_shift_neutral: float
    prop_drag_gain: float
    time_scale: float
    clock: Any
    max_samples: int
    min_samples: int

    @classmethod
    def from_params(cls, sim_params: dict[str, Any]) -> _WakeCoupledConfig:
        """Build and validate normalized law parameters.

        Args:
            sim_params: Raw wake-coupled-law tuning parameters.

        Returns:
            Normalized ids, timing, frequency, gain, and buffer settings.

        Raises:
            ValueError: If the flow order is missing or ambiguous, the
                shielding coefficient leaves ``[0, 1)``, the band has no
                width, or a scale parameter is not positive.
        """
        raw_cylinders = sim_params.get("cylinder_ids")
        if not raw_cylinders:
            raise ValueError(
                "wake_coupled_drag requires 'cylinder_ids': the ids of the "
                "actuated cylinders in flow order, upstream first. The "
                "order decides who shields whom, so it cannot be guessed."
            )
        cylinder_ids = tuple(str(cid) for cid in raw_cylinders)
        if len(set(cylinder_ids)) != len(cylinder_ids):
            raise ValueError(
                f"cylinder_ids must be unique, got {list(cylinder_ids)}."
            )
        propeller_ids = tuple(
            str(pid) for pid in sim_params.get("propeller_ids", ())
        )
        both = sorted(set(cylinder_ids) & set(propeller_ids))
        if both:
            raise ValueError(
                f"ids {both} appear in both cylinder_ids and propeller_ids;"
                " a motor is one or the other."
            )
        sigma = float(sim_params.get("wake_shielding", 0.5))
        if not 0.0 <= sigma < 1.0:
            raise ValueError(
                "wake_shielding must be in [0, 1): at 1 an upstream "
                "cylinder fully blanks everything downstream and the "
                f"equilibrium degenerates. Got {sigma}."
            )
        f_low = float(sim_params.get("f_low", 1.0))
        f_high = float(sim_params.get("f_high", 3.0))
        if f_high <= f_low:
            raise ValueError(
                "wake_coupled_drag requires f_high > f_low (the band width"
                f" divides the frequency term); got f_low={f_low},"
                f" f_high={f_high}."
            )
        window_s = float(sim_params.get("window_s", 2.0))
        f_scan_max = float(sim_params.get("freq_scan_max", 4.0))
        update_hz = float(sim_params.get("update_hz", 30.0))
        for name, value in (
            ("window_s", window_s),
            ("rpm_ref", float(sim_params.get("rpm_ref", 150.0))),
            ("prop_rpm_ref", float(sim_params.get("prop_rpm_ref", 800.0))),
            ("time_scale", float(sim_params.get("time_scale", 1.0))),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be > 0, got {value}.")
        min_samples = max(2, int(np.ceil(2.0 * f_scan_max * window_s)))
        max_samples = int(sim_params.get("max_samples", 0)) or max(
            4 * min_samples,
            int(np.ceil(8.0 * window_s * update_hz)),
        )
        return cls(
            cylinder_ids=cylinder_ids,
            propeller_ids=propeller_ids,
            window_s=window_s,
            gain=float(sim_params.get("gain", 1.0)),
            rpm_ref=float(sim_params.get("rpm_ref", 150.0)),
            prop_rpm_ref=float(sim_params.get("prop_rpm_ref", 800.0)),
            f_low=f_low,
            f_high=f_high,
            f_scan_max=f_scan_max,
            wake_shielding=sigma,
            freq_shift_gain=float(sim_params.get("freq_shift_gain", 0.0)),
            freq_shift_neutral=float(sim_params.get("freq_shift_neutral", 0.0)),
            prop_drag_gain=float(sim_params.get("prop_drag_gain", 0.0)),
            time_scale=float(sim_params.get("time_scale", 1.0)),
            clock=sim_params.get("clock", time.perf_counter),
            max_samples=max_samples,
            min_samples=min_samples,
        )


def _read_rpm_by_id(
    sim_params: dict[str, Any], actuator_values: dict[str, Any]
) -> dict[str, float] | None:
    """Read the per-motor RPM payload from the actuator values.

    Args:
        sim_params: Law parameters; ``actuator_key`` selects the actuator,
            defaulting to the sole pushed key.
        actuator_values: Latest actuator payloads keyed by actuator name.

    Returns:
        Motor id (string) -> speed in RPM, or ``None`` when no payload has
        arrived yet.

    Raises:
        ValueError: If the payload carries no motor identity (not a
            mapping), which the per-cylinder attribution cannot survive.
    """
    key = sim_params.get("actuator_key")
    if key is None:
        if not actuator_values:
            return None
        key = next(iter(actuator_values))
    payload = actuator_values.get(key)
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError(
            "wake_coupled_drag needs the actuator payload keyed by motor id"
            " (motor id -> speed in RPM); got"
            f" {type(payload).__name__}. Push identity-keyed physical"
            " outputs."
        )
    return {str(mid): float(value) for mid, value in payload.items()}


def _update_window(
    settings: _WakeCoupledConfig,
    state_values: dict[str, Any],
    samples: tuple[float, ...],
) -> tuple[list[tuple[float, tuple[float, ...]]], dict[str, Any], bool]:
    """Append one multi-cylinder sample, prune, and report readiness.

    Args:
        settings: Normalized law settings (window, clock, buffer caps).
        state_values: Persistent window state (``buf`` and ``t_start``).
        samples: Per-cylinder RPM values, in ``cylinder_ids`` order.

    Returns:
        The pruned sample window, the updated persistent state, and
        whether enough simulated time and samples have accumulated.
    """
    now = float(settings.clock()) * settings.time_scale
    previous: list[tuple[float, tuple[float, ...]]] = list(
        state_values.get("buf", [])
    )
    buffer = [
        (stamp, values)
        for stamp, values in previous
        if stamp > now - settings.window_s
    ]
    # Re-anchor the warm-up when a gap empties the window, so a burst of
    # fresh samples cannot publish off a near-empty buffer.
    t_start = (
        now
        if previous and not buffer
        else float(state_values.get("t_start", now))
    )
    buffer.append((now, samples))
    buffer = buffer[-settings.max_samples :]
    new_state = {"buf": buffer, "t_start": t_start}
    ready = (
        now - t_start >= settings.window_s
        and len(buffer) >= settings.min_samples
    )
    return buffer, new_state, ready


def _estimate_oscillations(
    buffer: list[tuple[float, tuple[float, ...]]],
    settings: _WakeCoupledConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate each cylinder's dominant frequency and amplitude.

    One matched-filter scan over the shared timestamps, vectorized across
    cylinders: every cylinder is sampled at the same instants (the payload
    carries the full state), so the phase matrix is computed once.

    Args:
        buffer: Timestamped per-cylinder RPM samples.
        settings: Normalized window and frequency-scan settings.

    Returns:
        Per-cylinder dominant frequencies (Hz) and amplitudes (RPM), each
        of shape ``(n_cylinders,)``.
    """
    t0 = buffer[0][0]
    stamps = np.array([stamp - t0 for stamp, _ in buffer])
    signals = np.array([values for _, values in buffer], dtype=float)
    signals -= signals.mean(axis=0)
    resolution = 1.0 / (4.0 * settings.window_s)
    frequencies = np.arange(resolution, settings.f_scan_max + 1e-9, resolution)
    phase = 2.0 * np.pi * np.outer(stamps, frequencies)
    real = np.cos(phase).T @ signals / len(stamps)
    imaginary = np.sin(phase).T @ signals / len(stamps)
    amplitudes = 2.0 * np.hypot(real, imaginary)
    peak = np.argmax(amplitudes, axis=0)
    columns = np.arange(signals.shape[1])
    return frequencies[peak], amplitudes[peak, columns]


def wake_coupled_drag_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Torque of a cylinder set with wake shielding and propeller inflow.

    See the module docstring for the model and its closed-form equilibria.

    ``sim_params`` keys (with defaults):
        actuator_key: which actuator payload to read (default: the sole
            pushed key). The payload must map motor id -> speed in RPM.
        cylinder_ids: ids of the actuated cylinders in flow order,
            upstream first. Required. The open-loop setups fold this in
            from the trial's common ``geometry`` block.
        propeller_ids: ids of the inflow propellers (default: none;
            folded in from ``geometry`` like ``cylinder_ids``).
        window_s: sliding-window length in simulated seconds (default 2.0).
        update_hz: nominal push rate, used only to size the default
            sample cap (default 30.0).
        gain: output scale (default 1.0).
        rpm_ref: oscillation amplitude (RPM) at which a cylinder's gain
            saturates (default 150.0).
        f_low: band edge rewarded by torque-maximization (default 1.0).
        f_high: band edge rewarded by torque-minimization (default 3.0).
            Must be strictly greater than ``f_low``.
        freq_scan_max: top of the frequency search, Hz (default 4.0).
        max_samples: cap on retained samples (default sized from
            ``update_hz`` and the Nyquist minimum for ``freq_scan_max``).
        wake_shielding: per-cylinder wake attenuation ``sigma`` in
            ``[0, 1)`` (default 0.5).
        prop_rpm_ref: propeller speed (RPM) that maps to inflow level 1
            (default 800.0).
        freq_shift_gain: Hz of band shift per unit of inflow level above
            neutral (default 0.0).
        freq_shift_neutral: inflow level at which the band is unshifted
            (default 0.0).
        prop_drag_gain: quadratic inflow drag coefficient (default 0.0).
        time_scale: environment-clock wall speedup; wall timestamps are
            multiplied by it to recover simulated seconds (default 1.0).
        clock: zero-arg wall-time source (default ``time.perf_counter``).
            Injectable for reproducible tests.

    Args:
        sim_params: Tuning knobs for the law (the keys documented above).
        actuator_values: Latest actuator payloads keyed by actuator name.
        sensor_values: Current sensor readings (unused; present for the
            ``UpdateStateFn`` signature).
        state_values: Persistent law state across updates: ``buf``, the
            sliding window of ``(time, per-cylinder RPM)`` samples, and
            ``t_start``, the warm-up origin.

    Returns:
        A ``(sensor_values, state_values)`` tuple: the first maps
        ``"torque"`` to the negative of the published torque above (the
        downstream ``ScaleFilter`` of -1 flips it back), or to ``None``
        until a full window has accumulated; the second is the updated
        law state.

    Raises:
        ValueError: On invalid parameters (see ``_WakeCoupledConfig``) or
            an identity-free actuator payload.
    """
    settings = _WakeCoupledConfig.from_params(sim_params)
    rpm_by_id = _read_rpm_by_id(sim_params, actuator_values)
    if rpm_by_id is None:
        return {"torque": None}, state_values

    samples = tuple(rpm_by_id.get(cid, 0.0) for cid in settings.cylinder_ids)
    buffer, new_state, ready = _update_window(settings, state_values, samples)
    if not ready:
        return {"torque": None}, new_state

    frequencies, amplitudes = _estimate_oscillations(buffer, settings)

    # Inflow level from the instantaneous propeller speeds (props run
    # near-DC): signed for the band shift, squared for the drag term.
    if settings.propeller_ids:
        inflow = float(
            np.mean([rpm_by_id.get(pid, 0.0) for pid in settings.propeller_ids])
            / settings.prop_rpm_ref
        )
    else:
        inflow = 0.0
    f_low_effective = settings.f_low + settings.freq_shift_gain * (
        inflow - settings.freq_shift_neutral
    )

    gains = np.clip(amplitudes / settings.rpm_ref, 0.0, 1.0)
    # No clamp on the recovered frequency: past f_high_eff the cosine
    # keeps a gradient back toward the trough (see factored_drag_law).
    responses = np.cos(
        np.pi
        * (frequencies - f_low_effective)
        / (settings.f_high - settings.f_low)
    )
    attenuations = 1.0 - settings.wake_shielding * gains
    # shields[i] = prod_{j<i} (1 - sigma * a_j): each cylinder sits in the
    # wake of everything upstream of it in the declared flow order.
    shields = np.concatenate(([1.0], np.cumprod(attenuations)[:-1]))
    cylinder_sum = float(np.sum(shields * gains * responses))

    torque = settings.gain * (
        cylinder_sum + settings.prop_drag_gain * inflow * inflow
    )
    return {"torque": -torque}, new_state
