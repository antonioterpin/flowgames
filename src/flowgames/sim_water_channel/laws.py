"""Reusable benchmark laws for the simulated water channel.

These are ``UpdateStateFn``s (see :mod:`flowgames.sim_water_channel.channel`):
``(sim_params, actuator_values, sensor_values, state_values)`` ->
``(sensor_values, state_values)``. They map an actuator command to a simulated
``torque`` with a *known optimal action*, so the same sim can verify both
open-loop optimization (does the solver find the optimum?) and RL (does the
agent learn it?). All state lives in ``state_values`` (the channel deep-copies
it under a lock), so the laws are pure and reproducible.

The registry also carries the multi-motor game benchmark of
:mod:`flowgames.sim_water_channel.wake_coupled` (``"wake_coupled_drag"``),
whose team-vs-team equilibria are closed-form, and the stochastic wake model
of :mod:`flowgames.sim_water_channel.wake_mode` (``"wake_mode"``), whose
optimum is *not* known in closed form step by step -- it is the benchmark for
learning under a deceptive transient rather than for a static optimum.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from flowgames.sim_water_channel.channel import UpdateStateFn
from flowgames.sim_water_channel.wake_coupled import wake_coupled_drag_law
from flowgames.sim_water_channel.wake_mode import wake_mode_law


def resonant_drag_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Torque = the command's amplitude at the resonant frequency.

    A matched filter: over a sliding window it estimates the magnitude of the
    command's Fourier component at ``resonant_freq_hz``. For a command
    ``u(t) = A*sin(2*pi*f*t)`` the returned torque is ``gain * A`` when
    ``f == resonant_freq_hz`` and ~0 at orthogonal frequencies (an integer
    number of periods in the window), and 0 for a constant command. So torque is
    **maximized by driving the actuator at ``resonant_freq_hz`` at maximum
    amplitude** -- the known optimum a torque-maximizing optimizer (or RL agent)
    should converge to: a pure sinusoid within the sine family, or an
    unconstrained bang-bang square (~4/pi) for an arbitrary ``|u|<=1`` policy.
    The magnitude is phase-invariant, so it does not depend on the time origin,
    only on the frequency content.

    ``sim_params`` keys (with defaults):
        actuator_key: which actuator to read (default: the sole pushed key).
        resonant_freq_hz: the rewarded frequency (default 1.0).
        update_hz: the channel update rate, for the time base (default 30.0).
        window_s: sliding-window length in seconds (default 2.0).
        gain: output scale (default 1.0).

    Args:
        sim_params: Tuning knobs for the law (the keys documented above).
        actuator_values: Latest actuator commands keyed by actuator name; the
            command read is ``actuator_key`` or the sole pushed key.
        sensor_values: Current sensor readings (unused; present for the
            ``UpdateStateFn`` signature).
        state_values: Persistent law state across updates, holding the update
            ``step`` counter and the ``buf`` sliding window of ``(time, u)``
            samples.

    Returns:
        A ``(sensor_values, state_values)`` tuple: the first maps ``"torque"``
        to ``gain * amplitude_at_f0``, or to ``None`` until a full window has
        accumulated (the publisher drops ``None`` and the sensor keeps its last
        value, so the warm-up does not bias the objective); the second is the
        updated law state with the advanced ``step`` and refreshed ``buf``.
    """
    key = sim_params.get("actuator_key")
    if key is None:
        if not actuator_values:
            return {"torque": None}, state_values
        key = next(iter(actuator_values))
    cmd = actuator_values.get(key)
    if cmd is None:
        return {"torque": None}, state_values

    f0 = float(sim_params.get("resonant_freq_hz", 1.0))
    hz = float(sim_params.get("update_hz", 30.0))
    window_n = max(1, int(float(sim_params.get("window_s", 2.0)) * hz))
    gain = float(sim_params.get("gain", 1.0))

    u = float(np.atleast_1d(cmd)[0])
    step = int(state_values.get("step", 0))
    buf: list[tuple[float, float]] = [
        *state_values.get("buf", []),
        (step / hz, u),
    ][-window_n:]
    new_state = {"step": step + 1, "buf": buf}

    if len(buf) < window_n:
        return {"torque": None}, new_state

    ts = np.array([t for t, _ in buf])
    us = np.array([v for _, v in buf])
    re = float(np.mean(us * np.cos(2.0 * np.pi * f0 * ts)))
    im = float(np.mean(us * np.sin(2.0 * np.pi * f0 * ts)))
    amplitude_at_f0 = 2.0 * float(np.hypot(re, im))
    return {"torque": gain * amplitude_at_f0}, new_state


@dataclass(frozen=True)
class _FactoredLawConfig:
    """Normalized parameters for the factored drag benchmark law."""

    window_s: float
    gain: float
    f_low: float
    f_high: float
    f_scan_max: float
    update_hz: float
    time_scale: float
    clock: Any
    max_samples: int
    min_samples: int

    @classmethod
    def from_params(cls, sim_params: dict[str, Any]) -> _FactoredLawConfig:
        """Build and validate normalized law parameters.

        Args:
            sim_params: Raw factored-law tuning parameters.

        Returns:
            Normalized timing, frequency, gain, and buffer settings.

        Raises:
            ValueError: If the upper frequency bound is not greater than the
                lower bound.
        """
        window_s = float(sim_params.get("window_s", 2.0))
        f_low = float(sim_params.get("f_low", 1.0))
        f_high = float(sim_params.get("f_high", 3.0))
        if f_high <= f_low:
            raise ValueError(
                "factored_drag_law requires f_high > f_low (the band width "
                f"divides the frequency term); got f_low={f_low}, "
                f"f_high={f_high}."
            )
        f_scan_max = float(sim_params.get("freq_scan_max", 4.0))
        update_hz = float(sim_params.get("update_hz", 30.0))
        min_samples = max(2, int(np.ceil(2.0 * f_scan_max * window_s)))
        max_samples = int(sim_params.get("max_samples", 0)) or max(
            4 * min_samples,
            int(np.ceil(8.0 * window_s * update_hz)),
        )
        time_scale = float(sim_params.get("time_scale", 1.0))
        if time_scale <= 0.0:
            raise ValueError(f"time_scale must be > 0, got {time_scale}.")
        return cls(
            window_s=window_s,
            gain=float(sim_params.get("gain", 1.0)),
            f_low=f_low,
            f_high=f_high,
            f_scan_max=f_scan_max,
            update_hz=update_hz,
            time_scale=time_scale,
            clock=sim_params.get("clock", time.perf_counter),
            max_samples=max_samples,
            min_samples=min_samples,
        )


def _sole_geometry_key(sim_params: dict[str, Any], ids_key: str) -> Any:
    """Return the single id declared under ``ids_key``, else ``None``.

    The trial's common ``geometry`` block reaches the laws as
    ``cylinder_ids`` / ``propeller_ids``. This law drives one actuator per
    role, so only a sole entry is usable as a key default.

    Args:
        sim_params: Law parameters, possibly carrying the folded-in
            geometry lists.
        ids_key: ``"cylinder_ids"`` or ``"propeller_ids"``.

    Returns:
        The sole declared id as a string, or ``None``.
    """
    ids = sim_params.get(ids_key) or ()
    if len(ids) == 1:
        return str(ids[0])
    return None


def _resolve_factored_command(
    sim_params: dict[str, Any], actuator_values: dict[str, Any]
) -> tuple[Any, Any] | None:
    """Resolve the oscillating command without selecting the shift actuator.

    Args:
        sim_params: Law parameters containing optional actuator keys.
        actuator_values: Latest commands keyed by actuator name.

    Returns:
        The shift-actuator key and oscillating command, or ``None`` when no
        oscillating command is available.
    """
    shift_key = sim_params.get("freq_shift_key") or _sole_geometry_key(
        sim_params, "propeller_ids"
    )
    key = sim_params.get("actuator_key") or _sole_geometry_key(
        sim_params, "cylinder_ids"
    )
    if key is None:
        candidates = [
            candidate for candidate in actuator_values if candidate != shift_key
        ]
        if not candidates:
            return None
        key = candidates[0]
    command = actuator_values.get(key)
    if command is None:
        return None
    return shift_key, command


def _update_factored_window(
    settings: _FactoredLawConfig,
    state_values: dict[str, Any],
    command: Any,
) -> tuple[list[tuple[float, float]], dict[str, Any], bool]:
    """Append one sample, prune the window, and report warm-up readiness.

    Args:
        settings: Normalized factored-law timing and buffer settings.
        state_values: Persistent step counter and sample-window state.
        command: Latest oscillating actuator command.

    Returns:
        The pruned sample window, updated persistent state, and whether enough
        time and samples have accumulated for estimation.
    """
    now = float(settings.clock()) * settings.time_scale
    value = float(np.atleast_1d(command)[0])
    previous: list[tuple[float, float]] = list(state_values.get("buf", []))
    buffer = [
        (timestamp, sample)
        for timestamp, sample in previous
        if timestamp > now - settings.window_s
    ]
    t_start = (
        now
        if previous and not buffer
        else float(state_values.get("t_start", now))
    )
    buffer.append((now, value))
    buffer = buffer[-settings.max_samples :]
    new_state = {"buf": buffer, "t_start": t_start}
    ready = (
        now - t_start >= settings.window_s
        and len(buffer) >= settings.min_samples
    )
    return buffer, new_state, ready


def _estimate_factored_signal(
    buffer: list[tuple[float, float]], settings: _FactoredLawConfig
) -> tuple[float, float]:
    """Estimate the dominant frequency and amplitude in the current window.

    Args:
        buffer: Timestamped command samples from the current window.
        settings: Normalized window and frequency-scan settings.

    Returns:
        The dominant frequency in hertz and its estimated amplitude.
    """
    t0 = buffer[0][0]
    timestamps = np.array([timestamp - t0 for timestamp, _ in buffer])
    samples = np.array([value for _, value in buffer])
    samples -= float(np.mean(samples))
    resolution = 1.0 / (4.0 * settings.window_s)
    frequencies = np.arange(resolution, settings.f_scan_max + 1e-9, resolution)
    phase = 2.0 * np.pi * np.outer(timestamps, frequencies)
    real = samples @ np.cos(phase) / len(samples)
    imaginary = samples @ np.sin(phase) / len(samples)
    amplitudes = 2.0 * np.hypot(real, imaginary)
    peak = int(np.argmax(amplitudes))
    return float(frequencies[peak]), float(amplitudes[peak])


def _factored_frequency_shift(
    shift_key: Any,
    actuator_values: dict[str, Any],
    sim_params: dict[str, Any],
) -> float:
    """Return the optional propeller-driven resonance-band shift.

    Args:
        shift_key: Actuator key controlling the frequency shift, or ``None``.
        actuator_values: Latest commands keyed by actuator name.
        sim_params: Law parameters containing shift neutral and gain values.

    Returns:
        The resonance-band shift in hertz, or zero when coupling is inactive.
    """
    if shift_key is None:
        return 0.0
    propeller_command = actuator_values.get(shift_key)
    if propeller_command is None:
        return 0.0
    propeller_level = float(np.mean(np.atleast_1d(propeller_command)))
    neutral = float(sim_params.get("freq_shift_neutral", 0.0))
    shift_gain = float(sim_params.get("freq_shift_gain", 0.0))
    return shift_gain * (propeller_level - neutral)


def factored_drag_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Torque that **factors** into an amplitude gain and a frequency sign.

    Over a sliding window it recovers the command's oscillation amplitude
    ``A`` and dominant frequency ``f`` (a fine matched-filter scan), then
    returns a torque whose *published* value (after the torque sensor's
    ``ScaleFilter`` of ``-1``) is ``gain * G(A) * H(f)`` where:

    - ``G(A) = clip(A, 0, 1)`` is monotone in amplitude, so ``|torque|`` is
      largest at the ``|amp| + |bias| <= 1`` boundary ``A = 1`` (= the speed
      cap, e.g. 150 RPM) for *every* frequency;
    - ``H(f) = cos(pi * (f - f_low_eff) / (f_high - f_low))`` is ``+1`` at
      ``f_low_eff``, ``0`` at the midpoint, and ``-1`` at ``f_high_eff``, where
      ``f_low_eff = f_low + df`` and ``f_high_eff = f_high + df`` (default
      ``df = 0`` gives ``f_low = 1 Hz``, midpoint 2 Hz, ``f_high = 3 Hz``).

    **Propeller coupling.** A second actuator (``freq_shift_key``, e.g. the
    propellers) slides the whole resonance band by
    ``df = freq_shift_gain * (prop - freq_shift_neutral)``, where ``prop`` is
    that actuator's instantaneous (latest) command. A propeller above its
    neutral level raises the resonant frequency; below it lowers it. With no
    ``freq_shift_key`` set (the default), ``df = 0`` and the single-actuator
    behaviour below is exactly recovered.

    So the most-positive published torque is at ``(A=1, f_low_eff)`` and the
    most-negative at ``(A=1, f_high_eff)`` -- a torque-maximizing reward
    converges to full amplitude at ``f_low_eff`` and a torque-minimizing reward
    to full amplitude at ``f_high_eff`` (``(150 RPM, 1 Hz)`` / ``(150 RPM,
    3 Hz)`` when no propeller shift applies), the frequency selecting the sign.
    A constant command (no oscillation) has ``A=0`` so its torque is 0. The
    leading minus in the return pre-compensates the downstream ``ScaleFilter``;
    ``torque.filtered`` is therefore ``+gain*G*H``.

    ``sim_params`` keys (with defaults):
        actuator_key: which actuator to read (default: the sole
            ``cylinder_ids`` entry when the trial's ``geometry`` block
            declares exactly one cylinder, else the sole pushed key
            excluding the shift actuator).
        window_s: sliding-window length in simulated seconds
            (default 2.0).
        update_hz: nominal push rate, used only to size the default
            sample cap (default 30.0).
        gain: output scale (default 1.0).
        f_low: frequency rewarded by torque-maximization (default 1.0).
        f_high: frequency rewarded by torque-minimization (default 3.0).
            Must be strictly greater than ``f_low``.
        freq_scan_max: top of the frequency search, Hz (default 4.0).
        max_samples: cap on retained samples (default ``4x`` the Nyquist
            minimum for ``freq_scan_max`` over ``window_s``), so a push rate
            above nominal cannot grow the window without bound.
        freq_shift_key: actuator whose command shifts the resonance band,
            e.g. ``"propellers"`` (default: the sole ``propeller_ids``
            entry when the trial's ``geometry`` block declares exactly
            one propeller actuator, else no coupling).
        freq_shift_gain: Hz of band shift per unit of propeller command above
            neutral (default 0.0).
        freq_shift_neutral: propeller level at which the band is unshifted
            (default 0.0).
        time_scale: environment-clock wall speedup; wall timestamps are
            multiplied by it to recover simulated seconds (default 1.0).
        clock: zero-arg wall-time source (default ``time.perf_counter``).
            Injectable for reproducible tests. A wall clock, not a push
            counter: several actuator nodes push concurrently (e.g. the
            cylinder and the propellers) and the channel recomputes once
            per push, so counting pushes as time stretches every
            recovered frequency by the number of pushers.

    Args:
        sim_params: Tuning knobs for the law (the keys documented above).
        actuator_values: Latest actuator commands keyed by actuator name; the
            command read is ``actuator_key``, or the sole pushed key other
            than ``freq_shift_key``.
        sensor_values: Current sensor readings (unused; present for the
            ``UpdateStateFn`` signature).
        state_values: Persistent law state across updates, holding ``t_start``
            (the warm-up origin) and ``buf``, the sliding window of
            ``(time, command)`` samples.

    Returns:
        A ``(sensor_values, state_values)`` tuple: the first maps ``"torque"``
        to ``-gain * G(A) * H(f)`` (so the published, sign-flipped value is
        ``+gain * G * H``), or to ``None`` until a full window has accumulated;
        the second is the updated law state.

    Raises:
        ValueError: If ``f_high`` is not strictly greater than ``f_low``.
    """
    resolved = _resolve_factored_command(sim_params, actuator_values)
    if resolved is None:
        return {"torque": None}, state_values
    shift_key, command = resolved
    settings = _FactoredLawConfig.from_params(sim_params)

    buffer, new_state, ready = _update_factored_window(
        settings, state_values, command
    )
    if not ready:
        return {"torque": None}, new_state

    frequency, amplitude = _estimate_factored_signal(buffer, settings)

    # Propeller coupling (optional): a second actuator slides the whole
    # resonance band rigidly by ``df = freq_shift_gain * (prop - neutral)``.
    # The propeller level is read instantaneously (props run near-DC), so a
    # propeller above its neutral raises the resonant frequency and one below
    # lowers it. With no ``freq_shift_key`` (or no such actuator pushed yet)
    # the band is unshifted and the law reduces to single-actuator behaviour.
    frequency_shift = _factored_frequency_shift(
        shift_key, actuator_values, sim_params
    )
    f_low_effective = settings.f_low + frequency_shift

    # No clamp: clamping to f_high_eff would make every frequency above the
    # trough produce the identical minimum, so torque-minimization would see a
    # flat optimum across the whole upper band rather than the unique
    # ``(A=1, f_high_eff)`` this law is designed around. Letting cos continue
    # past the trough keeps a real gradient back toward it. The next minimum
    # is a full 2*(f_high-f_low) higher, well outside freq_scan_max for any
    # sane band, so the trough stays the only one in range.
    amplitude_gain = min(max(amplitude, 0.0), 1.0)
    # Denominator is the (shift-invariant) band width f_high - f_low.
    frequency_gain = float(
        np.cos(
            np.pi
            * (frequency - f_low_effective)
            / (settings.f_high - settings.f_low)
        )
    )
    return {
        "torque": -settings.gain * amplitude_gain * frequency_gain
    }, new_state


# Registry so a YAML/subprocess-driven sim run can select a law by name (a
# Python function cannot ride through a Hydra config).
LAWS: dict[str, UpdateStateFn] = {
    "resonant_drag": resonant_drag_law,
    "factored_drag": factored_drag_law,
    "wake_coupled_drag": wake_coupled_drag_law,
    "wake_mode": wake_mode_law,
}


def get_law(name: str) -> UpdateStateFn:
    """Resolve a torque law by name.

    Args:
        name: Registry key of the desired torque law (a key of ``LAWS``).

    Returns:
        The ``UpdateStateFn`` registered under ``name``.

    Raises:
        ValueError: If ``name`` is not a registered law.
    """
    try:
        return LAWS[name]
    except KeyError:
        raise ValueError(
            f"Unknown sim torque law {name!r}; available: {sorted(LAWS)}"
        ) from None
