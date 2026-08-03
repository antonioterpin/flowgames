"""Reusable benchmark laws for the simulated water channel.

These are ``UpdateStateFn``s (see :mod:`flowgames.sim_water_channel.channel`):
``(sim_params, actuator_values, sensor_values, state_values)`` ->
``(sensor_values, state_values)``. They map an actuator command to a simulated
``torque`` with a *known optimal action*, so the same sim can verify both
open-loop optimization (does the solver find the optimum?) and RL (does the
agent learn it?). All state lives in ``state_values`` (the channel deep-copies
it under a lock), so the laws are pure and reproducible.

The registry also carries the stochastic wake model of
:mod:`flowgames.sim_water_channel.wake_mode` (``"wake_mode"``), whose optimum
is *not* known in closed form step by step -- it is the benchmark for learning
under a deceptive transient rather than for a static optimum.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flowgames.sim_water_channel.channel import UpdateStateFn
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
        actuator_key: which actuator to read (default: the sole pushed key,
            excluding ``freq_shift_key``).
        window_s: sliding-window length in seconds (default 2.0).
        update_hz: channel update rate, for the default time base
            (default 30.0). Ignored when ``clock`` is given.
        gain: output scale (default 1.0).
        f_low: frequency rewarded by torque-maximization (default 1.0).
        f_high: frequency rewarded by torque-minimization (default 3.0).
            Must be strictly greater than ``f_low``.
        freq_scan_max: top of the frequency search, Hz (default 4.0).
        max_samples: cap on retained samples (default ``4x`` the Nyquist
            minimum for ``freq_scan_max`` over ``window_s``), so a push rate
            above nominal cannot grow the window without bound.
        freq_shift_key: actuator whose command shifts the resonance band, e.g.
            ``"propellers"`` (default ``None`` -- no coupling).
        freq_shift_gain: Hz of band shift per unit of propeller command above
            neutral (default 0.0).
        freq_shift_neutral: propeller level at which the band is unshifted
            (default 0.0).
        clock: zero-arg time source, for testing. Defaults to the logical
            ``step / update_hz`` time base, which keeps the law reproducible
            regardless of how fast the caller loops.

    Args:
        sim_params: Tuning knobs for the law (the keys documented above).
        actuator_values: Latest actuator commands keyed by actuator name; the
            command read is ``actuator_key``, or the sole pushed key other
            than ``freq_shift_key``.
        sensor_values: Current sensor readings (unused; present for the
            ``UpdateStateFn`` signature).
        state_values: Persistent law state across updates, holding ``t_start``
            (the warm-up origin), ``step`` (the update counter backing the
            default time base) and ``buf``, the sliding window of
            ``(time, command)`` samples.

    Returns:
        A ``(sensor_values, state_values)`` tuple: the first maps ``"torque"``
        to ``-gain * G(A) * H(f)`` (so the published, sign-flipped value is
        ``+gain * G * H``), or to ``None`` until a full window has accumulated;
        the second is the updated law state.

    Raises:
        ValueError: If ``f_high`` is not strictly greater than ``f_low``.
    """
    shift_key = sim_params.get("freq_shift_key")
    key = sim_params.get("actuator_key")
    if key is None:
        # Never fall back to the propeller topic: with coupling on, its
        # command is a band *shift*, not the oscillation being measured, and
        # dict insertion order could otherwise silently pick it.
        candidates = [k for k in actuator_values if k != shift_key]
        if not candidates:
            return {"torque": None}, state_values
        key = candidates[0]
    cmd = actuator_values.get(key)
    if cmd is None:
        return {"torque": None}, state_values

    window_s = float(sim_params.get("window_s", 2.0))
    gain = float(sim_params.get("gain", 1.0))
    f_low = float(sim_params.get("f_low", 1.0))
    f_high = float(sim_params.get("f_high", 3.0))
    if f_high <= f_low:
        raise ValueError(
            "factored_drag_law requires f_high > f_low (the band width "
            f"divides the frequency term); got f_low={f_low}, "
            f"f_high={f_high}."
        )
    f_scan_max = float(sim_params.get("freq_scan_max", 4.0))
    hz = float(sim_params.get("update_hz", 30.0))
    clock = sim_params.get("clock")

    # Time base: logical update time by default, matching resonant_drag_law
    # and keeping the law reproducible (the module contract). A wall clock
    # would make the result depend on how fast the caller loops -- a sweep
    # running faster than real time never clears the warm-up gate. ``clock``
    # stays injectable so tests can drive an explicit time base.
    step = int(state_values.get("step", 0))
    now = float(clock()) if clock is not None else step / hz
    u = float(np.atleast_1d(cmd)[0])

    # Resolving frequencies up to f_scan_max over the window needs at least
    # Nyquist-many samples, which is the real warm-up requirement.
    # Safety valve only. With the logical time base the window is already
    # self-limiting (pruning retains ~window_s*update_hz samples); this just
    # stops an injected clock driven far above the nominal rate from growing
    # the buffer -- and the O(N*F) matmul -- without bound. Deliberately well
    # above any legitimate rate (several actuators re-pushing per update), so
    # it never truncates a real window.
    min_samples = max(2, int(np.ceil(2.0 * f_scan_max * window_s)))
    max_samples = int(sim_params.get("max_samples", 0)) or max(
        4 * min_samples, int(np.ceil(8.0 * window_s * hz))
    )

    # Real-time sliding window: stamping each sample makes the matched filter
    # robust to non-uniform invocation. The channel recomputes on EVERY
    # actuator push, so a second actuator (e.g. fixed propellers) re-samples
    # this command -- but those extra samples land at their own times, so the
    # recovered frequency is unaffected (just denser sampling).
    prev: list[tuple[float, float]] = list(state_values.get("buf", []))
    buf: list[tuple[float, float]] = [
        (t, v) for t, v in prev if t > now - window_s
    ]
    # A gap longer than the window prunes the buffer empty. Restart the
    # warm-up there, otherwise the law would resume emitting after a handful
    # of fresh samples without ever re-accumulating a full window.
    if prev and not buf:
        t_start = now
    else:
        t_start = float(state_values.get("t_start", now))
    buf.append((now, u))
    buf = buf[-max_samples:]
    new_state = {"buf": buf, "t_start": t_start, "step": step + 1}

    if now - t_start < window_s or len(buf) < min_samples:
        return {"torque": None}, new_state

    t0 = buf[0][0]
    ts = np.array([t - t0 for t, _ in buf])
    us = np.array([v for _, v in buf])
    us = us - float(np.mean(us))  # drop the DC term (the command bias)

    # Fine matched-filter scan: recover the dominant frequency + its amplitude.
    df = 1.0 / (4.0 * window_s)  # 4x the window's native frequency resolution
    freqs = np.arange(df, f_scan_max + 1e-9, df)
    re = us @ np.cos(2.0 * np.pi * np.outer(ts, freqs)) / len(us)
    im = us @ np.sin(2.0 * np.pi * np.outer(ts, freqs)) / len(us)
    amps = 2.0 * np.hypot(re, im)
    k = int(np.argmax(amps))
    a_hat = float(amps[k])

    # Propeller coupling (optional): a second actuator slides the whole
    # resonance band rigidly by ``df = freq_shift_gain * (prop - neutral)``.
    # The propeller level is read instantaneously (props run near-DC), so a
    # propeller above its neutral raises the resonant frequency and one below
    # lowers it. With no ``freq_shift_key`` (or no such actuator pushed yet)
    # the band is unshifted and the law reduces to single-actuator behaviour.
    df_shift = 0.0
    if shift_key is not None:
        prop_cmd = actuator_values.get(shift_key)
        if prop_cmd is not None:
            prop_level = float(np.mean(np.atleast_1d(prop_cmd)))
            neutral = float(sim_params.get("freq_shift_neutral", 0.0))
            shift_gain = float(sim_params.get("freq_shift_gain", 0.0))
            df_shift = shift_gain * (prop_level - neutral)
    f_low_eff = f_low + df_shift
    f_high_eff = f_high + df_shift

    # No clamp: clamping to f_high_eff would make every frequency above the
    # trough produce the identical minimum, so torque-minimization would see a
    # flat optimum across the whole upper band rather than the unique
    # ``(A=1, f_high_eff)`` this law is designed around. Letting cos continue
    # past the trough keeps a real gradient back toward it. The next minimum
    # is a full 2*(f_high-f_low) higher, well outside freq_scan_max for any
    # sane band, so the trough stays the only one in range.
    f_hat = float(freqs[k])

    g = min(max(a_hat, 0.0), 1.0)
    # Denominator is the (shift-invariant) band width f_high - f_low.
    h = float(np.cos(np.pi * (f_hat - f_low_eff) / (f_high - f_low)))
    return {"torque": -gain * g * h}, new_state


# Registry so a YAML/subprocess-driven sim run can select a law by name (a
# Python function cannot ride through a Hydra config).
LAWS: dict[str, UpdateStateFn] = {
    "resonant_drag": resonant_drag_law,
    "factored_drag": factored_drag_law,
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
