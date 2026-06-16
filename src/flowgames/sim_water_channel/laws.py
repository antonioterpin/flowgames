"""Reusable deterministic toy torque laws for the simulated water channel.

These are ``UpdateStateFn``s (see :mod:`flowgames.sim_water_channel.channel`):
``(sim_params, actuator_values, sensor_values, state_values)`` ->
``(sensor_values, state_values)``. They map an actuator command to a simulated
``torque`` with a *known optimal action*, so the same sim can verify both
open-loop optimization (does the solver find the optimum?) and RL (does the
agent learn it?). All state lives in ``state_values`` (the channel deep-copies
it under a lock), so the laws are pure and reproducible.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flowgames.sim_water_channel.channel import UpdateStateFn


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


# Registry so a YAML/subprocess-driven sim run can select a law by name (a
# Python function cannot ride through a Hydra config).
LAWS: dict[str, UpdateStateFn] = {
    "resonant_drag": resonant_drag_law,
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
