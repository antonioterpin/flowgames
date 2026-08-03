"""Minimal stochastic wake model as a simulated-water-channel law.

This is an ``UpdateStateFn`` (see :mod:`flowgames.sim_water_channel.channel`)
implementing the reduced-order wake of a bluff body behind an actuated
cylinder: a single complex shedding-mode amplitude ``a(t)`` obeying

    da = (-lam - beta*<u^2>(t) + 1j*omega_s) a dt + u_env dt + sigma_w dW,

with normalized drag change ``|a|^2`` (drag is phase-blind) and two noisy
observation channels -- a scalar ``drag`` and a two-component ``flow``
(``Re a``, ``Im a``). Sustained actuation power ``<u^2>`` *increases* the decay
rate through ``beta``, which is what makes the model interesting: pushing
harder buys amplitude now and damping later, so the drag response to switching
on a resonant tone first dips below its baseline and only later rises above it.

**Analytic-signal convention.** The model drives ``a`` with the complex
envelope ``u_env`` of the physical input, while a law only ever sees a real
scalar command. For a real ``u`` the positive-frequency (analytic) part
carries half the energy, so the positive-frequency mode ``a`` is driven with
``2*u``: a tone ``u = A cos(w t + phi)`` then reproduces the model's response
mean ``A e^{j phi} / (lam_A + j Delta)`` exactly, up to a counter-rotating
ripple of relative size ``O(lam_A / omega_s)`` that is negligible in the
lightly damped regime the model assumes (``lam << omega_s``). Because the
convention is a statement about ``u`` alone, it holds for any scalar input
stream, not just tones.

**Input bounds, not an effort penalty.** The reference model's cost carries a
quadratic effort term; here there is none. The command is bounded instead: the
actuator layer clamps the normalized command to ``[-1, 1]`` and ``u_max``
scales it, so ``|u| <= u_max`` is a hard constraint.

**Integration.** Each step uses the exact zero-order-hold solution of the
linear SDE over ``h = 1/update_hz`` in the lab frame, with the effective decay
``lam_A = lam + beta*<u^2>`` frozen over the step -- exact for the linear part
at any step size, so the update rate does not have to resolve ``omega_s`` for
the statistics to be right.

All persistent state lives in ``state_values`` (the channel copies it under a
lock), including the seeded ``numpy`` generator, so runs are pure and
reproducible.
"""

# TODO(#56): document this model in docs/ (see the issue for the checklist).
# Reference: A. Terpin and R. D'Andrea, "The value of feedback for learning",
# preprint, July 24, 2026. Model: Example 2.1; input bounds replace the paper's
# quadratic effort surrogate (its Section 2 states r/2 u^2 stands in for the
# experiment's hard input constraints).

from __future__ import annotations

import math
from typing import Any

import numpy as np

_DEFAULT_OMEGA_S = 2.0 * math.pi
_DEFAULT_LAM = 0.05 * 2.0 * math.pi


def _read_command(
    sim_params: dict[str, Any], actuator_values: dict[str, Any]
) -> float:
    """Read the normalized command from the actuator values.

    Args:
        sim_params: Law parameters; ``actuator_key`` selects the actuator,
            defaulting to the sole pushed key.
        actuator_values: Latest actuator commands keyed by actuator name.

    Returns:
        The first element of the selected command, or ``0.0`` when no command
        has arrived yet (the sim loop starts before any actuator publishes).
    """
    key = sim_params.get("actuator_key")
    if key is None:
        if not actuator_values:
            return 0.0
        key = next(iter(actuator_values))
    cmd = actuator_values.get(key)
    if cmd is None:
        return 0.0
    return float(np.atleast_1d(cmd)[0])


def _checked_params(sim_params: dict[str, Any]) -> dict[str, float]:
    """Read and validate the physical parameters of the model.

    Args:
        sim_params: Law parameters (see :func:`wake_mode_law`).

    Returns:
        The validated ``omega_s``, ``lam``, ``beta``, ``sigma_w``,
        ``sigma_nu``, ``u_max``, ``power_tau_s`` and ``update_hz``.

    Raises:
        ValueError: If a rate, gain or noise intensity is out of range.
    """
    values = {
        "omega_s": float(sim_params.get("omega_s", _DEFAULT_OMEGA_S)),
        "lam": float(sim_params.get("lam", _DEFAULT_LAM)),
        "beta": float(sim_params.get("beta", 0.1)),
        "sigma_w": float(sim_params.get("sigma_w", 0.05)),
        "sigma_nu": float(sim_params.get("sigma_nu", 0.01)),
        "u_max": float(sim_params.get("u_max", 2.0)),
        "power_tau_s": float(sim_params.get("power_tau_s", 2.0)),
        "update_hz": float(sim_params.get("update_hz", 30.0)),
    }
    positive = ("lam", "u_max", "update_hz")
    non_negative = ("beta", "sigma_w", "sigma_nu", "power_tau_s")
    for name in positive:
        if not values[name] > 0.0:
            raise ValueError(
                f"wake_mode: {name} must be > 0, got {values[name]}"
            )
    for name in non_negative:
        if values[name] < 0.0:
            raise ValueError(
                f"wake_mode: {name} must be >= 0, got {values[name]}"
            )
    return values


def _init_state(
    state_values: dict[str, Any], params: dict[str, float], seed: int
) -> dict[str, Any]:
    """Return the law state, drawing a stationary mode on the first call.

    The initial amplitude is drawn from the zero-input stationary law
    ``CN(0, sigma_w^2/(2 lam))`` so a run starts already in equilibrium and no
    warm-up biases the drag record.

    Args:
        state_values: Current law state (empty on the first call).
        params: Validated physical parameters.
        seed: Seed for the law's random generator.

    Returns:
        A state dict with ``rng``, ``a_re``, ``a_im`` and ``power``.
    """
    if "rng" in state_values:
        return dict(state_values)
    rng = np.random.default_rng(seed)
    scale = params["sigma_w"] / math.sqrt(4.0 * params["lam"])
    start = rng.standard_normal(2) * scale
    return {
        "rng": rng,
        "a_re": float(start[0]),
        "a_im": float(start[1]),
        "power": 0.0,
        "step": 0,
    }


def wake_mode_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Advance the shedding mode one step and publish its noisy observations.

    The physical input is ``u = u_max * cmd`` (``cmd`` the normalized actuator
    command, clamped to ``[-1, 1]`` upstream, so ``|u| <= u_max`` is a hard
    bound); its average power ``<u^2>`` is an exponential moving average of
    ``u^2`` with time constant ``power_tau_s``, which raises the decay rate to
    ``lam_A = lam + beta*<u^2>``. The mode is then advanced by one exact
    zero-order-hold step and observed as ``drag = |a|^2 + sigma_nu*N(0,1)`` and
    ``flow = (Re a, Im a) + sigma_nu*CN(0,1)``. Observations are emitted from
    the very first call (the stationary draw), never ``None``.

    ``sim_params`` keys (with defaults):
        actuator_key: which actuator to read (default: the sole pushed key).
        omega_s: shedding angular frequency, rad/s (default ``2*pi``).
        lam: natural decay rate of the mode (default ``0.05*2*pi``).
        beta: power-dependent damping (default 0.1).
        sigma_w: process-noise intensity (default 0.05).
        sigma_nu: observation-noise intensity (default 0.01).
        u_max: physical scale of the normalized command (default 2.0).
        power_tau_s: averaging window for ``<u^2>`` in seconds (default 2.0).
        update_hz: channel update rate, i.e. the time base (default 30.0).
        seed: seed of the law's random generator (default 0).
        drag_key: sensor topic for the drag channel (default ``"drag"``).
        flow_key: sensor topic for the flow channel (default ``"flow"``).

    Args:
        sim_params: Tuning knobs for the law (the keys documented above).
        actuator_values: Latest actuator commands keyed by actuator name; a
            missing or ``None`` command is read as ``u = 0``.
        sensor_values: Current sensor readings (unused; present for the
            ``UpdateStateFn`` signature).
        state_values: Persistent law state across updates, holding the seeded
            generator ``rng``, the mode components ``a_re``/``a_im``, the
            averaged power ``power`` and the ``step`` counter.

    Returns:
        A ``(sensor_values, state_values)`` tuple: the first maps ``drag_key``
        to the noisy normalized drag (a float) and ``flow_key`` to the noisy
        mode as a ``float64`` array of shape ``(2,)``; the second is the law
        state advanced by one step.

    Raises:
        ValueError: If a parameter is out of range (see ``_checked_params``).
    """
    params = _checked_params(sim_params)
    state = _init_state(state_values, params, int(sim_params.get("seed", 0)))
    rng: np.random.Generator = state["rng"]
    sigma_nu = params["sigma_nu"]

    # Observe the current mode before advancing: sample k reports a(t_k).
    amplitude = complex(state["a_re"], state["a_im"])
    drag = abs(amplitude) ** 2 + sigma_nu * float(rng.standard_normal())
    flow_noise = rng.standard_normal(2) * (sigma_nu / math.sqrt(2.0))
    flow = np.array(
        [amplitude.real + flow_noise[0], amplitude.imag + flow_noise[1]],
        dtype=np.float64,
    )

    # Effective decay from the running input power, frozen over the step.
    u = params["u_max"] * _read_command(sim_params, actuator_values)
    h = 1.0 / params["update_hz"]
    decay = (
        math.exp(-h / params["power_tau_s"])
        if params["power_tau_s"] > 0.0
        else 0.0
    )
    power = decay * float(state["power"]) + (1.0 - decay) * u * u
    lam_a = params["lam"] + params["beta"] * power

    # Exact zero-order-hold step of the linear SDE (drift is never 0: lam > 0).
    drift = -lam_a + 1j * params["omega_s"]
    phi = np.exp(drift * h)
    gamma = (phi - 1.0) / drift
    # Circular complex noise: the per-component variance carries a /4, not a
    # /2 -- the total variance is sigma_w^2 (1 - e^{-2 lam_A h}) / (2 lam_A).
    noise_scale = params["sigma_w"] * math.sqrt(
        (1.0 - math.exp(-2.0 * lam_a * h)) / (4.0 * lam_a)
    )
    step_noise = rng.standard_normal(2) * noise_scale
    advanced = (
        phi * amplitude
        + gamma * (2.0 * u)
        + complex(step_noise[0], step_noise[1])
    )

    new_state = {
        "rng": rng,
        "a_re": float(advanced.real),
        "a_im": float(advanced.imag),
        "power": float(power),
        "step": int(state.get("step", 0)) + 1,
    }
    sensors = {
        str(sim_params.get("drag_key", "drag")): float(drag),
        str(sim_params.get("flow_key", "flow")): flow,
    }
    return sensors, new_state
