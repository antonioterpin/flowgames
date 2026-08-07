"""The wake-mode law reproduces the closed forms of the model it implements.

``wake_mode_law`` integrates the minimal wake model of Terpin & D'Andrea 2026
(Example 2.1): a complex shedding-mode amplitude ``a`` driven by

    da = (-lam - beta*<u^2> + 1j*omega_s) a dt + u_env dt + sigma_w dW,

with normalized drag ``|a|^2`` and two noisy observation channels. Every test
below is anchored to a closed form of that model -- the resonant amplitude
``A/lam_A``, the stationary drag ``sigma_w^2/(2 lam)``, the exact
zero-order-hold step, the per-component noise scaling, and the deceptive
transient of Prop. 2.2 -- so a drift in the discretization, in the noise
scaling or in the analytic-signal forcing convention fails a test rather than
silently changing the physics. Everything is pure-function and seeded.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from flowgames.sim_water_channel.rpc import (
    ChannelStateClient,
    ChannelStateServer,
)
from flowgames.sim_water_channel.wake_mode import wake_mode_law

_HZ = 30.0
_H = 1.0 / _HZ
_OMEGA_S = 2.0 * math.pi
_LAM = 0.05 * _OMEGA_S
_KEY = "cylinder"


def _params(**overrides: Any) -> dict[str, Any]:
    """Build a law parameter dict on top of the test defaults.

    Args:
        **overrides: Parameter keys to replace in the returned dict.

    Returns:
        A ``sim_params`` dict for ``wake_mode_law``.
    """
    params: dict[str, Any] = {
        "actuator_key": _KEY,
        "omega_s": _OMEGA_S,
        "lam": _LAM,
        "beta": 0.1,
        "sigma_w": 0.0,
        "sigma_nu": 0.0,
        "u_max": 1.0,
        "power_tau_s": 2.0,
        "update_hz": _HZ,
        "seed": 0,
    }
    params.update(overrides)
    return params


def _run(
    params: dict[str, Any], commands: Sequence[float | None]
) -> tuple[np.ndarray, np.ndarray]:
    """Drive the law with a command sequence and collect both sensors.

    Args:
        params: ``sim_params`` for the law.
        commands: Per-step normalized commands; ``None`` pushes a missing
            actuator value.

    Returns:
        A ``(drag, amplitude)`` tuple: the ``drag`` samples as a float array
        and the ``flow`` samples as a complex array ``Re a + 1j Im a``.
    """
    state: dict[str, Any] = {}
    drag: list[float] = []
    flow: list[complex] = []
    for cmd in commands:
        actuators = {_KEY: None if cmd is None else [float(cmd)]}
        sensors, state = wake_mode_law(params, actuators, {}, state)
        drag.append(float(sensors["drag"]))
        values = np.asarray(sensors["flow"], dtype=float)
        flow.append(complex(values[0], values[1]))
    return np.array(drag), np.array(flow)


def _tone(amplitude: float, n_steps: int, u_max: float = 1.0) -> list[float]:
    """Sample a resonant cosine tone as a normalized command sequence.

    Args:
        amplitude: Physical tone amplitude ``A``.
        n_steps: Number of samples.
        u_max: Input scale the law multiplies the command by.

    Returns:
        The commands ``(A/u_max) cos(omega_s t_k)``.
    """
    times = np.arange(n_steps) * _H
    return list((amplitude / u_max) * np.cos(_OMEGA_S * times))


def test_resonant_tone_reaches_closed_form_amplitude() -> None:
    """A noise-free resonant tone drives |a| to A/lam_A (drag A^2/lam_A^2)."""
    amplitude, beta = 1.0, 0.1
    lam_a = _LAM + beta * amplitude**2 / 2.0
    n_steps = int(30.0 * _HZ)
    drag, flow = _run(_params(beta=beta), _tone(amplitude, n_steps, u_max=1.0))
    # Average over the last 10 full tone periods: an integer number of
    # periods cancels both the O(lam_A/omega_s) counter-rotating ripple of
    # the analytic-signal convention and the residual ripple of the power
    # EMA, which are the only deviations from the closed form here.
    tail = int(10.0 * _HZ)
    mean_abs = float(np.mean(np.abs(flow[-tail:])))
    mean_drag = float(np.mean(drag[-tail:]))
    assert mean_abs == pytest.approx(
        amplitude / lam_a, rel=0.05
    ), f"Expected |a| ~ {amplitude / lam_a}, got {mean_abs}"
    assert mean_drag == pytest.approx(
        amplitude**2 / lam_a**2, rel=0.05
    ), f"Expected drag ~ {amplitude**2 / lam_a**2}, got {mean_drag}"


def test_zero_input_stationary_drag_matches_theory() -> None:
    """With no input the drag averages to sigma_w^2/(2 lam) and E[a] is 0."""
    sigma_w = 0.5
    n_steps = 40_000
    drag, flow = _run(_params(sigma_w=sigma_w, seed=7), [0.0] * n_steps)
    expected = sigma_w**2 / (2.0 * _LAM)
    assert float(np.mean(drag)) == pytest.approx(
        expected, rel=0.1
    ), f"Expected stationary drag ~ {expected}, got {float(np.mean(drag))}"
    # The mode is zero-mean; its sample mean is O(sqrt(V / n_effective)).
    assert abs(complex(np.mean(flow))) < 0.1 * math.sqrt(
        expected
    ), f"Expected E[a] ~ 0, got {complex(np.mean(flow))}"


def test_forcing_and_transition_match_exact_discretization() -> None:
    """Two noise-free steps reproduce Gamma*(2u) and phi*a + Gamma*(2u)."""
    # sigma_w = 0 makes the stationary initial draw exactly a(0) = 0, so the
    # first two samples expose Gamma and phi separately.
    beta, u_cmd = 0.0, 0.4
    _, flow = _run(_params(beta=beta), [u_cmd] * 3)
    drift = -_LAM + 1j * _OMEGA_S
    phi = np.exp(drift * _H)
    gamma = (phi - 1.0) / drift
    expected_1 = gamma * (2.0 * u_cmd)
    expected_2 = phi * expected_1 + gamma * (2.0 * u_cmd)
    assert flow[0] == pytest.approx(
        0.0, abs=1e-12
    ), f"Expected a(0) = 0 without process noise, got {flow[0]}"
    assert flow[1] == pytest.approx(
        expected_1, abs=1e-12
    ), f"Expected a(1) = {expected_1}, got {flow[1]}"
    assert flow[2] == pytest.approx(
        expected_2, abs=1e-12
    ), f"Expected a(2) = {expected_2}, got {flow[2]}"


def _first_two_samples(sigma_w: float, n_draws: int) -> np.ndarray:
    """Collect the first two amplitudes for many independent seeds.

    Args:
        sigma_w: Process-noise intensity.
        n_draws: Number of seeds.

    Returns:
        A complex array of shape ``(n_draws, 2)``.
    """
    return np.array(
        [
            _run(_params(sigma_w=sigma_w, seed=seed), [0.0, 0.0])[1]
            for seed in range(n_draws)
        ]
    )


def test_stationary_init_per_component_std() -> None:
    """a(0) is drawn from CN(0, sigma_w^2/(2 lam)): components ~ N(0, .../4)."""
    sigma_w, n_draws = 0.5, 2000
    samples = _first_two_samples(sigma_w, n_draws)[:, 0]
    expected = sigma_w / math.sqrt(4.0 * _LAM)
    for name, values in (("Re", np.real(samples)), ("Im", np.imag(samples))):
        std = float(np.std(values))
        assert std == pytest.approx(
            expected, rel=0.08
        ), f"Expected {name} a(0) std ~ {expected}, got {std}"


def test_process_noise_per_component_std() -> None:
    """Step noise per-component std is sigma_w sqrt((1-e^-2 lam h)/4 lam)."""
    sigma_w, n_draws = 0.5, 2000
    samples = _first_two_samples(sigma_w, n_draws)
    phi = np.exp((-_LAM + 1j * _OMEGA_S) * _H)
    residual = samples[:, 1] - phi * samples[:, 0]
    # The /4 (not /2) is the per-component variance of a CIRCULAR complex
    # Gaussian: getting it wrong doubles the stationary drag.
    expected = sigma_w * math.sqrt(
        (1.0 - math.exp(-2.0 * _LAM * _H)) / (4.0 * _LAM)
    )
    for name, values in (
        ("Re", np.real(residual)),
        ("Im", np.imag(residual)),
    ):
        std = float(np.std(values))
        assert std == pytest.approx(
            expected, rel=0.08
        ), f"Expected {name} step-noise std ~ {expected}, got {std}"


def test_drag_statistics_are_phase_blind() -> None:
    """With no input the drag statistics do not depend on omega_s."""
    # Phase blindness is distributional, not pathwise: the lab-frame update
    # rotates the state before adding the (circular) noise, so a different
    # omega_s reshuffles the phase of each realization while leaving every
    # moment of |a|^2 unchanged.
    sigma_w, n_steps = 0.5, 20_000
    stats = []
    for omega_s in (_OMEGA_S, 3.0 * _OMEGA_S):
        drag, _ = _run(
            _params(sigma_w=sigma_w, omega_s=omega_s, seed=3),
            [0.0] * n_steps,
        )
        stats.append((float(np.mean(drag)), float(np.std(drag))))
    expected = sigma_w**2 / (2.0 * _LAM)
    for mean, std in stats:
        assert mean == pytest.approx(
            expected, rel=0.1
        ), f"Expected mean drag ~ {expected}, got {mean}"
    # Tolerances are set by the Monte-Carlo error of a finite record (the
    # drag decorrelates on 1/(2 lam) ~ 1.6 s, so 20k samples at 30 Hz carry
    # only ~600 effective ones), not by the invariance itself.
    assert stats[0][0] == pytest.approx(
        stats[1][0], rel=0.1
    ), f"Mean drag differs across omega_s: {stats}"
    assert stats[0][1] == pytest.approx(
        stats[1][1], rel=0.2
    ), f"Drag spread differs across omega_s: {stats}"


def test_u_max_scales_the_physical_input() -> None:
    """u_max scales the command; the same physical input gives the same run."""
    n_steps = 200
    drag_a, flow_a = _run(
        _params(u_max=1.0, sigma_w=0.2, seed=5), _tone(1.0, n_steps, 1.0)
    )
    drag_b, flow_b = _run(
        _params(u_max=2.0, sigma_w=0.2, seed=5), _tone(1.0, n_steps, 2.0)
    )
    np.testing.assert_allclose(
        drag_a,
        drag_b,
        rtol=1e-12,
        atol=0.0,
        err_msg="u_max * cmd must define the run, not u_max or cmd alone",
    )
    np.testing.assert_allclose(flow_a, flow_b, rtol=1e-12, atol=0.0)


def test_out_of_range_command_stays_well_defined() -> None:
    """Commands outside [-1, 1] are the actuator's problem, not the law's."""
    # The actuator layer clamps to [-1, 1]; the law must still be finite so a
    # misconfigured pipeline fails loudly downstream, not with NaNs here.
    drag, flow = _run(_params(sigma_w=0.1, seed=1), [5.0] * 50)
    assert np.all(np.isfinite(drag)), f"Non-finite drag: {drag}"
    assert np.all(np.isfinite(flow)), f"Non-finite flow: {flow}"


def _ensemble_mean_drag(
    params: dict[str, Any], commands: list[float], n_seeds: int
) -> np.ndarray:
    """Average the drag record over independent seeds.

    Args:
        params: ``sim_params`` for the law (``seed`` is overridden).
        commands: Command sequence replayed for every seed.
        n_seeds: Number of independent realizations.

    Returns:
        The per-step ensemble mean drag.
    """
    runs = [
        _run({**params, "seed": seed}, list(commands))[0]
        for seed in range(n_seeds)
    ]
    return np.mean(np.array(runs), axis=0)


def test_deceptive_transient_dips_then_recovers() -> None:
    """Prop. 2.2: the mean drag change dips below 0 before rising above it."""
    # Parameters chosen so the deceptive dip is resolvable at 30 Hz: the
    # depth of the dip scales with D_loss/P, which the spec's illustrative
    # defaults make ~1e-4 (invisible). Here lam_A = 3 lam and D_loss/P ~ 0.6.
    amplitude, beta, sigma_w = 1.0, 4.0 * _LAM, 0.8
    lam_a = _LAM + beta * amplitude**2 / 2.0
    power = amplitude**2 / lam_a**2
    d_loss = sigma_w**2 * beta * amplitude**2 / (4.0 * _LAM * lam_a)
    assert (
        power > d_loss
    ), f"Prop. 2.2 needs P > D_loss, got P={power}, D_loss={d_loss}"
    t_star = math.log((power + d_loss) / (power - d_loss)) / lam_a

    n_steps = math.ceil(3.0 * t_star * _HZ) + 1
    params = _params(
        beta=beta,
        sigma_w=sigma_w,
        sigma_nu=0.01,
        # The power EMA must track <u^2> fast compared with 1/lam_A, else it
        # smears the very transient under test.
        power_tau_s=0.1,
    )
    mean_drag = _ensemble_mean_drag(
        params, _tone(amplitude, n_steps, 1.0), n_seeds=200
    )
    change = mean_drag - sigma_w**2 / (2.0 * _LAM)
    # Smooth over one full period of the 2*omega_s counter-rotating ripple,
    # whose amplitude (~15% of P) would otherwise swamp the dip. Sample i of
    # the smoothed record is centred at t = (i + (window-1)/2)/update_hz.
    window = round(math.pi / _OMEGA_S * _HZ)
    smoothed = np.convolve(change, np.ones(window) / window, mode="valid")
    times = (np.arange(len(smoothed)) + (window - 1) / 2.0) / _HZ

    grid = np.arange(n_steps) / _HZ
    theory = power * (1.0 - np.exp(-lam_a * grid)) ** 2 - d_loss * (
        1.0 - np.exp(-2.0 * lam_a * grid)
    )
    theory_dip = float(
        np.min(np.convolve(theory, np.ones(window) / window, mode="valid"))
    )
    dip = float(np.min(smoothed))
    end = float(smoothed[-1])
    # The realised dip is a fraction shallower than the closed form because
    # the causal power EMA ramps <u^2> up over ~power_tau_s instead of
    # switching it on; it must still be unmistakably negative and bracketed
    # by the closed-form depth.
    assert (
        1.5 * theory_dip < dip < 0.4 * theory_dip
    ), f"Expected a deceptive dip near {theory_dip}, got {dip}"
    assert end > 0.2, f"Expected recovery well above 0 by 3*T*, got {end}"
    assert (
        times[int(np.argmin(smoothed))] < t_star
    ), f"The dip must precede the crossing at T* = {t_star}"


def test_law_is_deterministic_and_state_round_trips() -> None:
    """Same seed and inputs give identical records; state deep-copies."""
    commands = _tone(1.0, 60, 1.0)
    params = _params(sigma_w=0.3, sigma_nu=0.02, seed=11)
    drag_a, flow_a = _run(params, commands)
    drag_b, flow_b = _run(params, commands)
    np.testing.assert_array_equal(
        drag_a, drag_b, err_msg="Same seed must replay the same drag record"
    )
    np.testing.assert_array_equal(flow_a, flow_b)

    state: dict[str, Any] = {}
    for cmd in commands[:5]:
        _, state = wake_mode_law(params, {_KEY: [cmd]}, {}, state)
        state = copy.deepcopy(state)
    sensors, _ = wake_mode_law(params, {_KEY: [0.0]}, {}, state)
    assert set(sensors) == {
        "drag",
        "flow",
    }, f"Unexpected sensor topics after a deepcopy round-trip: {set(sensors)}"


def test_contract_tolerates_missing_actuator_values() -> None:
    """A None/absent command means u = 0 and still publishes both sensors."""
    params = _params(sigma_w=0.2, seed=2)
    drag_none, flow_none = _run(params, [None] * 20)
    drag_zero, flow_zero = _run(params, [0.0] * 20)
    np.testing.assert_allclose(
        drag_none,
        drag_zero,
        rtol=1e-12,
        atol=0.0,
        err_msg="A missing actuator value must be treated as u = 0",
    )
    np.testing.assert_allclose(flow_none, flow_zero, rtol=1e-12, atol=0.0)

    sensors, _ = wake_mode_law(params, {}, {}, {})
    assert set(sensors) == {
        "drag",
        "flow",
    }, f"Expected exactly the drag and flow topics, got {set(sensors)}"
    assert isinstance(
        sensors["drag"], float
    ), f"drag must be a plain float, got {type(sensors['drag'])}"
    flow = sensors["flow"]
    assert isinstance(flow, np.ndarray), f"flow must be an array, got {flow}"
    assert flow.shape == (
        2,
    ), f"flow must be a (2,) array, got shape {flow.shape}"
    assert flow.dtype == np.float64, f"flow must be float64, got {flow.dtype}"


def test_sensor_topics_are_configurable() -> None:
    """The published sensor names follow drag_key/flow_key."""
    params = _params(drag_key="wake_drag", flow_key="wake_flow")
    sensors, _ = wake_mode_law(params, {_KEY: [0.0]}, {}, {})
    assert set(sensors) == {
        "wake_drag",
        "wake_flow",
    }, f"Expected the configured sensor topics, got {set(sensors)}"


def test_sensors_survive_the_channel_rpc(
    pick_free_port: Callable[[], int],
) -> None:
    """Both channels cross the RPC boundary as plain floats/float arrays."""
    # The mode is complex internally; nothing complex may reach the wire.
    server = ChannelStateServer(
        update_state_fn=wake_mode_law,
        sim_params=_params(sigma_w=0.2, seed=4),
        sensor_topics=["drag", "flow"],
        port=pick_free_port(),
        # One law call per push: this checks the wire format of a single
        # update, not the pacing.
        advance_on_push=True,
    )
    server.start()
    client = ChannelStateClient(f"127.0.0.1:{server.port}")
    try:
        client.set_actuators({_KEY: [0.5]})
        state = client.get_state()
    finally:
        client.close()
        server.close()
    assert set(state) == {"drag", "flow"}, f"Unexpected topics: {set(state)}"
    assert isinstance(
        float(state["drag"]), float
    ), f"drag did not survive the RPC as a float: {state['drag']!r}"
    flow = np.asarray(state["flow"])
    assert flow.shape == (
        2,
    ), f"flow did not survive the RPC as a (2,) array: {flow!r}"
    assert (
        flow.dtype == np.float64
    ), f"flow did not survive the RPC as float64: {flow.dtype}"


@pytest.mark.parametrize(
    "overrides",
    [
        {"lam": 0.0},
        {"lam": -1.0},
        {"beta": -0.1},
        {"u_max": 0.0},
        {"sigma_w": -1.0},
        {"sigma_nu": -1.0},
        {"update_hz": 0.0},
    ],
)
def test_invalid_parameters_raise(overrides: dict[str, Any]) -> None:
    """Nonsense rates raise instead of silently producing garbage physics."""
    with pytest.raises(ValueError, match=r"wake_mode: .* must be >"):
        wake_mode_law(_params(**overrides), {_KEY: [0.0]}, {}, {})
