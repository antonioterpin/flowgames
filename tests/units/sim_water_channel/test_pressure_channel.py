"""Physical and integration invariants for the pressure-driven channel."""

from dataclasses import replace

import numpy as np

from flowgames.sim_water_channel.pressure_channel import Channel, ChannelConfig


def test_constant_pressure_matches_modal_solution_and_displacement():
    """Constant forcing has an analytic velocity and displacement solution."""
    model = Channel(ChannelConfig(pulse_starts=()))
    c = model.config
    initial = model.initial(10)
    state, displacement, trace = model.interval(
        initial, np.zeros(c.local_count + 1), 0, np.empty((0, 3))
    )
    decay = np.exp(-model.decay * c.cadence)
    phi = (1 - decay) / model.decay
    force = c.base_pressure * model.uniform
    np.testing.assert_allclose(state, decay * initial + phi * force, atol=1e-14)
    np.testing.assert_allclose(
        displacement,
        phi * initial + (c.cadence - phi) / model.decay * force,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        model.basis([0, c.length]) @ state, 0, atol=1e-14
    )
    assert trace[0] == model.rms(
        initial
    ), "Trace must start at the incoming state"
    assert trace[-1] == model.rms(state), "Trace must end at the advanced state"


def test_array_authority_and_representable_distortion():
    """Local limits permit weak compensation but prevent strong compensation."""
    model = Channel(ChannelConfig())
    y = np.linspace(0, model.config.length, 4096)
    profiles = model.profiles(y)
    np.testing.assert_allclose(profiles.sum(axis=1), 1)
    assert np.all(profiles >= 0), "Local profile weights must be nonnegative"
    q = profiles @ model.mismatch_coefficients
    assert abs(np.trapezoid(q, y)) < 1e-6, "Distortion must have zero mean"
    np.testing.assert_allclose(np.trapezoid(q * q, y), 1, rtol=2e-6)
    broad = 0.1
    local = -broad * model.config.coupling * model.mismatch_coefficients
    total = model.force_modes @ np.r_[broad, local]
    np.testing.assert_allclose(total, broad * model.uniform, atol=1e-15)
    assert max(abs(local)) < 0.08, "Weak forcing must be cancellable"
    assert (
        max(abs(local)) * 6 > 0.08
    ), "Strong forcing must exceed local authority"


def test_pressure_reproducibility_and_step_convergence():
    """Seeds reproduce pulse schedules and time refinement converges."""
    config = ChannelConfig()
    model = Channel(config)
    schedule = model.schedule(100)
    np.testing.assert_array_equal(schedule, model.schedule(100))
    assert not np.array_equal(
        schedule, model.schedule(101)
    ), "Different seeds must vary pulses"
    time = schedule[0, 0] + 0.2
    states = []
    for dt in (0.02, 0.01, 0.005):
        model = Channel(replace(config, dt=dt))
        state, _, _ = model.interval(
            model.initial(10), np.zeros(33), time, schedule
        )
        states.append(state)
    assert np.linalg.norm(states[1] - states[2]) < 0.3 * np.linalg.norm(
        states[0] - states[1]
    ), "Step refinement must converge"


def test_actuator_lag_integrates_command_step():
    """Applied command means integrate the exponential actuator response."""
    model = Channel(ChannelConfig(actuator_tau=0.05))
    start = np.linspace(-1, 1, 33)
    target = np.linspace(2, -2, 33)
    means, end = model.actuator_interval(start, target)
    c = model.config
    factor = np.exp(-c.cadence / c.actuator_tau)
    np.testing.assert_allclose(end, target + factor * (start - target))
    np.testing.assert_allclose(
        means.sum(axis=0) * c.dt,
        target * c.cadence + c.actuator_tau * (1 - factor) * (start - target),
        atol=1e-15,
    )
    assert np.all(means >= np.minimum(start, target)), "Lag must not undershoot"
    assert np.all(means <= np.maximum(start, target)), "Lag must not overshoot"


def test_quadratic_loss_dissipates_energy_and_converges():
    """Nonlinear loss removes energy with second-order convergence."""
    config = ChannelConfig(
        modes=128,
        quadratic_drag=1,
        base_pressure=0,
        pulse_starts=(),
        preparation=0.1,
    )
    initial = np.zeros(config.modes)
    initial[:5] = [2, -0.5, 0.2, 0, 0.1]
    states, displacements = [], []
    for dt in (0.01, 0.005, 0.0025):
        model = Channel(replace(config, dt=dt))
        loss = model._loss(initial)
        assert initial @ loss < 0, "Quadratic loss must remove kinetic energy"
        state, displacement, trace = model.interval(
            initial.copy(), np.zeros(33), 0, np.empty((0, 3))
        )
        assert np.all(
            np.diff(trace) < 0
        ), "Unforced flow must decay monotonically"
        states.append(state)
        displacements.append(displacement)
    for values in (states, displacements):
        ratio = np.linalg.norm(values[1] - values[2]) / np.linalg.norm(
            values[0] - values[1]
        )
        assert (
            ratio < 0.3
        ), "Velocity and integrated displacement need second-order convergence"
