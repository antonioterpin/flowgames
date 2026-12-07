"""Physical and command-causality contracts for channel-flow tracking."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from flowgames.sim_water_channel.channel_tracking import (
    Channel,
    ChannelConfig,
    channel_tracking_law,
)


def parameters(**kwargs):
    """Use a small resolved grid for analytical behavior tests."""
    return replace(
        ChannelConfig(
            modes=12, depth_modes=4, horizon=0.2, target_switch_range=None
        ),
        **kwargs,
    )


def test_modal_decay_and_material_displacement():
    """Unforced modes decay and integrate according to viscous diffusion."""
    model = Channel(parameters(base_pressure=0))
    state = np.zeros_like(model.decay)
    state[3] = 0.03
    final, displacement, trace = model.interval(state, np.zeros(20), 0)
    duration = model.config.cadence
    np.testing.assert_allclose(final, state * np.exp(-model.decay * duration))
    np.testing.assert_allclose(
        displacement, state * (-np.expm1(-model.decay * duration)) / model.decay
    )
    assert np.isfinite(
        trace
    ).all(), "Resolved decay must give finite tracking errors"


def test_pressure_flow_stays_at_equilibrium():
    """Persistent pressure maintains the initial unactuated flow."""
    model = Channel(parameters())
    initial = model.initial(5)
    final, displacement, _ = model.interval(initial, np.zeros(20), 0)
    np.testing.assert_allclose(final, initial, atol=1e-17)
    np.testing.assert_allclose(
        displacement, initial * model.config.cadence, atol=1e-17
    )
    assert (
        model.rms(final) > 0
    ), "Pressure-driven flow must not decay without actuation"


def test_no_slip_and_profile_partition():
    """The basis enforces walls and the actuator profiles partition unity."""
    model = Channel(parameters())
    y = np.linspace(0, model.config.length, 129)
    np.testing.assert_allclose(model.profiles(y).sum(axis=1), 1)
    np.testing.assert_allclose(
        model.basis([0, model.config.length]), 0, atol=1e-14
    )
    np.testing.assert_allclose(model.feedback(np.ones(129)), np.ones(20))
    target = model.target_profile([model.config.length / 2])
    np.testing.assert_allclose(target, model.target_speed(0))
    assert (
        model.tracking_rms(model.unit_target_state * model.target_speed(0))
        < 1e-15
    ), "An exact target has zero tracking error"
    wall = replace(model.config, observation_depth_fraction=1 - 1e-12)
    assert (
        Channel(wall).rms(model.initial(0)) < 1e-10
    ), "Velocity vanishes at the depth wall"


@pytest.mark.parametrize("tau", [0, 0.1])
def test_actuator_lag_integrates_command(tau):
    """Substep-average commands preserve the analytical lag integral."""
    model = Channel(parameters(actuator_tau=tau))
    start = np.linspace(-0.01, 0.01, 20)
    command = -start
    means, final = model.actuator_interval(start, command)
    duration = model.config.cadence
    expected = (
        command
        if tau == 0
        else command + np.exp(-duration / tau) * (start - command)
    )
    integral = (
        duration * command
        if tau == 0
        else duration * command
        + tau * (-np.expm1(-duration / tau)) * (start - command)
    )
    np.testing.assert_allclose(final, expected)
    np.testing.assert_allclose(means.sum(axis=0) * model.config.dt, integral)


def test_switch_is_reproducible_and_control_aligned():
    """A seeded target switch occurs on the requested control grid."""
    config = parameters(horizon=1, target_switch_range=(0.2, 0.8))
    models = [Channel(config, seed=seed) for seed in range(5)]
    times = [m.target_switch_time for m in models]
    assert (
        len(set(times)) > 1
    ), "Different episode seeds must randomize the transition"
    assert (
        Channel(config, seed=2).target_switch_time == times[2]
    ), "A seed must reproduce its target schedule"
    for model in models:
        time = model.target_switch_time
        assert time is not None, "A switch interval must produce a transition"
        assert (
            0.2 <= time <= 0.8
        ), "The transition stays within configured bounds"
        np.testing.assert_allclose(
            time / config.cadence, round(time / config.cadence)
        )
        np.testing.assert_allclose(
            model.target_speed([time - config.cadence, time]),
            config.target_speeds,
        )
    model = Channel(parameters(target_speeds=()))
    np.testing.assert_allclose(
        model.target_speed([0, 0.2]), model.config.target_center_speed
    )
    model = Channel(parameters(target_period=0.1))
    np.testing.assert_allclose(
        model.target_speed([0, 0.1, 0.2]), [0.015, 0.001, 0.015]
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"dt": 0}, "positive"),
        ({"modes": 2.5}, "positive"),
        ({"actuator_tau": -1}, "Forcing"),
        ({"base_pressure": np.nan}, "Forcing"),
        ({"observation_depth_fraction": 0}, "Forcing"),
        ({"cadence": 0.051}, "whole simulation"),
        ({"horizon": 0.175}, "whole control"),
        ({"target_speeds": (-1,)}, "Targets"),
        ({"target_period": 0.17}, "Targets"),
        ({"target_switch_range": (0.1, 0.2)}, "switch"),
    ],
)
def test_rejects_unresolved_or_unphysical_configuration(changes, match):
    """Invalid scales and unresolved control intervals fail early."""
    with pytest.raises(ValueError, match=match):
        parameters(**changes)


def test_law_aligns_displacement_particles_and_indexed_commands():
    """Each accepted command advances one image pair and wraps tracers in x."""
    config = parameters(local_count=3)
    raw = dict(
        task=asdict(config),
        seed=3,
        image_size=32,
        particle_count=5,
        bounds=(0.05,) * 3,
        action_topic="force",
        scene_topic="scene",
    )
    output, state = channel_tracking_law(raw, {}, {}, {})
    scene = output["scene"]
    model = state["model"]
    expected = model.basis(
        np.arange(32) * config.length / 32
    ) @ model.observed_modes(model.initial(3))
    np.testing.assert_allclose(
        scene["truth"][..., 0],
        np.broadcast_to(
            (expected * config.cadence * 32 / config.length)[:, None], (32, 32)
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(scene["truth"][..., 1], 0)
    np.testing.assert_array_equal(
        scene["particles0"][:, 1], scene["particles1"][:, 1]
    )
    output2, state2 = channel_tracking_law(
        raw, {"force": [0, 0, 0, 0]}, {}, state
    )
    np.testing.assert_array_equal(
        output2["scene"]["particles0"], scene["particles1"]
    )
    assert (
        state2["step"] == 1
    ), "One command must advance exactly one image pair"
    assert np.all(
        (state2["particles"] >= 0) & (state2["particles"] < config.length)
    ), "Periodic tracers must remain in the channel image"
    for command in ([0, 0, 0, 0], [1, 1, 0, 0], [1, np.nan, 0, 0], [1, 0]):
        with pytest.raises(ValueError, match="next pair index and bounded"):
            channel_tracking_law(raw, {"force": command}, {}, state2)
    with pytest.raises(ValueError, match="finite command"):
        model.interval(state["fluid"], np.full(3, np.nan), 0)
