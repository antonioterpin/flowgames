"""Quieting physics driven through the core simulated water channel."""

import gc
import weakref
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.quieting.config import load_study
from flowgames.sim_water_channel.channel import SimWaterChannel
from flowgames.sim_water_channel.quieting import Solver, quieting_law


def channel() -> SimWaterChannel:
    """Build a small seeded physical channel with two force inputs."""
    study = load_study(Path("src/experiments/quieting/configs/nominal.yaml"))
    task = replace(
        study.task,
        grid=32,
        fine_mode=4,
        dt=0.01,
        cadence=0.02,
        horizon=0.04,
        initial_broad=0.1,
    )
    return SimWaterChannel(
        quieting_law,
        {
            "task": asdict(task),
            "seed": 10,
            "image_size": 32,
            "particle_count": 40,
            "bounds": study.controller.bounds,
            "action_topic": "force",
            "scene_topic": "scene",
        },
        ["scene"],
    )


def test_command_intervals_and_reset() -> None:
    """Commands advance physical time once; reset replays the initial pair."""
    sim = channel()
    sim.update_state()
    initial = sim.get_sensor_value("scene")
    sim.set_actuators({"force": np.array([0, -0.06, 0.04])})
    first = sim.get_sensor_value("scene")
    sim.set_actuators({"force": np.array([1, 0.06, -0.04])})
    second = sim.get_sensor_value("scene")
    assert (initial["step"], first["step"], second["step"]) == (
        0,
        1,
        2,
    ), "Advance exactly one interval per action"
    np.testing.assert_allclose(first["rms"][-1], second["rms"][0])
    assert not np.array_equal(
        initial["truth"], first["truth"]
    ), "Actuation changes material displacement"
    sim.reset()
    sim.update_state()
    replay = sim.get_sensor_value("scene")
    for name in ("particles0", "particles1", "truth", "velocity", "rms"):
        np.testing.assert_array_equal(initial[name], replay[name])


@pytest.mark.parametrize(
    "action", [[1, 0, 0], [0, 100, 0], [0, float("nan"), 0]]
)
def test_invalid_action_does_not_advance(action: list[float]) -> None:
    """Out-of-order, unbounded and nonfinite commands leave physics intact."""
    sim = channel()
    sim.update_state()
    initial = sim.get_sensor_value("scene")
    with pytest.raises(ValueError, match="command"):
        sim.set_actuators({"force": np.array(action)})
    assert (
        sim.get_sensor_value("scene") is initial
    ), "Reject invalid commands before integration"


def test_discarded_solvers_release_compiled_state() -> None:
    """Finishing a rollout releases every compiled method's solver owner."""
    task = replace(
        load_study(Path("src/experiments/quieting/configs/nominal.yaml")).task,
        grid=32,
        fine_mode=4,
        dt=0.01,
        cadence=0.02,
        horizon=0.04,
    )
    refs = []
    for _ in range(3):
        solver = Solver(task, task.centers[0], image_size=32)
        refs.append(weakref.ref(solver))
        state = solver.initial(0.1, 0.01)
        velocity = solver.velocity(state)
        outputs = (
            solver.window_epe(velocity[None], velocity),
            solver.feedback(velocity),
            solver.rms(state),
            solver.step(state, jnp.zeros(2), task.nu),
            solver.interval(state, jnp.zeros((2, 2)), jnp.zeros(2), task.nu),
        )
        jax.block_until_ready(outputs)
        del solver, state, velocity, outputs
    gc.collect()
    assert all(
        ref() is None for ref in refs
    ), "Collect completed solvers without clearing global JAX caches"


def test_live_solver_reuses_step_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving JIT ownership must preserve reuse within a live rollout."""
    traces = []
    original = Solver._rhs

    def rhs(self, *args):
        traces.append(None)
        return original(self, *args)

    monkeypatch.setattr(Solver, "_rhs", rhs)
    task = replace(
        load_study(Path("src/experiments/quieting/configs/nominal.yaml")).task,
        grid=32,
        fine_mode=4,
    )
    solver = Solver(task, task.centers[0], image_size=32)
    state = solver.initial(0.1, 0.01)
    first = solver.step(state, jnp.zeros(2), task.nu)
    jax.block_until_ready(first)
    initial_traces = len(traces)
    assert initial_traces > 0, "The first step must trace the integrator"
    for _ in range(3):
        state = solver.step(state, jnp.zeros(2), task.nu)
        jax.block_until_ready(state)
    assert (
        len(traces) == initial_traces
    ), "Reuse the compiled step across commands"
