"""Physical and reporting invariants of the quieting experiment."""

from dataclasses import replace
from pathlib import Path

import goggles as gg
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.quieting.config import load_study
from experiments.quieting.controller import PID
from experiments.quieting.metrics import score, summarize
from experiments.quieting.sensitivity import configure
from flowgames.sim_water_channel.quieting import Solver, sample_periodic
from flowgames.sim_water_channel.quieting_config import sample_episode

CONFIG = Path("src/experiments/quieting/configs/nominal.yaml")


def test_reference_is_stationary() -> None:
    """The maintenance force balances diffusion without actuator commands."""
    task = replace(load_study(CONFIG).task, grid=64, fine_mode=8)
    solver = Solver(task, task.centers[0])
    actual = solver.step(solver.reference_state, jnp.zeros(2), task.nu)
    np.testing.assert_allclose(actual, solver.reference_state, atol=1e-5)


def test_viscous_shear_decay() -> None:
    """A single shear mode follows its analytic viscous decay rate."""
    task = replace(
        load_study(CONFIG).task,
        grid=64,
        fine_mode=8,
        reference=0.0,
        dt=0.001,
        cadence=0.01,
        horizon=0.02,
    )
    solver = Solver(task, task.centers[0])
    state = solver.forces[1]
    actual = solver.step(state, jnp.zeros(2), 0.01)
    np.testing.assert_allclose(
        actual, state * np.exp(-0.01 * 8**2 * task.dt), atol=2e-4, rtol=1e-6
    )
    velocity = solver.velocity(actual)
    divergence = jnp.fft.ifft2(
        1j * solver.kx * jnp.fft.fft2(velocity[..., 0])
        + 1j * solver.ky * jnp.fft.fft2(velocity[..., 1])
    ).real
    assert float(jnp.max(jnp.abs(divergence))) < 1e-6, "Flow must be solenoidal"


def test_periodic_sampling() -> None:
    """Unwrapped tracer coordinates preserve periodic sampling."""
    field = jnp.arange(32, dtype=float).reshape(4, 4, 2)
    points = jnp.array([[0.2, -0.3], [7.0, 1.0]])
    np.testing.assert_allclose(
        sample_periodic(field, points),
        sample_periodic(field, points + 2 * np.pi),
        atol=1e-5,
    )


def test_capture_cost_and_paired_units() -> None:
    """Time fractions include actuator effort and use paired pp differences."""
    objective = replace(
        load_study(CONFIG).objective, tolerance=0.5, hold=1.0, effort_weight=0.1
    )
    result = score(
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.ones((2, 2)),
        1.0,
        np.ones(2),
        objective,
    )
    assert result["cost"] == pytest.approx(0.325), "Normalize by horizon"
    assert result["usable"] == pytest.approx(0.875), "Use true substep RMS"
    assert result["settled"], "Final in-band run exceeds the hold requirement"
    summary = summarize(
        {
            "reference": [result],
            "specialist0": [{**result, "cost": 0.2, "usable": 1.0}],
        }
    )
    assert summary["specialist0"]["cost_delta_pp"] == pytest.approx(
        -12.5
    ), "Cost improvement must be signed percentage points"
    assert summary["specialist0"]["usable_delta_pp"] == pytest.approx(
        12.5
    ), "Usable-time improvement must be signed percentage points"


def test_nonintegral_timing_rejected() -> None:
    """A requested cadence must not be silently rounded to PDE steps."""
    with pytest.raises(ValueError, match="cadence"):
        replace(load_study(CONFIG).task, cadence=0.1234)


def test_disjoint_splits_required(tmp_path: Path) -> None:
    """Paired episode seeds must not cross train, validation and test."""
    path = tmp_path / "overlap.yaml"
    text = CONFIG.read_text().replace("42000", "41000")
    path.write_text(text)
    with pytest.raises(ValueError, match="disjoint"):
        load_study(path)


def test_work_area_ablation_keeps_forcing_and_feedback_fixed() -> None:
    """Changing the scored area must not change the physical actuator forces."""
    study = load_study(CONFIG)
    study = replace(study, task=replace(study.task, grid=64, fine_mode=8))
    changed = configure(study, "task.window_width", study.task.window_width / 2)
    original = Solver(study.task, study.task.centers[0])
    variant = Solver(changed.task, changed.task.centers[0])
    np.testing.assert_array_equal(original.forces, variant.forces)
    np.testing.assert_array_equal(original.templates, variant.templates)
    assert (
        variant.window.shape[0] == original.window.shape[0] // 2
    ), "Only the charged work area should shrink"


def test_ideal_pair_is_material_displacement() -> None:
    """Ideal pair feedback measures integrated motion, not endpoint velocity."""
    task = replace(
        load_study(CONFIG).task,
        grid=64,
        fine_mode=4,
        nu=0.1,
        reference=0.0,
        dt=0.001,
        cadence=0.02,
        horizon=0.04,
    )
    solver = Solver(task, task.centers[0])
    state = solver.forces[1]
    positions = jnp.array([[0.0, np.pi / 8]])
    initial_speed = float(
        sample_periodic(solver.velocity(state), positions)[0, 0]
    )
    final, moved, _ = solver.interval(state, positions, jnp.zeros(2), task.nu)
    decay = task.nu * task.fine_mode**2
    expected = initial_speed * -np.expm1(-decay * task.cadence) / decay
    observed = float((moved - positions)[0, 0])
    assert observed == pytest.approx(
        expected, rel=2e-5
    ), "Advected tracers must recover the analytic pair displacement"
    endpoint = float(sample_periodic(solver.velocity(final), positions)[0, 0])
    assert (
        abs(observed / task.cadence - endpoint) > 0.01
    ), "A completed-pair average must differ from the endpoint velocity"


def test_episode_variation_uses_configuration() -> None:
    """Configured variation controls the realized amplitudes and viscosity."""
    task = replace(
        load_study(CONFIG).task,
        amplitude_variation=0.0,
        viscosity_variation=0.0,
    )
    for seed in (0, 41, 43000):
        episode = sample_episode(task, seed)
        assert (episode.broad, episode.fine, episode.nu) == (
            task.initial_broad,
            task.initial_fine,
            task.nu,
        ), "Zero variation must produce the declared nominal parameters"


def test_disturbance_has_prescribed_amplitude() -> None:
    """Pulse amplitude is fixed while its onset varies across episodes."""
    study = load_study(CONFIG)
    task = replace(study.task, pulse_start_fraction=1 / 3)
    for seed in (0, 41, 43000):
        episode = sample_episode(task, seed)
        first = np.ceil(episode.pulse_start / task.cadence) * task.cadence
        amplitude = episode.disturbance(
            first, task.cadence, study.controller.bounds[0]
        )
        assert amplitude == pytest.approx(
            2 * study.controller.bounds[0]
        ), "Pulse amplitude is 2 b_b; only its onset varies across episodes"


def test_actuator_coupling_sign() -> None:
    """Broad braking excites positive fine shear through the coupling."""
    task = replace(load_study(CONFIG).task, grid=64, fine_mode=8, dt=0.0001)
    solver = Solver(task, task.centers[0], image_size=64)
    command = jnp.array([-0.06, 0.01])
    state = solver.step(solver.reference_state, command, task.nu)
    coefficients = solver.feedback(solver.velocity(state))
    np.testing.assert_allclose(
        coefficients / task.dt,
        [-0.06, 0.01 + task.coupling * 0.06],
        atol=2e-5,
    )


def test_filtered_derivative_and_command_hold() -> None:
    """Initialize a zero derivative, then filter successive measurements."""
    study = load_study(CONFIG)
    initial = np.array([0.01, -0.01])
    controller = PID(study.controller, study.task.cadence, initial)
    np.testing.assert_allclose(
        controller.command(initial), -study.controller.kp * initial
    )
    measured = np.array([0.02, -0.03])
    derivative = (measured - initial) / (
        study.controller.derivative_tau + study.task.cadence
    )
    expected = (
        -study.controller.kp * measured - study.controller.kd * derivative
    )
    np.testing.assert_allclose(controller.command(measured), expected)


def test_nonparallel_configuration_rejected(tmp_path: Path) -> None:
    """Reject unsupported nonparallel perturbations."""
    raw = dict(gg.load_configuration(str(CONFIG)))
    raw["task"]["perturbation"] = 0.0001
    path = tmp_path / "nonparallel.yaml"
    gg.save_configuration(gg.PrettyConfig(raw), str(path))
    with pytest.raises(TypeError, match="perturbation"):
        load_study(path)


def test_initial_flow_is_parallel_shear() -> None:
    """Initialize broad and fine shear without transverse velocity."""
    task = replace(load_study(CONFIG).task, grid=64, fine_mode=8)
    solver = Solver(task, task.centers[0])
    state = solver.initial(task.initial_broad, task.initial_fine)
    velocity = np.asarray(solver.velocity(state))
    np.testing.assert_array_equal(velocity[..., 1], 0)
    np.testing.assert_allclose(
        velocity[..., 0], np.broadcast_to(velocity[:, :1, 0], (64, 64))
    )
    np.testing.assert_allclose(
        solver.feedback(solver.velocity(state)),
        [task.initial_broad - task.reference, task.initial_fine],
        atol=5e-6,
    )


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (
            0,
            (
                2.1862858630125164,
                0.010319907327301538,
                9.539573427527743e-6,
                15.435184857408066,
            ),
        ),
        (
            41,
            (
                2.386115194866063,
                0.01003422770414638,
                1.05358641812712e-5,
                15.443777297623487,
            ),
        ),
        (
            43000,
            (
                1.8951356804346708,
                0.008827931174332813,
                1.0912702731038252e-5,
                15.470543597881312,
            ),
        ),
    ],
)
def test_seeded_episode_realizations(
    seed: int, expected: tuple[float, float, float, float]
) -> None:
    """Episode seeds determine amplitudes, viscosity and pulse onset."""
    task = replace(load_study(CONFIG).task, pulse_start_fraction=1 / 3)
    episode = sample_episode(task, seed)
    np.testing.assert_allclose(
        (episode.broad, episode.fine, episode.nu, episode.pulse_start),
        expected,
        rtol=1e-14,
        atol=0,
    )
