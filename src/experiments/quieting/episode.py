"""Own-loop rollouts using only completed image pairs for feedback."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import Study, Task
from .imaging import PairEstimator, Renderer, make_pair_estimator
from .physics import PID, TAU, Solver

BASELINES = (
    "ideal_pair",
    "specialist0",
    "specialist1",
    "reference",
    "whole_frame_oracle",
)
FIXED = {"specialist0": 0, "specialist1": 1, "reference": 2}


@dataclass(frozen=True)
class Episode:
    """Paired realization of initial flow, viscosity and image particles.

    Attributes:
        seed: Physical episode seed.
        image_seed: Independent material-particle seed.
        broad: Initial broad-mode velocity amplitude.
        fine: Initial fine-mode velocity amplitude.
        nu: Episode viscosity.
        pulse_start: Exogenous pulse onset in seconds.
        pulse_scale: Pulse amplitude relative to the broad command limit.
        pulse_intervals: Pulse duration in command intervals.
    """

    seed: int
    image_seed: int
    broad: float
    fine: float
    nu: float
    pulse_start: float
    pulse_scale: float
    pulse_intervals: int

    def disturbance(
        self, time: float, cadence: float, broad_bound: float
    ) -> float:
        """Sample the prescribed exogenous pulse at command times.

        Args:
            time: Command time in seconds.
            cadence: Shared image-pair and command period.
            broad_bound: Broad-actuator command limit.

        Returns:
            Held broad-force amplitude, zero outside the pulse.
        """
        if (
            self.pulse_start
            <= time
            < self.pulse_start + self.pulse_intervals * cadence
        ):
            return broad_bound * self.pulse_scale
        return 0.0


def sample_episode(task: Task, seed: int) -> Episode:
    """Sample physical variation independently of particle positions.

    Fixed draw positions preserve the published episode seeds, including
    the pulse onset and fine-mode amplitude. Unused positions are retained
    so removing an experiment does not change the remaining realizations.

    Args:
        task: Nominal physical settings and variation multiplier.
        seed: Episode seed, shared across policies.

    Returns:
        Initial condition and rendering seed.
    """
    draws = 2 * np.random.default_rng(seed).random(7) - 1
    onset = (
        round(task.horizon * task.pulse_start_fraction / task.cadence)
        if task.pulse_start_fraction is not None
        else 0
    )
    return Episode(
        seed=seed,
        image_seed=seed + task.image_seed_offset,
        broad=task.initial_broad
        * (1 + task.amplitude_variation * task.variation * draws[0]),
        fine=task.initial_fine
        * (1 + task.amplitude_variation * task.variation * draws[6]),
        nu=task.nu * (1 + task.viscosity_variation * task.variation * draws[1]),
        pulse_start=(onset + task.pulse_jitter * (draws[4] + 1) / 2)
        * task.cadence,
        pulse_scale=(
            task.pulse_amplitude
            if task.pulse_start_fraction is not None
            else 0.0
        ),
        pulse_intervals=task.pulse_intervals,
    )


class Experiment:
    """Reuse fluid, rendering and estimation operators across episodes."""

    def __init__(self, study: Study) -> None:
        """Build image and fluid operators for the study.

        Args:
            study: Complete physical, imaging and estimator configuration.
        """
        self.study = study
        self.renderer = Renderer(study.camera)
        self.estimators = tuple(
            make_pair_estimator(c, study.camera.size) for c in study.estimators
        )
        self.solvers: dict[tuple[float, float], Solver] = {}
        n = study.camera.size
        y, x = jnp.meshgrid(
            jnp.arange(n) * TAU / n, jnp.arange(n) * TAU / n, indexing="ij"
        )
        self.grid = jnp.stack([x, y], -1)
        self.scale = n / TAU
        self.errors = jax.jit(
            lambda flows, truth: jnp.mean(
                jnp.linalg.norm(flows - truth[None], axis=-1), axis=(1, 2)
            )
        )

    def rollout(
        self,
        method: str,
        seed: int,
        *,
        selector: PairEstimator | None = None,
        save_fields: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield completed pairs and the commands they cause, in causal order.

        Pair zero spans [-cadence, 0] under zero actuation. Each label is
        the material displacement during the saved pair; its command is
        applied only to the following interval. RMS samples describe that
        following interval, including both endpoints.
        """
        if (
            method not in (*BASELINES, "window_oracle", "uncontrolled")
            and selector is None
        ):
            raise ValueError(f"Unknown collection teacher: {method}")
        task = self.study.task
        spec = sample_episode(task, seed)
        center = task.centers[seed % len(task.centers)]
        if center not in self.solvers:
            self.solvers[center] = Solver(task, center, self.study.camera.size)
        solver = self.solvers[center]
        state = solver.initial(spec.broad, spec.fine)
        particles = self.renderer.seed(spec.image_seed)
        previous = self.renderer.render(particles)

        def advance(
            command: jax.Array, pulse: float = 0.0
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            positions = jnp.concatenate([self.grid.reshape(-1, 2), particles])
            following, moved, trace = solver.interval(
                state, positions, command, spec.nu, pulse
            )
            truth = (
                moved[: self.grid.size // 2].reshape(self.grid.shape)
                - self.grid
            ) * self.scale
            if not np.isfinite(np.asarray(trace)).all():
                raise FloatingPointError(f"Nonfinite flow at seed {seed}")
            return following, moved[self.grid.size // 2 :] % TAU, truth, trace

        state, particles, truth, _ = advance(jnp.zeros(2))
        current = self.renderer.render(particles)
        controller: PID | None = None
        for step in range(task.intervals):
            feedback = self._feedback(
                solver, method, previous, current, truth, selector=selector
            )
            observed = feedback["observed"]
            if controller is None:
                controller = PID(self.study.controller, task.cadence, observed)
            command = (
                np.zeros(2, dtype=np.float32)
                if method == "uncontrolled"
                else controller.command(observed)
            )
            following, moved, next_truth, trace = advance(
                jnp.asarray(command),
                spec.disturbance(
                    step * task.cadence,
                    task.cadence,
                    self.study.controller.bounds[0],
                ),
            )
            snapshot = {}
            if save_fields and step % self.study.snapshot_stride == 0:
                flows = feedback.pop("_flows")
                snapshot = {
                    "snapshot_step": step,
                    "images": np.asarray(jnp.stack([previous, current])),
                    "truth": np.asarray(truth),
                    "estimates": np.asarray(flows),
                    "velocity": np.asarray(solver.velocity(state)),
                }
            feedback.pop("_flows", None)
            yield {
                "previous": np.asarray(previous, dtype=np.uint8),
                "current": np.asarray(current, dtype=np.uint8),
                "truth": np.asarray(truth),
                "commands": command,
                "rms": np.asarray(trace),
                "_snapshot": snapshot,
                "_numerics": (
                    solver.diagnostics(following)
                    if step == task.intervals - 1
                    else {}
                ),
                **feedback,
            }
            state, particles, truth = following, moved, next_truth
            previous, current = current, self.renderer.render(particles)

    def _feedback(
        self,
        solver: Solver,
        method: str,
        previous: jax.Array,
        current: jax.Array,
        truth: jax.Array,
        *,
        selector: PairEstimator | None,
    ) -> dict[str, Any]:
        flows = jnp.stack(
            [estimate(previous, current) for estimate in self.estimators]
        )
        epe = np.asarray(self.errors(flows, truth))
        window_epe = np.asarray(solver.window_epe(flows, truth))
        scale = self.scale * self.study.task.cadence
        ideal = solver.feedback(truth / scale)
        modal = jax.vmap(solver.feedback)(flows / scale)
        choice = FIXED.get(method, -1)
        if method in ("whole_frame_oracle", "window_oracle"):
            errors = epe if method == "whole_frame_oracle" else window_epe
            choice = int(np.argmin(errors[:2]))
        elif selector is not None and method not in FIXED:
            choice = int(selector(previous, current))
            if choice not in (0, 1):
                raise ValueError(
                    "ART of PIV must select one of two specialists"
                )
        observed = np.asarray(
            ideal if choice < 0 else solver.feedback(flows[choice] / scale)
        )
        if not all(
            np.isfinite(value).all() for value in (epe, modal, observed)
        ):
            raise FloatingPointError("Nonfinite quieting feedback")
        return {
            "choice": choice,
            "epe": epe,
            "window_epe": window_epe,
            "observed": observed,
            "ideal_observed": np.asarray(ideal),
            "modal_estimates": np.asarray(modal),
            "_flows": flows,
        }
