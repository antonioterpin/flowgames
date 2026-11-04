"""Dealiased incompressible Navier-Stokes, material tracers and causal PID."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .quieting_config import QuietingConfig, sample_episode

TAU = 2 * np.pi


@jax.jit
def sample_periodic(field: jax.Array, xy: jax.Array) -> jax.Array:
    """Bilinearly sample a periodic field at unwrapped positions.

    Args:
        field: Values in (y, x, component) order on [0, 2*pi)^2.
        xy: Physical positions in (x, y) order.

    Returns:
        Interpolated values with the leading shape of xy.
    """
    n = field.shape[0]
    position = (xy % TAU) * (n / TAU)
    indices = jnp.floor(position).astype(jnp.int32)
    fractions = position - indices
    x, y = indices[..., 0] % n, indices[..., 1] % n
    fx, fy = fractions[..., 0, None], fractions[..., 1, None]
    return (
        (1 - fx) * (1 - fy) * field[y, x]
        + fx * (1 - fy) * field[y, (x + 1) % n]
        + (1 - fx) * fy * field[(y + 1) % n, x]
        + fx * fy * field[(y + 1) % n, (x + 1) % n]
    )


def window_grid(
    center: tuple[float, float], width: float, count: int
) -> jax.Array:
    """Place cell-centered quadrature points in a physical square.

    Args:
        center: Physical x/y center.
        width: Physical side length.
        count: Samples along each axis.

    Returns:
        Physical x/y sample positions.
    """
    offsets = (jnp.arange(count) - (count - 1) / 2) * (width / count)
    y, x = jnp.meshgrid(offsets, offsets, indexing="ij")
    return jnp.asarray(center) + jnp.stack([x, y], -1)


class Solver:
    """Fourier vorticity solver with two fixed distributed body forces."""

    def __init__(
        self,
        task: QuietingConfig,
        center: tuple[float, float],
        image_size: int = 512,
    ) -> None:
        """Build physical force patterns and local feedback projections.

        Args:
            task: Physical and integration parameters.
            center: Work-area center for this episode.
            image_size: Camera calibration for feedback sampling.
        """
        self.task = task
        # Bound JITs belong to this rollout; static self in class-level JITs
        # would keep every discarded solver and its device arrays alive.
        self.velocity = jax.jit(self.velocity)
        self.window_epe = jax.jit(self.window_epe)
        self.feedback = jax.jit(self.feedback)
        self.rms = jax.jit(self.rms)
        self.step = jax.jit(self.step)
        self.interval = jax.jit(self.interval)
        n = task.grid
        y = jnp.broadcast_to((jnp.arange(n) * TAU / n)[:, None], (n, n))
        self.ky, self.kx = jnp.meshgrid(
            jnp.fft.fftfreq(n, 1 / n), jnp.fft.fftfreq(n, 1 / n), indexing="ij"
        )
        self.k2 = self.kx**2 + self.ky**2
        self.inverse_k2 = jnp.where(self.k2 > 0, 1 / jnp.maximum(self.k2, 1), 0)
        self.mask = (jnp.abs(self.kx) < n / 3) & (jnp.abs(self.ky) < n / 3)
        broad_curl = -jnp.cos(y) * (
            1 - jnp.tanh(jnp.sin(y) / task.shear_width) ** 2
        )
        broad_curl /= task.shear_width * np.tanh(1 / task.shear_width)
        fine_curl = -task.fine_mode * jnp.cos(task.fine_mode * y)
        quadrature = window_grid(
            center,
            task.normalization_width or task.window_width,
            task.normalization_samples,
        )[:, 0, 1]
        profiles = jnp.stack(
            [
                jnp.tanh(jnp.sin(quadrature) / task.shear_width)
                / jnp.tanh(1 / task.shear_width),
                jnp.sin(task.fine_mode * quadrature),
            ]
        )
        norms = jnp.sqrt(jnp.mean(profiles**2, axis=1))
        self.forces = (
            jnp.fft.fft2(jnp.stack([broad_curl, fine_curl]))
            * self.mask
            / norms[:, None, None]
        )
        self.actuation = self.forces.at[0].add(-task.coupling * self.forces[1])
        self.reference_state = task.reference * self.forces[0]
        self.window = window_grid(
            center,
            task.window_width,
            round(task.window_width * image_size / TAU),
        )
        feedback_width = task.feedback_width or task.window_width
        feedback_center = (
            center[0],
            center[1] if task.feedback_y is None else task.feedback_y,
        )
        self.observation = window_grid(
            feedback_center,
            feedback_width,
            round(feedback_width * image_size / TAU),
        )
        self.templates = jax.vmap(
            lambda force: sample_periodic(
                self.velocity(force), self.observation
            )
        )(self.forces)
        self.gram_inverse = jnp.linalg.inv(
            jnp.einsum("iyxc,jyxc->ij", self.templates, self.templates)
            / self.observation.shape[0] ** 2
        )
        reference = self.velocity(self.reference_state)
        self.reference = sample_periodic(reference, self.window)
        self.feedback_reference = sample_periodic(reference, self.observation)

    def velocity(self, state: jax.Array) -> jax.Array:
        """Recover the divergence-free velocity from spectral vorticity.

        Args:
            state: Fourier vorticity coefficients.

        Returns:
            Physical velocity in (y, x, [u, v]) order.
        """
        stream = state * self.inverse_k2
        return jnp.stack(
            [
                jnp.fft.ifft2(1j * self.ky * stream).real,
                jnp.fft.ifft2(-1j * self.kx * stream).real,
            ],
            -1,
        )

    def window_epe(self, flows: jax.Array, truth: jax.Array) -> jax.Array:
        """Measure displacement error on the fixed work area.

        Args:
            flows: Library displacements in pixel units.
            truth: True material displacement for the completed pair.

        Returns:
            Work-area endpoint error of each library member.
        """
        local = jax.vmap(
            lambda flow: sample_periodic(flow - truth, self.window)
        )(flows)
        return jnp.mean(jnp.linalg.norm(local, axis=-1), axis=(1, 2))

    def feedback(self, velocity: jax.Array) -> jax.Array:
        """Project local velocity error onto the two control modes.

        Args:
            velocity: Physical velocity on the fluid or camera grid.

        Returns:
            Broad/fine coefficient errors relative to the target.
        """
        error = (
            sample_periodic(velocity, self.observation)
            - self.feedback_reference
        )
        projection = (
            jnp.einsum("yxc,iyxc->i", error, self.templates)
            / self.observation.shape[0] ** 2
        )
        return self.gram_inverse @ projection

    def rms(self, state: jax.Array) -> jax.Array:
        """Measure full vector error, including uncontrolled components.

        Args:
            state: Spectral vorticity.

        Returns:
            True work-area RMS velocity error.
        """
        error = (
            sample_periodic(self.velocity(state), self.window) - self.reference
        )
        return jnp.sqrt(jnp.mean(jnp.sum(error**2, axis=-1)))

    def diagnostics(self, state: jax.Array) -> dict[str, float]:
        """Measure divergence and high-wavenumber vorticity power.

        Args:
            state: Spectral vorticity at the final endpoint.

        Returns:
            Divergence, enstrophy tail fraction and advective Courant number.
        """
        velocity = self.velocity(state)
        divergence = jnp.fft.ifft2(
            1j * self.kx * jnp.fft.fft2(velocity[..., 0])
            + 1j * self.ky * jnp.fft.fft2(velocity[..., 1])
        ).real
        power = jnp.abs(state) ** 2
        tail = (jnp.abs(self.kx) > self.task.grid / 4) | (
            jnp.abs(self.ky) > self.task.grid / 4
        )
        return {
            "divergence": float(jnp.max(jnp.abs(divergence))),
            "enstrophy_tail": float(
                power[tail].sum() / jnp.maximum(power.sum(), 1e-30)
            ),
            "courant": float(
                jnp.max(jnp.linalg.norm(velocity, axis=-1))
                * self.task.dt
                * self.task.grid
                / TAU
            ),
        }

    def initial(self, broad: float, fine: float) -> jax.Array:
        """Construct the initial parallel shear from the two control modes.

        Args:
            broad: Broad-mode amplitude.
            fine: Fine-mode amplitude.

        Returns:
            Dealiased spectral vorticity.
        """
        return broad * self.forces[0] + fine * self.forces[1]

    def _rhs(
        self, state: jax.Array, command: jax.Array, nu: float, pulse: float
    ) -> jax.Array:
        velocity = self.velocity(state)
        wx = jnp.fft.ifft2(1j * self.kx * state).real
        wy = jnp.fft.ifft2(1j * self.ky * state).real
        advection = (
            jnp.fft.fft2(velocity[..., 0] * wx + velocity[..., 1] * wy)
            * self.mask
        )
        forcing = jnp.einsum("i,iyx->yx", command, self.actuation)
        forcing += pulse * self.forces[0]
        return (
            -advection
            - nu * self.k2 * state
            + forcing
            + nu * self.k2 * self.reference_state
        )

    def step(
        self,
        state: jax.Array,
        command: jax.Array,
        nu: float,
        pulse: float = 0.0,
    ) -> jax.Array:
        """Advance the forced nonlinear PDE by one RK4 step.

        Args:
            state: Spectral vorticity.
            command: Held broad/fine actuator amplitudes.
            nu: Episode viscosity.
            pulse: Held exogenous broad-force amplitude.

        Returns:
            Spectral vorticity after one time step.
        """
        dt = self.task.dt
        k1 = self._rhs(state, command, nu, pulse)
        k2 = self._rhs(state + dt * k1 / 2, command, nu, pulse)
        k3 = self._rhs(state + dt * k2 / 2, command, nu, pulse)
        k4 = self._rhs(state + dt * k3, command, nu, pulse)
        return (state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6) * self.mask

    def interval(
        self,
        state: jax.Array,
        particles: jax.Array,
        command: jax.Array,
        nu: float,
        pulse: float = 0.0,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Advance one held-command interval and its material tracers.

        Args:
            state: Vorticity at the interval start.
            particles: Unwrapped physical x/y positions.
            command: Broad/fine command held throughout the interval.
            nu: Episode viscosity.
            pulse: Exogenous broad-force amplitude held over this interval.

        Returns:
            Final vorticity, unwrapped positions and RMS at every endpoint.
        """

        def body(
            carry: tuple[jax.Array, jax.Array], _: None
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            current, positions = carry
            velocity = self.velocity(current)
            following = self.step(current, command, nu, pulse)
            next_velocity = self.velocity(following)
            mid = positions + self.task.dt / 2 * sample_periodic(
                velocity, positions
            )
            moved = positions + self.task.dt * sample_periodic(
                (velocity + next_velocity) / 2, mid
            )
            return (following, moved), following

        final, states = jax.lax.scan(
            body, (state, particles), None, length=self.task.interval_steps
        )
        trace = jax.lax.map(self.rms, jnp.concatenate([state[None], states]))
        return *final, trace


def quieting_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Advance one completed-pair interval of a quieting water channel.

    Args:
        sim_params: Task, seed, camera resolution, tracer count, force bounds
            and action/scene topic names.
        actuator_values: A three-value action: pair index and two forces.
        sensor_values: Last published physical scene.
        state_values: Fluid, material tracers and deterministic episode state.

    Returns:
        Physical scene and the updated channel state. The first call advances
        an unforced exposure interval; subsequent calls require a new action.

    Raises:
        ValueError: If a command is out of order, nonfinite or out of bounds.
        FloatingPointError: If the fluid integration becomes nonfinite.
    """
    del sensor_values
    if not state_values:
        raw = dict(sim_params["task"])
        raw["centers"] = tuple(tuple(c) for c in raw["centers"])
        task = QuietingConfig(**raw)
        seed = int(sim_params["seed"])
        episode = sample_episode(task, seed)
        size = int(sim_params["image_size"])
        solver = Solver(task, task.centers[seed % len(task.centers)], size)
        y, x = jnp.meshgrid(
            jnp.arange(size) * TAU / size,
            jnp.arange(size) * TAU / size,
            indexing="ij",
        )
        grid = jnp.stack([x, y], -1)
        particles = jax.random.uniform(
            jax.random.PRNGKey(episode.image_seed),
            (int(sim_params["particle_count"]), 2),
            maxval=TAU,
        )
        state_values = {
            "solver": solver,
            "episode": episode,
            "grid": grid,
            "fluid": solver.initial(episode.broad, episode.fine),
            "particles": particles,
            "step": -1,
        }
        command, pulse = jnp.zeros(2), 0.0
    else:
        solver = state_values["solver"]
        task, episode = solver.task, state_values["episode"]
        action = np.asarray(
            actuator_values.get(sim_params["action_topic"]), dtype=float
        )
        if (
            action.shape != (3,)
            or not np.isfinite(action).all()
            or action[0] != state_values["step"]
            or state_values["step"] >= task.intervals
            or np.any(np.abs(action[1:]) > np.asarray(sim_params["bounds"]))
        ):
            raise ValueError(
                "Invalid quieting command: expected next pair index "
                "and bounded forces"
            )
        command = jnp.asarray(action[1:])
        pulse = episode.disturbance(
            state_values["step"] * task.cadence,
            task.cadence,
            sim_params["bounds"][0],
        )
    grid, particles = state_values["grid"], state_values["particles"]
    positions = jnp.concatenate([grid.reshape(-1, 2), particles])
    following, moved, trace = solver.interval(
        state_values["fluid"], positions, command, episode.nu, pulse
    )
    if not np.isfinite(np.asarray(trace)).all():
        raise FloatingPointError(f"Nonfinite flow at seed {episode.seed}")
    step = state_values["step"] + 1
    next_particles = moved[grid.size // 2 :] % TAU
    truth = (moved[: grid.size // 2].reshape(grid.shape) - grid) * (
        grid.shape[0] / TAU
    )
    scene = {
        "step": step,
        "particles0": np.asarray(particles),
        "particles1": np.asarray(next_particles),
        "truth": np.asarray(truth),
        "velocity": np.asarray(solver.velocity(following)),
        "rms": np.asarray(trace),
        "numerics": (
            np.asarray(list(solver.diagnostics(following).values()))
            if step == task.intervals
            else np.zeros(3)
        ),
    }
    return {sim_params["scene_topic"]: scene}, {
        **state_values,
        "fluid": following,
        "particles": next_particles,
        "step": step,
    }
