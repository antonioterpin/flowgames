"""Parallel no-slip channel driven by pump pressure and bounded body forces."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dst


@dataclass(frozen=True)
class ChannelConfig:
    """Lengths in meters, time in seconds and forces per unit mass."""

    length: float = 1.0
    modes: int = 512
    nu: float = 0.00002
    bottom_drag: float = 0.15
    dt: float = 0.01
    cadence: float = 0.1
    horizon: float = 60.0
    local_count: int = 32
    local_width: float = 0.4
    coupling: float = 0.25
    mismatch_waves: tuple[int, int] = (12, 14)
    mismatch_seed: int = 100
    base_pressure: float = 0.1
    pulse_starts: tuple[float, ...] = (8.0, 24.0, 40.0)
    pulse_jitter: float = 2.0
    pulse_amplitude: tuple[float, float] = (0.8, 1.2)
    pulse_duration: tuple[float, float] = (1.0, 2.0)
    preparation: float = 0.5
    preparation_pressure: float = 1.0
    quadratic_drag: float = 0.0
    actuator_tau: float = 0.0

    def __post_init__(self):
        """Require resolved time intervals and nonnegative loss coefficients."""
        positive = (
            self.length,
            self.modes,
            self.nu,
            self.dt,
            self.cadence,
            self.horizon,
            self.local_count,
            self.local_width,
        )
        if (
            min(positive) <= 0
            or min(self.bottom_drag, self.quadratic_drag, self.actuator_tau) < 0
        ):
            raise ValueError("Channel scales must be positive")
        for interval in (self.cadence, self.horizon, self.preparation):
            if not np.isclose(interval / self.dt, round(interval / self.dt)):
                raise ValueError("Time intervals must contain whole steps")


class Channel:
    """Modal channel dynamics with pressure forcing and bounded actuation."""

    def __init__(self, config):
        """Build the wall-enforcing basis and distributed actuator profiles."""
        self.config = c = config
        self.wave = np.arange(1, c.modes + 1) * np.pi / c.length
        self.decay = c.nu * self.wave**2 + c.bottom_drag
        self.exp = np.exp(-self.decay * c.dt)
        self.phi = -np.expm1(-self.decay * c.dt) / self.decay
        self.psi = (c.dt - self.phi) / self.decay
        z = self.decay * c.dt
        self.chi = np.where(
            z < 1e-3,
            c.dt**2 * (1 / 6 - z / 24 + z**2 / 120),
            (c.dt**2 / 2 - self.psi) / z,
        )
        self.uniform = (
            2
            * (1 - (-1.0) ** np.arange(1, c.modes + 1))
            / (np.arange(1, c.modes + 1) * np.pi)
        )
        y = (np.arange(4096) + 0.5) * c.length / 4096
        weights = self.profiles(y)
        centers = (np.arange(c.local_count) + 0.5) / c.local_count
        rng = np.random.default_rng(c.mismatch_seed)
        coefficients = sum(
            amplitude * np.sin(2 * np.pi * k * centers + phase)
            for k, amplitude, phase in zip(
                c.mismatch_waves, (1.0, 0.4), rng.uniform(0, 2 * np.pi, 2)
            )
        )
        coefficients -= (weights @ coefficients).mean()
        coefficients /= np.sqrt(np.mean((weights @ coefficients) ** 2))
        self.mismatch_coefficients = coefficients
        sine = self.basis(y)
        self.local_modes = 2 * sine.T @ weights / len(y)
        self.broad_modes = self.uniform + c.coupling * (
            self.local_modes @ coefficients
        )
        self.force_modes = np.column_stack([self.broad_modes, self.local_modes])

    def basis(self, y):
        """Evaluate the sine basis at physical transverse positions."""
        return np.sin(np.asarray(y)[..., None] * self.wave)

    def profiles(self, y):
        """Evaluate local force weights, which sum to one across actuators."""
        c = self.config
        centers = (np.arange(c.local_count) + 0.5) * c.length / c.local_count
        z = (np.asarray(y)[..., None] - centers) / (
            c.local_width * c.length / c.local_count
        )
        weights = np.exp(-0.5 * z**2)
        return weights / weights.sum(axis=-1, keepdims=True)

    def schedule(self, seed):
        """Sample pulse start times, durations, and accelerations."""
        c = self.config
        rng = np.random.default_rng(seed)
        n = len(c.pulse_starts)
        return np.column_stack(
            [
                np.asarray(c.pulse_starts)
                + rng.uniform(-c.pulse_jitter, c.pulse_jitter, n),
                rng.uniform(c.pulse_duration[0], c.pulse_duration[1], n),
                rng.uniform(c.pulse_amplitude[0], c.pulse_amplitude[1], n),
            ]
        )

    def pressure(self, time, schedule):
        """Evaluate steady and pulsed pressure acceleration."""
        phase = (np.asarray(time)[..., None] - schedule[:, 0]) / schedule[:, 1]
        pulse = np.where(
            (phase >= 0) & (phase <= 1), np.sin(np.pi * phase) ** 2, 0
        )
        return self.config.base_pressure + np.sum(
            pulse * schedule[:, 2], axis=-1
        )

    def initial(self, seed):
        """Prepare the flow with a seeded pressure amplitude."""
        c = self.config
        pressure = c.preparation_pressure * np.random.default_rng(
            seed + 10000
        ).uniform(0.9, 1.1)
        if c.quadratic_drag:
            state = np.zeros(c.modes)
            for _ in range(round(c.preparation / c.dt)):
                state, _ = self._step(state, pressure * self.uniform)
            return state
        return (
            pressure
            * self.uniform
            * (-np.expm1(-self.decay * c.preparation))
            / self.decay
        )

    def _loss(self, state):
        """Project quadratic pressure loss on a doubled sine grid."""
        modes = self.config.modes
        padded = np.zeros(2 * modes - 1)
        padded[:modes] = state
        velocity = np.asarray(dst(padded, type=1)) / 2
        force = -self.config.quadratic_drag * velocity * np.abs(velocity)
        return dst(force, type=1)[:modes] / (2 * modes)

    def _step(self, state, forcing):
        """Advance velocity and material displacement by one numerical step."""
        if not self.config.quadratic_drag:
            return (
                self.exp * state + self.phi * forcing,
                self.phi * state + self.psi * forcing,
            )
        loss = self._loss(state)
        total = forcing + loss
        predictor = self.exp * state + self.phi * total
        correction = self._loss(predictor) - loss
        return (
            predictor + self.psi / self.config.dt * correction,
            self.phi * state + self.psi * total + self.chi * correction,
        )

    def actuator_interval(self, applied, target):
        """Mean applied command in each substep and its final value."""
        c = self.config
        steps = round(c.cadence / c.dt)
        if c.actuator_tau == 0:
            return np.broadcast_to(target, (steps, len(target))), target.copy()
        starts = np.arange(steps) * c.dt
        weight = (
            np.exp(-starts / c.actuator_tau)
            * (-np.expm1(-c.dt / c.actuator_tau))
            * c.actuator_tau
            / c.dt
        )
        means = target + weight[:, None] * (applied - target)
        end = target + np.exp(-c.cadence / c.actuator_tau) * (applied - target)
        return means, end

    def interval(self, state, command, time, schedule):
        """Advance one camera interval and integrate material displacement."""
        c = self.config
        times = time + (np.arange(round(c.cadence / c.dt)) + 0.5) * c.dt
        pressures = self.pressure(times, schedule)
        commands = np.asarray(command)
        if commands.ndim == 1:
            commands = np.broadcast_to(commands, (len(times), len(commands)))
        if commands.shape != (len(times), c.local_count + 1):
            raise ValueError(
                "One command per interval or per numerical step is required"
            )
        forces = commands @ self.force_modes.T
        displacement = np.zeros_like(state)
        trace = [self.rms(state)]
        for force, pressure in zip(forces, pressures, strict=True):
            forcing = force + pressure * self.uniform
            state, increment = self._step(state, forcing)
            displacement += increment
            trace.append(self.rms(state))
        return state, displacement, np.asarray(trace)

    @staticmethod
    def rms(state):
        """Compute spatial RMS velocity from the sine coefficients."""
        return np.sqrt(0.5 * np.sum(state**2))

    def feedback(self, profile):
        """Mean flow and weighted local deviations from that mean."""
        profile = np.asarray(profile)
        y = np.arange(len(profile)) * self.config.length / len(profile)
        weights = self.profiles(y)
        broad = profile.mean()
        local = weights.T @ (profile - broad) / weights.sum(axis=0)
        return np.r_[broad, local]


def pressure_channel_law(
    sim_params, actuator_values, sensor_values, state_values
):
    """Advance an indexed command and expose its image-pair displacement."""
    del sensor_values
    if not state_values:
        task = ChannelConfig(**sim_params["task"])
        model = Channel(task)
        seed = int(sim_params["seed"])
        size = int(sim_params["image_size"])
        particles = np.random.default_rng(seed + 500000).uniform(
            0, task.length, (sim_params["particle_count"], 2)
        )
        state_values = {
            "model": model,
            "fluid": model.initial(seed),
            "particles": particles,
            "particle_basis": model.basis(particles[:, 1]),
            "image_basis": model.basis(np.arange(size) * task.length / size),
            "schedule": model.schedule(seed),
            "step": -1,
            "applied": np.zeros(task.local_count + 1),
        }
        command = np.zeros(task.local_count + 1)
    else:
        model = state_values["model"]
        task = model.config
        action = np.asarray(actuator_values.get(sim_params["action_topic"]))
        if (
            action.shape != (task.local_count + 2,)
            or not np.isfinite(action).all()
            or action[0] != state_values["step"]
            or state_values["step"] >= round(task.horizon / task.cadence)
            or np.any(np.abs(action[1:]) > np.asarray(sim_params["bounds"]))
        ):
            raise ValueError("Expected the next pair index and bounded forces")
        command = action[1:]
    model = state_values["model"]
    task = model.config
    size = int(sim_params["image_size"])
    commands, applied = model.actuator_interval(
        state_values["applied"], command
    )
    fluid, displacement, trace = model.interval(
        state_values["fluid"],
        commands,
        state_values["step"] * task.cadence,
        state_values["schedule"],
    )
    if not np.isfinite(trace).all():
        raise FloatingPointError("Nonfinite flow in pressure channel")
    particles = state_values["particles"].copy()
    particles[:, 0] = (
        particles[:, 0] + state_values["particle_basis"] @ displacement
    ) % task.length
    truth = np.zeros((size, size, 2), dtype=np.float32)
    truth[..., 0] = (
        state_values["image_basis"] @ displacement * size / task.length
    )[:, None]
    scene = {
        "step": state_values["step"] + 1,
        "particles0": state_values["particles"],
        "particles1": particles,
        "truth": truth,
        "velocity": state_values["image_basis"] @ fluid,
        "rms": trace,
        "numerics": np.zeros(3),
    }
    return {sim_params["scene_topic"]: scene}, {
        **state_values,
        "fluid": fluid,
        "particles": particles,
        "step": scene["step"],
        "applied": applied,
    }
