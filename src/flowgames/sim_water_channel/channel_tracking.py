"""No-slip flow tracking with constant pressure and an actuator array."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ChannelConfig:
    """Geometry in meters, time in seconds, and forcing in m/s^2."""

    length: float = 0.2
    depth: float = 0.002
    modes: int = 512
    depth_modes: int = 8
    nu: float = 1.1e-6
    dt: float = 0.0025
    cadence: float = 0.05
    horizon: float = 60.0
    local_count: int = 20
    local_width: float = 0.4
    base_pressure: float = 0.04400710471069507
    actuator_tau: float = 0.05
    observation_depth_fraction: float = 0.5
    target_center_speed: float = 0.015
    target_speeds: tuple[float, ...] = (0.015, 0.001)
    target_period: float = 10.0
    target_switch_range: tuple[float, float] | None = (25.0, 35.0)

    @property
    def actuator_count(self) -> int:
        """Number of independently commanded array elements."""
        return self.local_count

    def __post_init__(self) -> None:
        """Require resolved control intervals and finite physical scales."""
        positive = (
            self.length,
            self.depth,
            self.nu,
            self.dt,
            self.cadence,
            self.horizon,
            self.local_width,
            self.target_period,
        )
        counts = (self.modes, self.depth_modes, self.local_count)
        if (
            not np.isfinite(positive).all()
            or min(positive) <= 0
            or any(not isinstance(n, int) or n < 1 for n in counts)
        ):
            raise ValueError("Channel scales and mode counts must be positive")
        if (
            not np.isfinite(
                [
                    self.base_pressure,
                    self.actuator_tau,
                    self.target_center_speed,
                ]
            ).all()
            or self.actuator_tau < 0
            or not 0 < self.observation_depth_fraction < 1
        ):
            raise ValueError(
                "Forcing must be finite and the observation plane interior"
            )
        for interval in (self.cadence, self.horizon):
            if not np.isclose(interval / self.dt, round(interval / self.dt)):
                raise ValueError(
                    "Control intervals must contain whole simulation steps"
                )
        if not np.isclose(
            self.horizon / self.cadence, round(self.horizon / self.cadence)
        ):
            raise ValueError("The horizon must contain whole control intervals")
        if (
            not np.isfinite(self.target_speeds).all()
            or (self.target_speeds and min(self.target_speeds) < 0)
            or not np.isclose(
                self.target_period / self.cadence,
                round(self.target_period / self.cadence),
            )
        ):
            raise ValueError("Targets must be nonnegative and control-aligned")
        if self.target_switch_range is not None:
            low, high = self.target_switch_range
            if (
                len(self.target_speeds) != 2
                or not np.isfinite([low, high]).all()
                or not 0 < low <= high < self.horizon
                or not np.allclose(
                    np.asarray([low, high]) / self.cadence,
                    np.round(np.asarray([low, high]) / self.cadence),
                )
            ):
                raise ValueError(
                    "A switch needs two speeds and control-aligned bounds"
                )


class Channel:
    """Sine-series viscous dynamics with depth-uniform streamwise forcing."""

    def __init__(self, config: ChannelConfig, *, seed: int = 0) -> None:
        """Build the no-slip basis, normalized force profiles, and reference."""
        self.config = c = config
        self.set_target_seed(seed)
        self.wave = np.arange(1, c.modes + 1) * np.pi / c.length
        odd = np.arange(1, 2 * c.depth_modes, 2)
        self.vertical_forcing = 4 / (odd * np.pi)
        self.vertical_observation = np.sin(
            odd * np.pi * c.observation_depth_fraction
        )
        self.decay = (
            c.nu * self.wave[:, None] ** 2 + c.nu * (odd * np.pi / c.depth) ** 2
        ).ravel()
        self.exp = np.exp(-self.decay * c.dt)
        self.phi = -np.expm1(-self.decay * c.dt) / self.decay
        self.psi = (c.dt - self.phi) / self.decay
        self.uniform = (
            2
            * (1 - (-1.0) ** np.arange(1, c.modes + 1))
            / (np.arange(1, c.modes + 1) * np.pi)
        )
        y = (np.arange(4096) + 0.5) * c.length / 4096
        weights = self.profiles(y)
        self.local_modes = self._lift(2 * self.basis(y).T @ weights / len(y))
        self.uniform = self._lift(self.uniform)
        self.force_modes = self.local_modes
        steady = self.uniform / self.decay
        center = (self.basis([c.length / 2]) @ self.observed_modes(steady))[0]
        self.unit_target_state = steady / center
        self.unit_target_modes = self.observed_modes(self.unit_target_state)

    def _lift(self, coefficients: np.ndarray) -> np.ndarray:
        """Expand depth-uniform forcing in the vertical no-slip basis."""
        vertical = self.vertical_forcing.reshape(
            (1, -1) + (1,) * (coefficients.ndim - 1)
        )
        return (coefficients[:, None] * vertical).reshape(
            (-1, *coefficients.shape[1:])
        )

    def observed_modes(self, state: ArrayLike) -> np.ndarray:
        """Project velocity or integrated displacement onto the PIV plane."""
        return np.asarray(state).reshape(self.config.modes, -1) @ (
            self.vertical_observation
        )

    def set_target_seed(self, seed: int) -> None:
        """Choose the external switch time from the episode seed."""
        c = self.config
        self.target_switch_time = None
        if c.target_switch_range is not None:
            low, high = np.rint(
                np.asarray(c.target_switch_range) / c.cadence
            ).astype(int)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            self.target_switch_time = float(
                rng.integers(low, high + 1) * c.cadence
            )

    def target_speed(self, time: ArrayLike) -> np.ndarray:
        """Evaluate the requested center speed at the control time."""
        c = self.config
        if self.target_switch_time is not None:
            return np.where(
                np.asarray(time) + 1e-12 < self.target_switch_time,
                c.target_speeds[0],
                c.target_speeds[1],
            )
        if not c.target_speeds:
            return np.full_like(
                np.asarray(time, dtype=float), c.target_center_speed
            )
        indices = np.floor(np.maximum(time, 0) / c.target_period + 1e-12)
        return np.asarray(c.target_speeds)[
            indices.astype(int) % len(c.target_speeds)
        ]

    def target_profile(self, y: ArrayLike, time: float = 0) -> np.ndarray:
        """Steady no-slip profile scaled to the requested center speed."""
        return (self.basis(y) @ self.unit_target_modes) * self.target_speed(
            time
        )

    def basis(self, y: ArrayLike) -> np.ndarray:
        """Evaluate the sine basis at physical transverse positions."""
        return np.sin(np.asarray(y)[..., None] * self.wave)

    def profiles(self, y: ArrayLike) -> np.ndarray:
        """Evaluate local force weights, which sum to one across actuators."""
        c = self.config
        centers = (np.arange(c.local_count) + 0.5) * c.length / c.local_count
        z = (np.asarray(y)[..., None] - centers) / (
            c.local_width * c.length / c.local_count
        )
        weights = np.exp(-0.5 * z**2)
        return weights / weights.sum(axis=-1, keepdims=True)

    def actuator_interval(
        self, applied: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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

    def rms(self, state: ArrayLike) -> np.float64:
        """Compute transverse RMS velocity in the observation plane."""
        return np.sqrt(0.5 * np.sum(self.observed_modes(state) ** 2))

    def tracking_rms(self, state: ArrayLike, time: float = 0) -> np.float64:
        """Compute RMS velocity error against the target observation plane."""
        error = self.observed_modes(
            state
        ) - self.unit_target_modes * self.target_speed(time)
        return np.sqrt(0.5 * np.sum(error**2))

    def initial(self, seed: int) -> np.ndarray:
        """Start from the pressure-driven steady flow with zero actuation."""
        del seed
        return self.config.base_pressure * self.uniform / self.decay

    def feedback(self, profile: np.ndarray) -> np.ndarray:
        """Average velocity error under each actuator's force profile."""
        profile = np.asarray(profile)
        y = np.arange(len(profile)) * self.config.length / len(profile)
        weights = self.profiles(y)
        return weights.T @ profile / weights.sum(axis=0)

    def interval(
        self, state: np.ndarray, command: ArrayLike, time: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate velocity and displacement over one camera interval."""
        c = self.config
        steps = round(c.cadence / c.dt)
        commands = np.asarray(command)
        if commands.ndim == 1:
            commands = np.broadcast_to(commands, (steps, len(commands)))
        if (
            commands.shape != (steps, c.actuator_count)
            or not np.isfinite(commands).all()
        ):
            raise ValueError(
                "One finite command per actuator and numerical step is required"
            )
        forces = commands @ self.force_modes.T
        external = c.base_pressure * self.uniform
        displacement = np.zeros_like(state)
        trace = [self.tracking_rms(state, time)]
        for force in forces:
            forcing = force + external
            increment = self.phi * state + self.psi * forcing
            state = self.exp * state + self.phi * forcing
            displacement += increment
            trace.append(self.tracking_rms(state, time))
        return state, displacement, np.asarray(trace)


def channel_tracking_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Advance an indexed command and expose its image-pair displacement."""
    del sensor_values
    if not state_values:
        task = ChannelConfig(**sim_params["task"])
        seed = int(sim_params["seed"])
        model = Channel(task, seed=seed)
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
            "step": -1,
            "applied": np.zeros(task.actuator_count),
        }
        command = np.zeros(task.actuator_count)
    else:
        model = state_values["model"]
        task = model.config
        action = np.asarray(actuator_values.get(sim_params["action_topic"]))
        if (
            action.shape != (task.actuator_count + 1,)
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
    )
    if not np.isfinite(trace).all():
        raise FloatingPointError("Nonfinite flow in tracking channel")
    particles = state_values["particles"].copy()
    observed_displacement = model.observed_modes(displacement)
    particles[:, 0] = (
        particles[:, 0] + state_values["particle_basis"] @ observed_displacement
    ) % task.length
    truth = np.zeros((size, size, 2), dtype=np.float32)
    truth[..., 0] = (
        state_values["image_basis"] @ observed_displacement * size / task.length
    )[:, None]
    scene = {
        "step": state_values["step"] + 1,
        "particles0": state_values["particles"],
        "particles1": particles,
        "truth": truth,
        "velocity": state_values["image_basis"] @ model.observed_modes(fluid),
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
