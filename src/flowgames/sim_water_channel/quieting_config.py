"""Physical settings and paired realizations for a quieting water channel."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuietingConfig:
    """Physical parameters on the periodic square [0, 2*pi)^2.

    Window widths are physical lengths. Normalization uses a fixed
    quadrature, independent of both the fluid and camera resolutions.

    Attributes:
        grid: Fluid samples per axis.
        nu: Kinematic viscosity.
        dt: PDE time step in seconds.
        cadence: Within-pair separation and command period in seconds.
        horizon: Scored duration in seconds after the initial pair.
        initial_broad: Nominal broad-mode RMS velocity.
        initial_fine: Nominal fine-mode RMS velocity.
        reference: Maintained broad-mode RMS velocity.
        shear_width: Width parameter of the tanh shear profile.
        fine_mode: Fine-shear spatial wavenumber.
        coupling: Fine component of the broad actuator force.
        centers: Physical work-area centers, assigned by episode seed.
        window_width: Physical work-area side length.
        normalization_samples: Fixed quadrature points per axis.
        normalization_width: Force normalization support, default work area.
        variation: Multiplier for episode amplitude and viscosity variation.
        amplitude_variation: Relative half-width of initial-amplitude draws.
        viscosity_variation: Relative half-width of viscosity draws.
        image_seed_offset: Offset separating tracer and physical random seeds.
        feedback_width: Observation side length, defaulting to the work area.
        feedback_y: Observation y-coordinate, defaulting to the work area.
        pulse_start_fraction: Optional disturbance onset as a horizon fraction.
        pulse_amplitude: Pulse amplitude relative to the broad command limit.
        pulse_intervals: Number of command intervals occupied by the pulse.
        pulse_jitter: Maximum positive onset variation in command intervals.
    """

    grid: int
    nu: float
    dt: float
    cadence: float
    horizon: float
    initial_broad: float
    initial_fine: float
    reference: float
    shear_width: float
    fine_mode: int
    coupling: float
    centers: tuple[tuple[float, float], ...]
    window_width: float
    normalization_samples: int
    normalization_width: float | None = None
    variation: float = 1.0
    amplitude_variation: float = 0.15
    viscosity_variation: float = 0.1
    image_seed_offset: int = 500000
    feedback_width: float | None = None
    feedback_y: float | None = None
    pulse_start_fraction: float | None = None
    pulse_amplitude: float = 2.0
    pulse_intervals: int = 6
    pulse_jitter: float = 2.0

    def __post_init__(self) -> None:
        """Reject unresolved modes and inconsistent time discretization.

        Raises:
            ValueError: If spatial or temporal parameters are invalid.
        """
        if (
            self.grid < 8
            or self.grid % 8
            or not 0 < self.fine_mode < self.grid / 3
        ):
            raise ValueError("grid must resolve fine_mode below the 2/3 cutoff")
        for name in (
            "nu",
            "dt",
            "cadence",
            "horizon",
            "shear_width",
            "window_width",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name, ratio in (
            ("cadence / dt", self.cadence / self.dt),
            ("horizon / cadence", self.horizon / self.cadence),
        ):
            if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-9):
                raise ValueError(f"{name} must be a positive integer")
        if not self.centers or self.normalization_samples < 2:
            raise ValueError(
                "centers and normalization quadrature are required"
            )
        if self.variation < 0 or any(
            not math.isfinite(fraction)
            or fraction < 0
            or not 0 <= fraction * self.variation < 1
            for fraction in (self.amplitude_variation, self.viscosity_variation)
        ):
            raise ValueError("variation must preserve positive physical scales")
        if (
            self.pulse_intervals < 1
            or self.pulse_intervals != int(self.pulse_intervals)
            or self.image_seed_offset < 0
            or any(
                not math.isfinite(value) or value < 0
                for value in (
                    self.pulse_amplitude,
                    self.pulse_jitter,
                )
            )
        ):
            raise ValueError("Invalid episode randomization or pulse settings")
        for width in (
            self.window_width,
            self.feedback_width,
            self.normalization_width,
        ):
            if width is not None and not 0 < width <= 2 * math.pi:
                raise ValueError("Window widths must lie in (0, 2*pi]")
        if (
            self.pulse_start_fraction is not None
            and not 0 <= self.pulse_start_fraction < 1
        ):
            raise ValueError("pulse_start_fraction must lie in [0, 1)")

    @property
    def interval_steps(self) -> int:
        """Number of PDE steps between image exposures."""
        return round(self.cadence / self.dt)

    @property
    def intervals(self) -> int:
        """Number of commands in the scored horizon."""
        return round(self.horizon / self.cadence)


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


def sample_episode(task: QuietingConfig, seed: int) -> Episode:
    """Sample physical variation independently of particle positions.

    Fixed draw positions keep each parameter's realization independent of
    which variations are enabled.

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
