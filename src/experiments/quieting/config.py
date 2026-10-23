"""Configuration of the quieting simulation and trajectory splits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import goggles as gg

IMAGE_BIT_DEPTH = 8
ESTIMATOR_NAMES = ("specialist0", "specialist1", "reference")


@dataclass(frozen=True)
class Task:
    """Physical parameters on the periodic square [0, 2π)².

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
                raise ValueError("Window widths must lie in (0, 2π]")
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
class Controller:
    """Shared PID gains and independent broad/fine acceleration limits.

    Attributes:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Measurement derivative gain.
        derivative_tau: Derivative filter time constant in seconds.
        bounds: Broad/fine acceleration limits.
    """

    kp: float
    ki: float
    kd: float
    derivative_tau: float
    bounds: tuple[float, float]


@dataclass(frozen=True)
class Camera:
    """Persistent Gaussian tracers rendered by SynthPix in eight-bit images.

    Attributes:
        size: Square image side in pixels.
        density: Mean particle count per pixel.
        diameter: Gaussian particle diameter in pixels.
        intensity: Peak intensity before clipping to [0, 255].
        pad: Discarded image halo in pixels.
    """

    size: int
    density: float
    diameter: float
    intensity: float
    pad: int


@dataclass(frozen=True)
class Study:
    """Simulation parameters and disjoint trajectory-level data splits."""

    task: Task
    controller: Controller
    camera: Camera
    estimators: tuple[dict[str, Any], ...]
    splits: dict[str, tuple[int, ...]]
    teachers: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject overlapping cohorts and invalid collection settings."""
        seeds = [seed for split in self.splits.values() for seed in split]
        if set(self.splits) != {"train", "validation", "test"} or len(
            seeds
        ) != len(set(seeds)):
            raise ValueError(
                "train, validation and test seeds must be disjoint"
            )
        if any(not v for v in self.splits.values()) or any(
            s < 0 for s in seeds
        ):
            raise ValueError("splits must contain nonnegative seeds")
        if tuple(e["name"] for e in self.estimators) != ESTIMATOR_NAMES:
            raise ValueError("Expected specialist0, specialist1, reference")
        allowed = {*ESTIMATOR_NAMES, "whole_frame_oracle", "ideal_pair"}
        if (
            not self.teachers
            or len(set(self.teachers)) != len(self.teachers)
            or not set(self.teachers) <= allowed
        ):
            raise ValueError("Teacher policies must be supported and unique")
        if len(self.controller.bounds) != 2:
            raise ValueError("Two actuator bounds are required")
        scales = (
            *self.controller.bounds,
            self.camera.size,
            self.camera.density,
            self.camera.diameter,
            self.camera.intensity,
            self.camera.pad,
        )
        if any(not math.isfinite(x) or x <= 0 for x in scales):
            raise ValueError("Camera and actuator scales must be positive")
        if (
            not math.isfinite(self.controller.derivative_tau)
            or self.controller.derivative_tau < 0
        ):
            raise ValueError("Derivative filter time must be nonnegative")


def from_config(raw: dict[str, Any]) -> Study:
    """Construct collection settings from a resolved Hydra/Goggles config."""
    task = dict(raw["task"])
    task["centers"] = tuple(tuple(c) for c in task["centers"])
    controller = dict(raw["controller"])
    controller["bounds"] = tuple(controller["bounds"])
    return Study(
        task=Task(**task),
        controller=Controller(**controller),
        camera=Camera(**raw["camera"]),
        estimators=tuple(raw["estimators"]),
        splits={k: tuple(v) for k, v in raw["splits"].items()},
        teachers=tuple(raw["teachers"]),
    )


def load_study(path: Path) -> Study:
    """Load simulation and collection settings with Goggles."""
    return from_config(dict(gg.load_configuration(str(path))))
