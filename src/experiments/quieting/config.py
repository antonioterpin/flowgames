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
class Objective:
    """True work-area RMS tolerance, dwell time and normalized effort weight.

    Attributes:
        tolerance: Maximum usable work-area RMS velocity error.
        hold: Required continuous in-band duration in seconds.
        effort_weight: Weight of time-averaged squared normalized commands.
    """

    tolerance: float
    hold: float
    effort_weight: float


@dataclass(frozen=True)
class Training:
    """Image-only classification and validation checkpoint selection.

    Attributes:
        seeds: Router initialization and batch-sampling seeds.
        steps: Total optimizer updates per seed.
        batch_size: Image pairs per training and validation batch.
        validation_interval: Updates between validation evaluations.
        learning_rate: Adam learning rate.
        router: FlowGym encoder and head configuration.
    """

    seeds: tuple[int, ...]
    steps: int
    batch_size: int
    validation_interval: int
    learning_rate: float
    router: dict[str, Any]


@dataclass(frozen=True)
class Study:
    """Task, fixed DIS library and disjoint episode-level data splits.

    Attributes:
        task: Physical parameters and integration settings.
        controller: Shared controller configuration.
        camera: Particle rendering settings.
        objective: True-state scoring parameters.
        training: ART of PIV training settings.
        estimators: Two specialists followed by the fixed reference.
        splits: Disjoint train, validation and test episode seeds.
        teachers: Policies used to collect image-pair training data.
        snapshot_stride: Command intervals between spatial snapshots.
    """

    task: Task
    controller: Controller
    camera: Camera
    objective: Objective
    training: Training
    estimators: tuple[dict[str, Any], ...]
    splits: dict[str, tuple[int, ...]]
    teachers: tuple[str, ...]
    snapshot_stride: int

    def __post_init__(self) -> None:
        """Validate settings after loading or applying an intervention."""
        _validate_study(self)


def from_config(raw: dict[str, Any]) -> Study:
    """Construct the full study from resolved Hydra or Goggles settings."""
    task = dict(raw["task"])
    task["centers"] = tuple(tuple(c) for c in task["centers"])
    controller = dict(raw["controller"])
    controller["bounds"] = tuple(controller["bounds"])
    training = dict(raw["training"])
    training["seeds"] = tuple(training["seeds"])
    return Study(
        task=Task(**task),
        controller=Controller(**controller),
        camera=Camera(**raw["camera"]),
        objective=Objective(**raw["objective"]),
        training=Training(**training),
        estimators=tuple(raw["estimators"]),
        splits={k: tuple(v) for k, v in raw["splits"].items()},
        teachers=tuple(raw["teachers"]),
        snapshot_stride=raw["snapshot_stride"],
    )


def load_study(path: Path) -> Study:
    """Load the full study using Goggles' configuration loader."""
    return from_config(dict(gg.load_configuration(str(path))))


def _validate_study(study: Study) -> None:
    seeds = [seed for split in study.splits.values() for seed in split]
    if set(study.splits) != {"train", "validation", "test"} or len(
        seeds
    ) != len(set(seeds)):
        raise ValueError("train, validation and test seeds must be disjoint")
    if any(not v for v in study.splits.values()) or any(s < 0 for s in seeds):
        raise ValueError("splits must contain nonnegative seeds")
    if len(study.estimators) != 3:
        raise ValueError("The library requires two specialists and a reference")
    if tuple(e["name"] for e in study.estimators) != ESTIMATOR_NAMES:
        raise ValueError(
            "Estimator order must be specialist0, specialist1, reference"
        )
    if len(study.controller.bounds) != 2 or not study.training.seeds:
        raise ValueError("Two command limits and router seeds are required")
    if len(set(study.training.seeds)) != len(study.training.seeds):
        raise ValueError("Router seeds must be unique")
    if not study.teachers or len(set(study.teachers)) != len(study.teachers):
        raise ValueError("Teacher policies must be nonempty and unique")
    if not set(study.teachers) <= {
        *ESTIMATOR_NAMES,
        "whole_frame_oracle",
        "ideal_pair",
    }:
        raise ValueError("Unsupported collection teacher")
    positive = (
        *study.controller.bounds,
        study.camera.size,
        study.camera.density,
        study.camera.diameter,
        study.camera.intensity,
        study.camera.pad,
        study.objective.tolerance,
        study.objective.hold,
        study.training.steps,
        study.training.batch_size,
        study.training.validation_interval,
        study.training.learning_rate,
        study.snapshot_stride,
    )
    if any(not math.isfinite(x) or x <= 0 for x in positive):
        raise ValueError(
            "Camera, controller and training scales must be positive"
        )
    if study.controller.derivative_tau < 0 or study.objective.effort_weight < 0:
        raise ValueError("Filter time and effort weight must be nonnegative")
