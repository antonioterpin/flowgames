"""Configuration of the quieting simulation and trajectory splits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.sim_water_channel.quieting_config import QuietingConfig

ESTIMATOR_NAMES = ("specialist0", "specialist1", "reference")


@dataclass(frozen=True)
class Imaging:
    """Tracer seeding and camera calibration for the quieting study.

    Attributes:
        size: Square image side in pixels.
        density: Particle count per pixel.
        diameter: Gaussian particle diameter in pixels.
        intensity: Peak intensity before eight-bit clipping.
        pad: Discarded image halo in pixels.
    """

    size: int
    density: float
    diameter: float
    intensity: float
    pad: int


@dataclass(frozen=True)
class Controller:
    """PID gains and independent broad/correction acceleration limits.

    Attributes:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Measurement derivative gain.
        derivative_tau: Derivative filter time constant in seconds.
        bounds: Broad and correction acceleration limits.
        local_kp: Optional proportional gain for correction channels.
        local_kd: Optional derivative gain for correction channels.
    """

    kp: float
    ki: float
    kd: float
    derivative_tau: float
    bounds: tuple[float, float]
    local_kp: float | None = None
    local_kd: float | None = None

    def __post_init__(self) -> None:
        """Require finite, nonnegative feedback gains and filter time."""
        values = [self.kp, self.ki, self.kd, self.derivative_tau]
        values.extend(
            x for x in (self.local_kp, self.local_kd) if x is not None
        )
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError(
                "Gains and filter time must be finite and nonnegative"
            )

    def limits(self, channels: int) -> tuple[float, ...]:
        """Expand the local acceleration limit over the correction array."""
        return (self.bounds[0],) + (self.bounds[1],) * (channels - 1)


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

    task: QuietingConfig
    controller: Controller
    camera: Imaging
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
    """Construct the full study from resolved settings."""
    task = dict(raw["task"])
    task["centers"] = tuple(tuple(c) for c in task["centers"])
    controller = dict(raw["controller"])
    controller["bounds"] = tuple(controller["bounds"])
    training = dict(raw["training"])
    training["seeds"] = tuple(training["seeds"])
    return Study(
        task=QuietingConfig(**task),
        controller=Controller(**controller),
        camera=Imaging(**raw["camera"]),
        objective=Objective(**raw["objective"]),
        training=Training(**training),
        estimators=tuple(raw["estimators"]),
        splits={k: tuple(v) for k, v in raw["splits"].items()},
        teachers=tuple(raw["teachers"]),
        snapshot_stride=raw["snapshot_stride"],
    )


def load_study(path: Path) -> Study:
    """Load the full study configuration."""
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
