"""Configuration for channel tracking and selection training."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from flowgames.sim_water_channel.channel_tracking import ChannelConfig


@dataclass(frozen=True)
class Imaging:
    """Tracer seeding and camera calibration for channel tracking.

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
    """PI gains and common actuator acceleration bound."""

    kp: float = 5.0
    ki: float = 10.0
    max_acceleration: float = 50 / 1045

    def __post_init__(self):
        """Require finite gains and a positive acceleration limit."""
        if (
            not all(
                math.isfinite(v)
                for v in (self.kp, self.ki, self.max_acceleration)
            )
            or min(self.kp, self.ki) < 0
            or self.max_acceleration <= 0
        ):
            raise ValueError(
                "PI gains must be nonnegative and acceleration limit positive"
            )

    def limits(self, channels):
        """Apply the same acceleration bound to each independent actuator."""
        return (self.max_acceleration,) * channels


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
    """Fixed physics, estimator library and episode-level partitions."""

    task: ChannelConfig
    controller: Controller
    camera: Imaging
    training: Training
    estimators: tuple
    selectable_count: int = 2
    collection_selectable_count: int = 2


def load(path):
    """Load a resolved study configuration."""
    raw = yaml.safe_load(Path(path).read_text())
    return Study(
        ChannelConfig(**raw["task"]),
        Controller(**raw["controller"]),
        Imaging(**raw["camera"]),
        Training(**raw["training"]),
        tuple(raw["estimators"]),
        raw.get("selectable_count", 2),
        raw.get("collection_selectable_count", 2),
    )
