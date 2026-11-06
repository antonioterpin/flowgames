"""Shared actuator settings, independent of device backends."""

from dataclasses import dataclass
from typing import Literal

import goggles as gg

from flowgames.actuation.models import ACTUATOR_MODELS, ActuatorModelName

__all__ = ["ActuationMode", "ActuatorConfig", "ActuatorModelName"]

ActuationMode = Literal["speed", "current", "position"]


@dataclass(frozen=True)
class ActuatorConfig(gg.PrettyConfig):
    """Configuration for the Actuator."""

    name: str = "flowgames.actuation"
    info_topic: str = (
        "system.info"  # topic to publish actuator state (e.g. "ready")
    )
    sim_publish_topic: str = (
        "actuator.command"  # topic for sim to publish applied commands
    )
    actuation_mode: ActuationMode = "speed"
    actuator_model: ActuatorModelName = "Apisqueen"
    max_attempts: int = 10
    first_episode_number: int = 0

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        if self.actuator_model not in ACTUATOR_MODELS:
            raise ValueError(
                f"Unsupported actuator model: {self.actuator_model}. "
                f"Supported models are: {list(ACTUATOR_MODELS.keys())}"
            )
        if not isinstance(self.info_topic, str) or len(self.info_topic) == 0:
            raise ValueError("info_topic must be a non-empty string.")
        if (
            not isinstance(self.sim_publish_topic, str)
            or not self.sim_publish_topic
        ):
            raise ValueError("sim_publish_topic must be a non-empty string.")
        if self.actuation_mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode: {self.actuation_mode}. "
                "Supported modes are: ['speed', 'current', 'position']"
            )
        if not isinstance(self.max_attempts, int) or self.max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer.")
        if not isinstance(self.name, str) or len(self.name) == 0:
            raise ValueError("name must be a non-empty string.")
        if (
            not isinstance(self.first_episode_number, int)
            or self.first_episode_number < 0
        ):
            raise ValueError(
                "first_episode_number must be a non-negative integer."
            )
