"""GSV-3 torque sensor settings shared by hardware and simulation."""

from dataclasses import dataclass, field

import goggles as gg
from typing_extensions import Self


@dataclass(frozen=True)
class TorqueSensorConfig(gg.PrettyConfig):
    """Configuration for the Torque Sensor."""

    name: str = "flowgames.torque_sensor"
    first_episode_number: int = 0
    info_topic: str = "system.info"
    port: str = "/dev/ttyUSB0"
    baud_rate: int = 38400
    timeout: float = 1.0  # for connection, in seconds
    filter_configs: list[gg.filters.FilterConfig] = field(default_factory=list)
    sim_config: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string.")
        if (
            not isinstance(self.first_episode_number, int)
            or self.first_episode_number < 0
        ):
            raise ValueError(
                "first_episode_number must be a non-negative integer."
            )
        if not isinstance(self.port, str) or not self.port:
            raise ValueError("port must be a non-empty string.")
        if not isinstance(self.info_topic, str) or not self.info_topic:
            raise ValueError("info_topic must be a non-empty string.")
        if not isinstance(self.baud_rate, int) or self.baud_rate not in [38400]:
            raise ValueError("baud_rate must be 38400.")
        if not isinstance(self.timeout, (int, float)) or self.timeout <= 0:
            raise ValueError("timeout must be a positive number.")

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """Creates a TorqueSensorConfig from a configuration dictionary.

        Args:
            config: The configuration dictionary.

        Returns:
            TorqueSensorConfig: The created TorqueSensorConfig instance.
        """
        cfg = dict(config)

        cfg["filter_configs"] = [
            gg.filters.FilterConfig.from_config(fc)
            for fc in cfg.get("filter_configs", [])
        ]

        return super().from_config(cfg)
