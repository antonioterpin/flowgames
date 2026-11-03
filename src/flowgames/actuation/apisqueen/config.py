"""Configuration for the Apisqueen Actuator."""

from dataclasses import dataclass

from flowgames.actuation.actuator import ActuatorConfig


@dataclass(frozen=True)
class ActuatorConfigApisqueen(ActuatorConfig):
    """Configuration for the Actuator."""

    port: str = "/dev/ttyUSB0"
    baud_rate: int = 115200
    n_actuators: int = 3
    max_actuation_speed: float = 0.25  # Unnormalized max speed command

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        super().__post_init__()
        if self.actuation_mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode: {self.actuation_mode}. "
                f"Supported modes are: ['speed']"
            )
        if not isinstance(self.baud_rate, int) or self.baud_rate not in [
            115200
        ]:
            raise ValueError("baud_rate must be 115200.")
        if not isinstance(self.n_actuators, int) or self.n_actuators <= 0:
            raise ValueError("n_actuators must be a positive integer.")
        if not isinstance(self.port, str) or len(self.port) == 0:
            raise ValueError("port must be a non-empty string.")
        if (
            not isinstance(self.max_actuation_speed, (int, float))
            or self.max_actuation_speed <= 0
        ):
            raise ValueError("max_actuation_speed must be a positive number.")
