"""Settings for the Optolution camera and its illumination controller."""

from dataclasses import dataclass

from flowgames.vision.config import CameraConfig


@dataclass(frozen=True)
class TriggeredCameraConfig(CameraConfig):
    """Config for a laser-triggered camera (e.g. Optolution).

    Adds the laser the camera owns and drives. Only cameras that need
    illumination use this; the base CameraConfig stays laser-free.
    """

    detect_laser_port: bool = False
    laser_port: str = "/dev/ttyUSB0"
    laser_name: str = "laser"
    laser_baud_rate: int = 9600
    laser_freq: int = 1
    laser_ener_percent: int = 50
    laser_interf: int = 0

    def __post_init__(self) -> None:
        """Validate the triggered camera configuration."""
        super().__post_init__()
        if not isinstance(self.laser_port, str) or not self.laser_port:
            raise ValueError("'laser_port' must be a non-empty string.")
        if not isinstance(self.laser_name, str) or not self.laser_name:
            raise ValueError("'laser_name' must be a non-empty string.")
