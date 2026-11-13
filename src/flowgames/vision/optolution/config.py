"""Settings for the Optolution camera and its illumination controller."""

from dataclasses import dataclass

from flowgames.vision.config import CameraConfig


@dataclass(frozen=True)
class TriggeredCameraConfig(CameraConfig):
    """Config for a laser-triggered camera (e.g. Optolution).

    Adds the illumination the camera owns and drives. Only cameras that need
    illumination use this; the base CameraConfig stays laser-free.

    ``illumination`` picks what lights the frames. ``laser``: the laser
    controller triggers each frame and fires its pulse pair. ``led``: the
    camera free-runs at ``frame_rate`` and fires an LED wired to its Line1
    (flash A) and Line2 (flash B) itself, ``led_pulse_us`` long and
    ``laser_interf`` apart, where the laser's pulses fell.
    ``camera_id`` (a model name or a serial) picks the camera when several
    are attached; unset opens the first one listed. ``gain`` (dB) fixes the
    camera's gain with auto gain off; unset leaves the gain as the camera
    has it.
    """

    detect_laser_port: bool = False
    laser_port: str = "/dev/ttyUSB0"
    laser_name: str = "laser"
    laser_baud_rate: int = 9600
    laser_freq: int = 1
    laser_ener_percent: int = 50
    laser_interf: int = 0
    illumination: str = "laser"
    led_pulse_us: int = 1000
    camera_id: str | int | None = None
    gain: float | None = None

    def __post_init__(self) -> None:
        """Validate the triggered camera configuration."""
        super().__post_init__()
        if not isinstance(self.laser_port, str) or not self.laser_port:
            raise ValueError("'laser_port' must be a non-empty string.")
        if not isinstance(self.laser_name, str) or not self.laser_name:
            raise ValueError("'laser_name' must be a non-empty string.")
        if self.illumination not in ("laser", "led"):
            raise ValueError("'illumination' must be 'laser' or 'led'.")
        if self.illumination == "led" and self.triggered_mode:
            raise ValueError(
                "LED illumination free-runs the camera; set "
                "'triggered_mode: false'."
            )
        if not isinstance(self.led_pulse_us, int) or self.led_pulse_us <= 0:
            raise ValueError("'led_pulse_us' must be a positive integer.")
        if self.gain is not None and (
            isinstance(self.gain, bool)
            or not isinstance(self.gain, int | float)
        ):
            raise ValueError("'gain' must be a number of dB, or unset.")
