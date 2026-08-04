"""Configuration for the MyActuator L-series CAN motor actuator."""

from dataclasses import dataclass

from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.hw.myactuator.protocol import CanBitrate


@dataclass(frozen=True)
class ActuatorConfigMyActuator(ActuatorConfig):
    """Configuration for MyActuator L-series CAN motors.

    Attributes:
        channel: Kvaser CAN channel index (0-based).
        bitrate: CAN bus bitrate.
        motor_ids: Tuple of CAN IDs for the motors to control (each in
            1..32). **Required** -- there is no safe default for a motor
            list, so a missing value raises rather than silently
            commanding a phantom motor 1.
        max_actuation_speed: Maximum motor speed in RPM.  A scalar is
            broadcast to all motors; a sequence sets independent limits
            (one per motor_id).
        inter_frame_delay_s: Delay inserted between writes to different motors
            in a single command batch, in seconds.
        read_timeout_ms: Per-read timeout hint for CAN frame reception,
            in milliseconds.
        feedback_stale_after_s: A motor's feedback is reported as NaN if
            no fresh reply has been decoded within this many seconds.
        wait_timeout_s: Upper bound (seconds) on a blocking
            ``apply(wait=True)`` call before it gives up and logs.
    """

    channel: int = 0
    bitrate: CanBitrate = CanBitrate.RATE_1M
    motor_ids: tuple[int, ...] | None = None
    max_actuation_speed: tuple[float, ...] | float = (
        60.0  # RPM, scalar or per-motor
    )
    inter_frame_delay_s: float = 0.002  # seconds
    read_timeout_ms: int = 50  # milliseconds
    feedback_stale_after_s: float = 0.2  # seconds
    wait_timeout_s: float = 2.0  # seconds

    def __post_init__(self) -> None:  # noqa: PLR0912
        """Validates the configuration parameters."""
        super().__post_init__()
        if self.actuation_mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode: {self.actuation_mode}. "
                "MyActuator only supports 'speed' mode."
            )
        if not isinstance(self.channel, int) or self.channel < 0:
            raise ValueError("channel must be a non-negative integer.")
        # YAML loads bitrate as a plain string; coerce to CanBitrate.
        bitrate = self.bitrate
        if isinstance(bitrate, str) and not isinstance(bitrate, CanBitrate):
            try:
                object.__setattr__(self, "bitrate", CanBitrate(bitrate))
            except ValueError as e:
                valid = [b.value for b in CanBitrate]
                raise ValueError(
                    f"Unsupported bitrate '{bitrate}'. Valid values: {valid}"
                ) from e
        if not isinstance(self.bitrate, CanBitrate):
            valid = [b.value for b in CanBitrate]
            raise ValueError(
                "bitrate must be a CanBitrate (or a valid bitrate string), "
                f"got {self.bitrate!r}. Valid values: {valid}"
            )
        # motor_ids is safety-critical: no silent single-phantom-motor
        # default. build_motor_layout must inject it; if it didn't, fail
        # loudly here instead of commanding an unintended motor 1.
        if self.motor_ids is None:
            raise ValueError(
                "motor_ids is required for MyActuator and was not set. "
                "It is normally injected by build_config.build_motor_layout "
                "from the selected cylinders / propellers."
            )
        # YAML loads sequences as lists; coerce to tuple for frozen dataclass.
        motor_ids = self.motor_ids
        if isinstance(motor_ids, list):
            object.__setattr__(self, "motor_ids", tuple(motor_ids))
            motor_ids = self.motor_ids
        if not motor_ids:
            raise ValueError("motor_ids must not be empty.")
        for mid in motor_ids:
            if not isinstance(mid, int) or not (1 <= mid <= 32):
                raise ValueError(
                    "Each motor_id must be an integer in range 1..32, got"
                    f" {mid!r}."
                )
        if len(set(motor_ids)) != len(motor_ids):
            raise ValueError(f"motor_ids must be unique, got {motor_ids!r}.")
        # Coerce max_actuation_speed: scalar -> broadcast tuple, list -> tuple.
        mas = self.max_actuation_speed
        if isinstance(mas, (int, float)) and not isinstance(mas, (list, tuple)):
            object.__setattr__(
                self,
                "max_actuation_speed",
                tuple(float(mas) for _ in motor_ids),
            )
        elif isinstance(mas, (list, tuple)):
            object.__setattr__(
                self,
                "max_actuation_speed",
                tuple(float(v) for v in mas),
            )
        mas = self.max_actuation_speed
        if not isinstance(mas, tuple) or len(mas) != len(motor_ids):
            raise ValueError(
                "max_actuation_speed must be a scalar or a sequence with one"
                f" entry per motor_id ({len(motor_ids)}), got"
                f" {len(mas) if isinstance(mas, tuple) else mas!r}."
            )
        if any(v <= 0 for v in mas):
            raise ValueError(
                "Every max_actuation_speed entry must be a positive number."
            )
        if (
            not isinstance(self.inter_frame_delay_s, (int, float))
            or self.inter_frame_delay_s < 0
        ):
            raise ValueError(
                "inter_frame_delay_s must be a non-negative number."
            )
        if (
            not isinstance(self.read_timeout_ms, int)
            or self.read_timeout_ms <= 0
        ):
            raise ValueError("read_timeout_ms must be a positive integer.")
        if (
            not isinstance(self.feedback_stale_after_s, (int, float))
            or self.feedback_stale_after_s <= 0
        ):
            raise ValueError(
                "feedback_stale_after_s must be a positive number."
            )
        if (
            not isinstance(self.wait_timeout_s, (int, float))
            or self.wait_timeout_s <= 0
        ):
            raise ValueError("wait_timeout_s must be a positive number.")
