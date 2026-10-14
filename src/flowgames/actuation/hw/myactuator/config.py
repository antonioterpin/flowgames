"""Configuration for the MyActuator L-series CAN motor actuator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.hw.myactuator.protocol import CanBitrate


def _coerce_bitrate(config: ActuatorConfigMyActuator) -> None:
    """Normalize a YAML bitrate string to ``CanBitrate`` and validate it.

    Args:
        config: Configuration whose bitrate is normalized in place.

    Raises:
        ValueError: If the bitrate is not a supported ``CanBitrate`` value.
    """
    bitrate = config.bitrate
    if isinstance(bitrate, str) and not isinstance(bitrate, CanBitrate):
        try:
            object.__setattr__(config, "bitrate", CanBitrate(bitrate))
        except ValueError as error:
            valid = [candidate.value for candidate in CanBitrate]
            raise ValueError(
                f"Unsupported bitrate '{bitrate}'. Valid values: {valid}"
            ) from error
    if not isinstance(config.bitrate, CanBitrate):
        valid = [candidate.value for candidate in CanBitrate]
        raise ValueError(
            "bitrate must be a CanBitrate (or a valid bitrate string), "
            f"got {config.bitrate!r}. Valid values: {valid}"
        )


def _coerce_motor_ids(config: ActuatorConfigMyActuator) -> tuple[int, ...]:
    """Normalize and validate the safety-critical motor-id sequence.

    Args:
        config: Configuration whose motor IDs are normalized in place.

    Returns:
        The validated tuple of unique motor IDs.

    Raises:
        ValueError: If motor IDs are absent, empty, duplicated, or outside the
            supported integer range.
    """
    if config.motor_ids is None:
        raise ValueError(
            "motor_ids is required for MyActuator and was not set. "
            "It is normally injected by build_config.build_motor_layout "
            "from the selected cylinders / propellers."
        )
    motor_ids = config.motor_ids
    if isinstance(motor_ids, list):
        object.__setattr__(config, "motor_ids", tuple(motor_ids))
        motor_ids = config.motor_ids
    if not motor_ids:
        raise ValueError("motor_ids must not be empty.")
    for motor_id in motor_ids:
        if type(motor_id) is not int or not (1 <= motor_id <= 32):
            raise ValueError(
                "Each motor_id must be an integer in range 1..32, got"
                f" {motor_id!r}."
            )
    if len(set(motor_ids)) != len(motor_ids):
        raise ValueError(f"motor_ids must be unique, got {motor_ids!r}.")
    return motor_ids


def _coerce_speed_limits(
    config: ActuatorConfigMyActuator, motor_ids: tuple[int, ...]
) -> None:
    """Broadcast or normalize per-motor speed limits, then validate them.

    Args:
        config: Configuration whose speed limits are normalized in place.
        motor_ids: Validated motor IDs that determine the required limit count.

    Raises:
        ValueError: If speed limits do not match the motors or contain a
            non-positive value.
    """
    speed = config.max_actuation_speed
    if isinstance(speed, (int, float)) and not isinstance(speed, (list, tuple)):
        object.__setattr__(
            config,
            "max_actuation_speed",
            tuple(float(speed) for _ in motor_ids),
        )
    elif isinstance(speed, (list, tuple)):
        object.__setattr__(
            config,
            "max_actuation_speed",
            tuple(float(value) for value in speed),
        )
    speed = config.max_actuation_speed
    if not isinstance(speed, tuple) or len(speed) != len(motor_ids):
        raise ValueError(
            "max_actuation_speed must be a scalar or a sequence with one"
            f" entry per motor_id ({len(motor_ids)}), got"
            f" {len(speed) if isinstance(speed, tuple) else speed!r}."
        )
    if any(not math.isfinite(value) or value <= 0 for value in speed):
        raise ValueError(
            "Every max_actuation_speed entry must be a positive number "
            "and finite."
        )


def _validate_timing(config: ActuatorConfigMyActuator) -> None:
    """Validate non-negative/positive timing fields.

    Args:
        config: MyActuator configuration containing timing fields.

    Raises:
        ValueError: If an inter-frame delay is negative or a timeout is not
            positive.
    """
    if (
        not isinstance(config.inter_frame_delay_s, (int, float))
        or not math.isfinite(config.inter_frame_delay_s)
        or config.inter_frame_delay_s < 0
    ):
        raise ValueError("inter_frame_delay_s must be a non-negative number.")
    if (
        not isinstance(config.read_timeout_ms, int)
        or config.read_timeout_ms <= 0
    ):
        raise ValueError("read_timeout_ms must be a positive integer.")
    if (
        not isinstance(config.feedback_stale_after_s, (int, float))
        or not math.isfinite(config.feedback_stale_after_s)
        or config.feedback_stale_after_s <= 0
    ):
        raise ValueError("feedback_stale_after_s must be a positive number.")
    if (
        not isinstance(config.wait_timeout_s, (int, float))
        or not math.isfinite(config.wait_timeout_s)
        or config.wait_timeout_s <= 0
    ):
        raise ValueError("wait_timeout_s must be a positive number.")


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

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        super().__post_init__()
        if self.actuation_mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode: {self.actuation_mode}. "
                "MyActuator only supports 'speed' mode."
            )
        if type(self.channel) is not int or self.channel < 0:
            raise ValueError("channel must be a non-negative integer.")
        _coerce_bitrate(self)
        # motor_ids is safety-critical: no silent single-phantom-motor
        # default. build_motor_layout must inject it; if it didn't, fail
        # loudly here instead of commanding an unintended motor 1.
        motor_ids = _coerce_motor_ids(self)
        _coerce_speed_limits(self, motor_ids)
        _validate_timing(self)
