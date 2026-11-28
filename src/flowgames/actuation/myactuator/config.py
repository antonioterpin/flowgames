"""Configuration for the MyActuator L-series CAN motor actuator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flowgames.actuation.config import ActuatorConfig
from flowgames.can import CanBitrate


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


def _coerce_feedback_motor_ids(
    config: ActuatorConfigMyActuator, motor_ids: tuple[int, ...]
) -> None:
    """Validate the ordered subset of motors whose feedback is read."""
    selected = config.feedback_motor_ids
    if selected is None:
        selected = motor_ids
    if not isinstance(selected, (tuple, list)) or not selected:
        raise ValueError("feedback_motor_ids must be a non-empty sequence.")
    if any(type(mid) is not int or mid not in motor_ids for mid in selected):
        raise ValueError("feedback_motor_ids must be a subset of motor_ids.")
    if len(set(selected)) != len(selected):
        raise ValueError("feedback_motor_ids must be unique.")
    object.__setattr__(config, "feedback_motor_ids", tuple(selected))


def _coerce_motor_limit(
    value: float | list[float] | tuple[float, ...], name: str, count: int
) -> tuple[float, ...]:
    """Normalize a finite scalar or per-motor sequence to a float tuple.

    Args:
        value: Scalar or sequence to normalize.
        name: Configuration field name used in validation errors.
        count: Required number of per-motor values.

    Returns:
        One finite float per motor.

    Raises:
        ValueError: If the input is unsupported, non-finite, or has the wrong
            length.
    """
    if isinstance(value, (int, float)):
        values = (value,) * count
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise ValueError(f"{name} must contain one finite number per motor.")
    if len(values) != count or any(
        not isinstance(entry, (int, float)) or not math.isfinite(entry)
        for entry in values
    ):
        raise ValueError(f"{name} must contain one finite number per motor.")
    return tuple(float(entry) for entry in values)


def _coerce_actuation_limits(
    config: ActuatorConfigMyActuator, motor_ids: tuple[int, ...]
) -> None:
    """Normalize and validate per-motor speed, current, and position limits.

    Args:
        config: Configuration whose actuation limits are normalized in place.
        motor_ids: Validated motor IDs that determine the required limit count.

    Raises:
        ValueError: If limits do not match the motors, are non-finite,
            non-positive, inconsistent, or unencodable.
    """
    speed = config.max_actuation_speed
    if isinstance(speed, (int, float)):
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

    currents = _coerce_motor_limit(
        config.max_actuation_current, "max_actuation_current", len(motor_ids)
    )
    object.__setattr__(config, "max_actuation_current", currents)
    lows = _coerce_motor_limit(
        config.position_min, "position_min", len(motor_ids)
    )
    object.__setattr__(config, "position_min", lows)
    highs = _coerce_motor_limit(
        config.position_max, "position_max", len(motor_ids)
    )
    object.__setattr__(config, "position_max", highs)
    tolerances = _coerce_motor_limit(
        config.position_tolerance, "position_tolerance", len(motor_ids)
    )
    object.__setattr__(config, "position_tolerance", tolerances)
    for current, low, high, tolerance in zip(
        currents,
        lows,
        highs,
        tolerances,
    ):
        if current < 10.0:
            raise ValueError(
                "max_actuation_current must be at least 10 mA, the smallest "
                "positive CAN current increment (0xA1, 0.01 A/LSB)."
            )
        if not 0 <= low < high <= 1:
            raise ValueError(
                "position_min/position_max must satisfy 0 <= min < max <= 1."
            )
        if tolerance <= 0:
            raise ValueError("position_tolerance must be positive.")
        if math.ceil(low * 36000) > math.floor(high * 36000):
            raise ValueError(
                "Position range must contain a representable CAN target."
            )
    # A4 speed limits use integer degrees/s; zero removes the speed cap.
    if any(not 1 <= v * 6 < 65536 for v in speed):
        raise ValueError("Position speed limit must encode as 1..65535 deg/s.")


def _validate_timing(config: ActuatorConfigMyActuator) -> None:
    """Validate positive feedback and setpoint-wait timeouts.

    Args:
        config: MyActuator configuration containing timing fields.

    Raises:
        ValueError: If a timeout is not positive or finite.
    """
    if type(config.read_timeout_ms) is not int or config.read_timeout_ms <= 0:
        raise ValueError("read_timeout_ms must be a positive integer.")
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
        feedback_motor_ids: Motors to request, wait for, and return in feedback,
            in this order. Defaults to all motor_ids. Other motors remain
            commandable without feedback in speed/current mode; wait=True or
            position commands require the addressed motors to be selected.
        max_actuation_speed: Maximum motor speed in RPM.  A scalar is
            broadcast to all motors; a sequence sets independent limits
            (one per motor_id).
        read_timeout_ms: Maximum wait for fresh feedback from all motors
            after sending status requests, in milliseconds.
        max_actuation_current: Current cap in mA, at least 10 mA: the smallest
            positive CAN current increment (0xA1, 0.01 A/LSB). Caps are
            quantized down. Set for the actual motor/load; signed 16-bit
            overflow is rejected when encoding commands.
        position_min: Lower angular bound in [0, 1] revolutions.
        position_max: Upper angular bound in [0, 1] revolutions.
        position_tolerance: Target-reached tolerance in revolutions.
        wait_timeout_s: Target-reached wait limit in seconds. In speed mode,
            expiry raises TimeoutError, so the controller sends the command
            again, up to max_attempts times; in position and current modes,
            it logs a warning. A missing initial position reference
            raises TimeoutError when waiting, or FeedbackTimeoutError otherwise.

    All limits accept scalars or one value per motor. Position maps
    normalized [-1, 1] linearly to [position_min, position_max].
    max_actuation_speed also limits A4 motion (RPM converted to integer deg/s).
    Bounds select an angular interval within one revolution. Fresh feedback
    establishes the reference revolution at the first position command; it
    stays fixed until a mode change. Accumulated turns remain internal.
    """

    channel: int = 0
    bitrate: CanBitrate = CanBitrate.RATE_1M
    motor_ids: tuple[int, ...] | None = None
    feedback_motor_ids: tuple[int, ...] | list[int] | None = None
    max_actuation_speed: tuple[float, ...] | float = (
        60.0  # RPM, scalar or per-motor
    )
    max_actuation_current: tuple[float, ...] | list[float] | float = 50.0  # mA
    position_min: tuple[float, ...] | list[float] | float = 0.0  # turns
    position_max: tuple[float, ...] | list[float] | float = 1.0  # turns
    position_tolerance: tuple[float, ...] | list[float] | float = 0.01  # turns
    read_timeout_ms: int = 50  # milliseconds
    wait_timeout_s: float = 2.0  # seconds

    def __post_init__(self) -> None:
        """Validates the configuration parameters.

        Raises:
            ValueError: If motor IDs, limits, bitrate, or timing are invalid.
        """
        super().__post_init__()
        if type(self.channel) is not int or self.channel < 0:
            raise ValueError("channel must be a non-negative integer.")
        _coerce_bitrate(self)
        # motor_ids is safety-critical: no silent single-phantom-motor
        # default. build_motor_layout must inject it; if it didn't, fail
        # loudly here instead of commanding an unintended motor 1.
        motor_ids = _coerce_motor_ids(self)
        _coerce_feedback_motor_ids(self, motor_ids)
        _coerce_actuation_limits(self, motor_ids)
        _validate_timing(self)
