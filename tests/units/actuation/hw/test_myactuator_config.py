"""MyActuator config validation tests: coercion, range, per-motor speed."""

import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.hw.myactuator.protocol import CanBitrate


def test_config_motor_ids_coerced_from_list() -> None:
    """YAML loads sequences as lists; the config coerces them to tuple.

    Without this coercion a user's YAML config would fail at construction
    time because the frozen dataclass stores motor_ids as a tuple.
    """
    cfg = ActuatorConfigMyActuator(
        name="myactuator",
        actuator_model="MyActuator",
        motor_ids=[1, 2],  # type: ignore[arg-type]
    )
    assert isinstance(
        cfg.motor_ids, tuple
    ), f"A YAML list must be coerced to a tuple, got {type(cfg.motor_ids)}"
    assert cfg.motor_ids == (
        1,
        2,
    ), f"motor_ids must survive coercion, got {cfg.motor_ids}"


def test_config_bitrate_coerced_from_string() -> None:
    """A plain string bitrate (as loaded from YAML) is coerced to CanBitrate.

    This ensures that YAML configs using '500K' work identically to those
    that pass CanBitrate.RATE_500K directly.
    """
    cfg = ActuatorConfigMyActuator(
        name="myactuator",
        actuator_model="MyActuator",
        motor_ids=(1,),
        bitrate="500K",  # type: ignore[arg-type]
    )
    assert (
        cfg.bitrate is CanBitrate.RATE_500K
    ), f"A string bitrate must become a CanBitrate, got {cfg.bitrate!r}"


def test_config_requires_motor_ids() -> None:
    """motor_ids has no default: a missing value raises loudly.

    A silent (1,) fallback could command an unintended phantom motor, so
    a config that never had motor_ids injected must fail at construction.
    """
    with pytest.raises(ValueError, match="motor_ids is required"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
        )


def test_config_rejects_duplicate_motor_ids() -> None:
    """Duplicate motor IDs collapse silently downstream; reject them."""
    with pytest.raises(ValueError, match="unique"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1, 1, 2),
        )


@pytest.mark.parametrize("value", [0.0, -0.1])
def test_config_rejects_non_positive_feedback_stale_after(value: float) -> None:
    """A non-positive staleness window would make every reading look fresh."""
    with pytest.raises(ValueError, match="feedback_stale_after_s"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            feedback_stale_after_s=value,
        )


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_config_rejects_non_positive_wait_timeout(value: float) -> None:
    """A non-positive wait timeout would make apply(wait=True) never block."""
    with pytest.raises(ValueError, match="wait_timeout_s"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            wait_timeout_s=value,
        )


@pytest.mark.parametrize("channel", [-1, -100])
def test_config_rejects_negative_channel(channel: int) -> None:
    """A negative CAN channel index is meaningless and is caught early."""
    with pytest.raises(ValueError, match="channel must be a non-negative"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            channel=channel,
        )


@pytest.mark.parametrize("bitrate", ["invalid", "2M", "0", ""])
def test_config_rejects_unknown_bitrate(bitrate: str) -> None:
    """An unrecognised bitrate string cannot be mapped to a Kvaser constant."""
    with pytest.raises(ValueError, match="Unsupported bitrate"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            bitrate=bitrate,  # type: ignore[arg-type]
        )


def test_config_rejects_empty_motor_ids() -> None:
    """At least one motor ID must be provided; an empty list is invalid."""
    with pytest.raises(ValueError, match="motor_ids must not be empty"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(),
        )


@pytest.mark.parametrize("motor_id", [0, 33, -1])
def test_config_rejects_out_of_range_motor_id(motor_id: int) -> None:
    """Motor IDs outside 1..32 are not addressable on L-series CAN."""
    with pytest.raises(ValueError, match="must be an integer in range"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(motor_id,),
        )


@pytest.mark.parametrize("speed", [-1.0, 0.0])
def test_config_rejects_non_positive_max_speed(speed: float) -> None:
    """A zero or negative max speed (RPM) makes normalization meaningless."""
    with pytest.raises(ValueError, match="entry must be a positive number"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            max_actuation_speed=speed,
        )


@pytest.mark.parametrize("mode", ["current", "position"])
def test_config_rejects_unsupported_actuation_mode(mode: str) -> None:
    """MyActuator L-series only supports closed-loop speed control over CAN."""
    with pytest.raises(
        ValueError, match="MyActuator only supports 'speed' mode"
    ):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            # intentional: passes bad mode to assert it is rejected
            actuation_mode=mode,  # pyright: ignore[reportArgumentType]
        )


def test_config_rejects_non_positive_read_timeout() -> None:
    """A zero read timeout would prevent any CAN reply from being received."""
    with pytest.raises(
        ValueError, match="read_timeout_ms must be a positive integer"
    ):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            read_timeout_ms=0,
        )


def test_config_rejects_negative_inter_frame_delay() -> None:
    """A negative inter-frame delay is physically impossible."""
    with pytest.raises(
        ValueError, match="inter_frame_delay_s must be a non-negative number"
    ):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            inter_frame_delay_s=-0.001,
        )


def test_config_scalar_max_speed_broadcasts_to_all_motors() -> None:
    """A scalar max_actuation_speed is broadcast to a per-motor tuple.

    Backwards-compatible: existing configs with a single float value should
    produce the same speed limit for every configured motor.
    """
    cfg = ActuatorConfigMyActuator(
        name="myactuator",
        actuator_model="MyActuator",
        motor_ids=(1, 2),
        max_actuation_speed=100.0,
    )
    assert cfg.max_actuation_speed == (
        100.0,
        100.0,
    ), (
        "A scalar speed must broadcast to every motor, got"
        f" {cfg.max_actuation_speed}"
    )


def test_config_per_motor_max_speed_from_list() -> None:
    """YAML loads a per-motor speed list; the config coerces it to a tuple.

    Each entry sets the independent max RPM for the corresponding motor_id.
    """
    cfg = ActuatorConfigMyActuator(
        name="myactuator",
        actuator_model="MyActuator",
        motor_ids=(30, 31, 32),
        max_actuation_speed=[350.0, 350.0, 150.0],  # type: ignore[arg-type]
    )
    assert isinstance(cfg.max_actuation_speed, tuple), (
        "A YAML list must be coerced to a tuple, got"
        f" {type(cfg.max_actuation_speed)}"
    )
    assert cfg.max_actuation_speed == (
        350.0,
        350.0,
        150.0,
    ), f"Per-motor speeds must survive coercion, got {cfg.max_actuation_speed}"


def test_config_rejects_max_speed_length_mismatch() -> None:
    """Per-motor max speed list must have exactly one entry per motor_id."""
    with pytest.raises(
        ValueError, match="must be a scalar or a sequence with one entry"
    ):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1, 2),
            max_actuation_speed=(100.0,),
        )


def test_config_rejects_any_non_positive_per_motor_speed() -> None:
    """Every per-motor max speed must be positive; zero breaks normalization."""
    with pytest.raises(ValueError, match="entry must be a positive number"):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1, 2),
            max_actuation_speed=(100.0, 0.0),
        )


@pytest.mark.parametrize(
    "field",
    [
        "max_actuation_speed",
        "inter_frame_delay_s",
        "feedback_stale_after_s",
        "wait_timeout_s",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_config_rejects_non_finite_limits_and_timing(field, value) -> None:
    """NaN/inf may not disable limits or create unbounded waits."""
    with pytest.raises(ValueError, match=field):
        ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=(1,),
            **{field: value},
        )
