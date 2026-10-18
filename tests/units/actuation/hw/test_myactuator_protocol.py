"""Tests for MyActuator CAN protocol: serialization, addressing, bitrate."""

import struct

import pytest

from flowgames.actuation.hw.myactuator.protocol import (
    CanBitrate,
    MyActuatorCurrentCommand,
    MyActuatorFeedback,
    MyActuatorPositionCommand,
    MyActuatorPositionFeedback,
    MyActuatorReadPositionCommand,
    MyActuatorReadStatusCommand,
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
    tx_id,
)


@pytest.mark.parametrize(
    ("motor_id", "expected_tx", "expected_rx"),
    [
        (1, 0x141, 0x241),
        (16, 0x150, 0x250),
        (32, 0x160, 0x260),
    ],
)
def test_can_arbitration_ids(
    motor_id: int, expected_tx: int, expected_rx: int
) -> None:
    """Each motor is reachable via unique TX and RX CAN arbitration IDs.

    Wrong IDs would silently route commands to the wrong motor on a shared bus.
    """
    assert tx_id(motor_id) == expected_tx, (
        f"Motor {motor_id} must transmit on its own arbitration id, got"
        f" {tx_id(motor_id)}"
    )
    assert rx_id(motor_id) == expected_rx, (
        f"Motor {motor_id} must reply on its own arbitration id, got"
        f" {rx_id(motor_id)}"
    )


@pytest.mark.parametrize("speed_dps", [100.0, -200.0, 0.0, 36.5])
def test_speed_command_encodes_target_speed(speed_dps: float) -> None:
    """A2 encodes speed at 0.01 deg/s per LSB in a signed 32-bit LE field.

    Verifies both the protocol command byte and the exact integer encoding
    that the motor firmware will interpret.  Covers forward, reverse, and
    zero setpoints.
    """
    data = MyActuatorSpeedCommand(motor_id=1, speed_dps=speed_dps).to_bytes()
    assert (
        data[0] == 0xA2
    ), f"A speed command must carry the A2 command byte, got {data[0]:#04x}"
    expected_int = round(speed_dps * 100.0)
    decoded = struct.unpack("<i", bytes(data[4:8]))[0]
    assert (
        decoded == expected_int
    ), f"Speed must encode at 0.01 deg/s per LSB, got {decoded}"


def test_stop_command_uses_correct_protocol_byte() -> None:
    """Stop command is an 0x81 emergency stop in the 8-byte payload.

    The motor firmware distinguishes commands solely by the first byte.
    """
    payload = MyActuatorStopCommand(motor_id=1).to_bytes()
    assert (
        len(payload) == 8
    ), f"Every CAN payload is 8 bytes, got {len(payload)}"
    assert (
        payload[0] == 0x81
    ), f"Stop must be the 0x81 emergency stop, got {payload[0]:#04x}"


@pytest.mark.parametrize("opcode", [0xA2, 0xA1, 0xA4])
def test_feedback_decodes_complete_motor_reply(opcode) -> None:
    """All four feedback fields are decoded correctly from a realistic A2 reply.

    Exercises temperature, IQ current (with /100 scaling), speed, and angle
    parsing in one shot so a regression in any field is caught.
    """
    temp_c, iq_raw, speed_dps, angle_deg = 35, 150, 90, 45
    iq_b = struct.pack("<h", iq_raw)
    sp_b = struct.pack("<h", speed_dps)
    an_b = struct.pack("<h", angle_deg)
    raw = bytes(
        [opcode, temp_c, iq_b[0], iq_b[1], sp_b[0], sp_b[1], an_b[0], an_b[1]]
    )

    fb = MyActuatorFeedback.from_bytes(motor_id=7, data=raw)

    assert (
        fb.motor_id == 7
    ), f"The reply must be attributed to its motor, got {fb.motor_id}"
    assert (
        fb.temp_c == temp_c
    ), f"Temperature must decode from its byte, got {fb.temp_c}"
    assert (
        abs(fb.iq_a - iq_raw / 100.0) < 1e-9
    ), f"Current must decode at 0.01 A per LSB, got {fb.iq_a}"
    assert (
        fb.speed_dps == speed_dps
    ), f"Speed must decode from its signed field, got {fb.speed_dps}"
    assert (
        fb.angle_deg == angle_deg
    ), f"Angle must decode from its field, got {fb.angle_deg}"


def test_feedback_decodes_negative_speed() -> None:
    """A reverse-running motor reports negative speed via signed 16-bit.

    Ensures the signed interpretation is applied correctly (not treated as
    a large positive number), which would give the wrong feedback to the
    controller.
    """
    speed_dps = -120
    packed = struct.pack("<h", speed_dps)
    raw = bytes([0xA2, 0, 0, 0, packed[0], packed[1], 0, 0])
    fb = MyActuatorFeedback.from_bytes(motor_id=1, data=raw)
    assert (
        fb.speed_dps == speed_dps
    ), f"A reverse-running motor must decode as negative, got {fb.speed_dps}"


def test_feedback_angle_decoded_as_unsigned() -> None:
    """Encoder angle is an unsigned 16-bit field, not signed.

    A raw value above 0x7FFF must surface as a large positive angle, not
    a sign-flipped negative one (decoding as <h would give -32767 for
    0x8001 instead of 32769).
    """
    raw_angle = 0x8001  # 32769; would be -32767 if decoded signed
    an_b = struct.pack("<H", raw_angle)
    raw = bytes([0xA2, 0, 0, 0, 0, 0, an_b[0], an_b[1]])
    fb = MyActuatorFeedback.from_bytes(motor_id=1, data=raw)
    assert (
        fb.angle_deg == raw_angle
    ), f"The encoder angle is unsigned, not signed, got {fb.angle_deg}"


@pytest.mark.parametrize("length", [0, 1, 7])
def test_feedback_from_bytes_rejects_short_frame(length: int) -> None:
    """A frame shorter than 8 bytes raises ValueError, not IndexError.

    from_bytes is a public decoding API reused by the CLI monitor loop;
    it must be defensive against malformed input.
    """
    with pytest.raises(ValueError, match="must be at least 8 bytes"):
        MyActuatorFeedback.from_bytes(motor_id=1, data=bytes(length))


def test_feedback_from_bytes_rejects_wrong_command_byte() -> None:
    """A payload not starting with the A2 reply byte raises ValueError."""
    raw = bytes([0x00] + [0] * 7)
    with pytest.raises(ValueError, match="Not an A2 or 0x9C reply"):
        MyActuatorFeedback.from_bytes(motor_id=1, data=raw)


@pytest.mark.parametrize("bitrate", list(CanBitrate))
def test_can_bitrate_enum_members_are_strings(bitrate: CanBitrate) -> None:
    """Every CanBitrate member is a string so it round-trips through YAML.

    YAML deserialises scalars as plain strings; requiring string
    compatibility means config files can use '1M' and the enum value
    compares equal.
    """
    assert isinstance(bitrate, str), (
        "CanBitrate members must be strings to survive YAML, got"
        f" {type(bitrate)}"
    )
    assert (
        CanBitrate(bitrate.value) is bitrate
    ), f"A bitrate must round-trip through its own value, got {bitrate!r}"


@pytest.mark.parametrize("speed_dps", [-120, 0, 600])
def test_read_status_reply_decodes_measured_speed(speed_dps: int) -> None:
    """Read-only status replies use the same signed speed units as A2."""
    raw = bytes([0x9C, 35]) + struct.pack("<hhH", 150, speed_dps, 45)
    feedback = MyActuatorFeedback.from_bytes(motor_id=20, data=raw)
    assert feedback.motor_id == 20, (
        "Status feedback must retain the requested motor ID."
    )
    assert feedback.speed_dps == speed_dps, (
        "Status feedback must decode signed speed in degrees per second."
    )
    assert feedback.temp_c == 35, (
        "Status feedback must decode temperature in Celsius."
    )
    assert feedback.iq_a == pytest.approx(1.5), (
        "Status feedback must convert current to amperes."
    )
    assert feedback.angle_deg == 45, (
        "Status feedback must decode the reported angle in degrees."
    )


def test_read_status_request_payload() -> None:
    """Status acquisition sends no speed setpoint."""
    assert MyActuatorReadStatusCommand(8).to_bytes() == bytes([0x9C] + [0] * 7), (
        "A read-only status request must contain 0x9C followed by seven zero bytes."
    )


@pytest.mark.parametrize(
    ("command", "payload"),
    [
        (MyActuatorCurrentCommand(1, -1.23), "a1 00 00 00 85 ff 00 00"),
        (MyActuatorPositionCommand(1, -90, 60), "a4 00 3c 00 d8 dc ff ff"),
        (MyActuatorReadPositionCommand(1), "92 00 00 00 00 00 00 00"),
    ],
)
def test_new_command_payloads(command, payload):
    """Current uses centiamps; position uses centidegrees and deg/s."""
    assert command.to_bytes() == bytes.fromhex(payload), (
        'Current and position commands must encode the protocol opcode, '
        'units, and reserved bytes correctly'
    )


def test_accurate_position_reply():
    """Accurate position feedback preserves signed multi-turn degrees."""
    payload = bytes([0x92, 0, 0, 0]) + struct.pack("<i", -72025)
    assert (
        MyActuatorPositionFeedback.from_bytes(1, payload).angle_deg == -720.25
    ), (
        'Position feedback must preserve signed multi-turn angles with '
        'centidegree precision'
    )
