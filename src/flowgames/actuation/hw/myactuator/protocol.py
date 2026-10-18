"""CAN protocol types and constants for MyActuator L-series motors.

Implements V4.2 A1 current, A2 speed, A4 absolute position, 0x92
multi-turn angle reads, 0x9C status, and stop/shutdown commands.

TX arbitration IDs: 0x140 + motor_id
RX arbitration IDs: 0x240 + motor_id

Speed encoding in A2 commands: signed int32, little-endian, 0.01 deg/s per LSB.
The public actuator interface uses RPM; conversion factor is 6 deg/s per RPM.
"""

import math
import struct
from dataclasses import dataclass
from enum import Enum

# canlib imports the Kvaser driver (libcanlib) at import time. Guard it so
# pure-protocol code (and its tests) work on machines without the driver;
# only to_canlib_bitrate actually needs it.
# NOTE: canlib's dll loader calls ``exit(1)`` (raising SystemExit, *not*
# Exception) when libcanlib is absent, so the guard must catch
# BaseException.
try:
    from canlib import canlib as _canlib
except BaseException:  # pragma: no cover - driver-absent path
    _canlib = None

# canlib's ``MessageFlag.ERROR_FRAME``, carried on ``Frame.flags`` for
# bus-error frames. Callers holding a loaded driver read the live value and
# fall back to this; callers that must stay driver-free use it directly. It
# lives here because this module imports without libcanlib.
ERROR_FRAME_FLAG = 0x20

# Wire unit is deg/s; the public actuator interface and the CLI use RPM.
# 1 RPM = 360 deg / 60 s = 6 deg/s.
DEG_S_PER_RPM = 6.0


class CanBitrate(str, Enum):
    """Supported CAN bus bitrates for Kvaser interfaces.

    Values match the string identifiers accepted by the actuator config so
    that YAML configuration and Python code share the same vocabulary.
    """

    RATE_1M = "1M"
    RATE_500K = "500K"
    RATE_250K = "250K"
    RATE_125K = "125K"
    RATE_100K = "100K"
    RATE_83K = "83K"
    RATE_62K = "62K"
    RATE_50K = "50K"
    RATE_10K = "10K"


def to_canlib_bitrate(bitrate: CanBitrate) -> int:
    """Resolve a CanBitrate to the corresponding Kvaser canlib integer constant.

    The mapping lives next to the enum so there is a single place to update
    if Kvaser ever adds or renames a rate.

    Args:
        bitrate: The desired CAN bus bitrate.

    Returns:
        canlib integer constant (e.g. ``_canlib.canBITRATE_1M``).

    Raises:
        ImportError: If the canlib package / Kvaser driver is unavailable.
    """
    if _canlib is None:
        raise ImportError(
            "canlib (Kvaser driver) is required to resolve a CAN bitrate "
            "but is not available on this machine."
        )
    return {
        CanBitrate.RATE_1M: _canlib.canBITRATE_1M,
        CanBitrate.RATE_500K: _canlib.canBITRATE_500K,
        CanBitrate.RATE_250K: _canlib.canBITRATE_250K,
        CanBitrate.RATE_125K: _canlib.canBITRATE_125K,
        CanBitrate.RATE_100K: _canlib.canBITRATE_100K,
        CanBitrate.RATE_83K: _canlib.canBITRATE_83K,
        CanBitrate.RATE_62K: _canlib.canBITRATE_62K,
        CanBitrate.RATE_50K: _canlib.canBITRATE_50K,
        CanBitrate.RATE_10K: _canlib.canBITRATE_10K,
    }[bitrate]


def tx_id(motor_id: int) -> int:
    """Return the CAN arbitration ID for sending to a motor.

    Args:
        motor_id: CAN ID of the motor (1..32).

    Returns:
        TX arbitration ID (0x140 + motor_id).
    """
    return 0x140 + motor_id


def rx_id(motor_id: int) -> int:
    """Return the CAN arbitration ID for receiving from a motor.

    Args:
        motor_id: CAN ID of the motor (1..32).

    Returns:
        RX arbitration ID (0x240 + motor_id).
    """
    return 0x240 + motor_id


@dataclass(frozen=True)
class MyActuatorSpeedCommand:
    """Closed-loop speed command (0xA2) for a MyActuator L-series motor.

    The command sets a target speed using the A2 closed-loop speed control
    protocol. Speed is encoded as a signed 32-bit little-endian integer at
    payload bytes 4..7, with 0.01 deg/s per LSB.

    Attributes:
        motor_id: CAN ID of the target motor (1..32).
        speed_dps: Target speed in degrees per second (wire unit).
    """

    motor_id: int
    speed_dps: float

    COMMAND_BYTE = 0xA2

    def to_bytes(self) -> bytearray:
        """Serialize to the 8-byte CAN payload.

        Returns:
            8-byte bytearray encoding the A2 speed command.
        """
        payload = bytearray(8)
        payload[0] = self.COMMAND_BYTE
        payload[1] = 0x00
        payload[2] = 0x00
        payload[3] = 0x00
        speed_control = round(self.speed_dps * 100.0)
        speed_control = max(-(2**31), min(2**31 - 1, speed_control))
        payload[4:8] = struct.pack("<i", speed_control)
        return payload


@dataclass(frozen=True)
class MyActuatorCurrentCommand:
    """V4.2 §2.19: signed torque current in A, 0.01 A/LSB."""

    motor_id: int
    current_a: float
    COMMAND_BYTE = 0xA1

    def to_bytes(self) -> bytearray:
        """Serialize the current command to an eight-byte CAN payload.

        Returns:
            Payload containing signed current in 0.01 A increments.
        """
        payload = bytearray(8)
        payload[0] = self.COMMAND_BYTE
        current_control = round(self.current_a * 100.0)
        current_control = max(-(2**15), min(2**15 - 1, current_control))
        payload[4:6] = struct.pack("<h", current_control)
        return payload


@dataclass(frozen=True)
class MyActuatorPositionCommand:
    """V4.2 §2.21: absolute multi-turn degrees with a deg/s speed limit."""

    motor_id: int
    angle_deg: float
    max_speed_dps: float
    COMMAND_BYTE = 0xA4

    def to_bytes(self) -> bytearray:
        """Serialize the position command to an eight-byte CAN payload.

        Returns:
            Payload with integer deg/s speed and signed centidegree position.

        Raises:
            ValueError: If the speed limit encodes outside 1..65535 deg/s.
        """
        payload = bytearray(8)
        payload[0] = self.COMMAND_BYTE
        angle_control = round(self.angle_deg * 100.0)
        angle_control = max(-(2**31), min(2**31 - 1, angle_control))
        # Round down to respect the cap; zero disables it in position mode.
        speed_limit = math.floor(self.max_speed_dps)
        if not 1 <= speed_limit <= 65535:
            raise ValueError(
                "Position speed limit must encode in 1..65535 deg/s."
            )
        payload[2:4] = struct.pack("<H", speed_limit)
        payload[4:8] = struct.pack("<i", angle_control)
        return payload


@dataclass(frozen=True)
class MyActuatorReadPositionCommand:
    """V4.2 §2.12: read accurate multi-turn angle without moving."""

    motor_id: int
    COMMAND_BYTE = 0x92

    def to_bytes(self) -> bytearray:
        """Serialize the read-only position request.

        Returns:
            Eight-byte 0x92 CAN payload.
        """
        return bytearray([self.COMMAND_BYTE, 0, 0, 0, 0, 0, 0, 0])


@dataclass(frozen=True)
class MyActuatorPositionFeedback:
    """Signed multi-turn position from 0x92, in degrees (0.01°/LSB)."""

    motor_id: int
    angle_deg: float

    @classmethod
    def from_bytes(
        cls, motor_id: int, data: bytes
    ) -> "MyActuatorPositionFeedback":
        """Decode a complete 0x92 reply.

        Args:
            motor_id: CAN ID of the responding motor.
            data: Eight-byte CAN payload.

        Returns:
            Accurate multi-turn position in degrees.

        Raises:
            ValueError: If the payload is not an eight-byte 0x92 reply.
        """
        if len(data) != 8 or data[0] != 0x92:
            raise ValueError("Not an eight-byte 0x92 position reply")
        return cls(motor_id, struct.unpack("<i", data[4:8])[0] / 100.0)


@dataclass(frozen=True)
class MyActuatorReadStatusCommand:
    """Read measured motor status without changing its speed setpoint (0x9C)."""

    motor_id: int

    COMMAND_BYTE = 0x9C

    def to_bytes(self) -> bytearray:
        """Serialize the read-only status request.

        Returns:
            Eight-byte 0x9C CAN payload.
        """
        return bytearray([self.COMMAND_BYTE, 0, 0, 0, 0, 0, 0, 0])


@dataclass(frozen=True)
class MyActuatorStopCommand:
    """Emergency stop command (0x81) for a MyActuator L-series motor.

    Attributes:
        motor_id: CAN ID of the target motor (1..32).
    """

    motor_id: int

    COMMAND_BYTE = 0x81

    def to_bytes(self) -> bytearray:
        """Serialize to the 8-byte CAN payload.

        Returns:
            8-byte bytearray encoding the 0x81 stop command.
        """
        return bytearray([self.COMMAND_BYTE, 0, 0, 0, 0, 0, 0, 0])


@dataclass(frozen=True)
class MyActuatorShutdownCommand:
    """V4.2 §2.17: disable output and clear the running state (0x80)."""

    motor_id: int
    COMMAND_BYTE = 0x80

    def to_bytes(self) -> bytearray:
        """Serialize the shutdown command.

        Returns:
            Eight-byte 0x80 CAN payload.
        """
        return bytearray([self.COMMAND_BYTE, 0, 0, 0, 0, 0, 0, 0])


# CAN arbitration ID used for motor configuration commands (read/set CAN ID).
CANID_CONFIG_ARB_ID: int = 0x300


@dataclass(frozen=True)
class MyActuatorReadIdCommand:
    """Command to read the CAN ID of a motor (0x79, sub-command 0x01).

    Sent on CANID_CONFIG_ARB_ID (0x300). Only one motor should be powered on
    the bus when issuing this command.
    """

    COMMAND_BYTE = 0x79

    def to_bytes(self) -> bytearray:
        """Serialize to the 8-byte CAN payload.

        Returns:
            8-byte bytearray encoding the read-ID command.
        """
        return bytearray(
            [self.COMMAND_BYTE, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]
        )


@dataclass(frozen=True)
class MyActuatorSetIdCommand:
    """Command to set the CAN ID of a motor (0x79, sub-command 0x00).

    Sent on CANID_CONFIG_ARB_ID (0x300). Only one motor should be powered on
    the bus when issuing this command.

    Attributes:
        new_id: New CAN ID to assign to the motor (1..32).
    """

    new_id: int

    COMMAND_BYTE = 0x79

    def to_bytes(self) -> bytearray:
        """Serialize to the 8-byte CAN payload.

        Returns:
            8-byte bytearray encoding the set-ID command.
        """
        return bytearray(
            [self.COMMAND_BYTE, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, self.new_id]
        )


def decode_can_id_reply(data: bytes) -> tuple[int, int]:
    """Decode a CAN-ID read reply from a MyActuator L-series motor.

    The reply is sent on CANID_CONFIG_ARB_ID (0x300) with DATA[0]=0x79 and
    DATA[2]=0x01. DATA[6:8] contains a raw 16-bit value that encodes the
    motor CAN ID (sometimes as the full reply arbitration ID 0x240+id).

    Args:
        data: Raw 8-byte CAN payload from the motor.

    Returns:
        Tuple of (raw_value, decoded_can_id).

    Raises:
        ValueError: If the data does not match the expected reply format.
    """
    if len(data) < 8 or data[0] != 0x79 or data[2] != 0x01:
        raise ValueError("Not a CAN-ID read reply")

    raw = struct.unpack("<H", bytes(data[6:8]))[0]
    can_id = raw - 0x240 if 0x241 <= raw <= 0x260 else raw
    return raw, can_id


@dataclass(frozen=True)
class MyActuatorFeedback:
    """Decoded A1/A2/A4 or 0x9C reply from a MyActuator L-series motor.

    Reply layout: [cmd, temp, iq_lo, iq_hi, speed_lo, speed_hi, angle_lo,
    angle_hi]

    Attributes:
        motor_id: CAN ID of the responding motor (1..32).
        temp_c: Motor temperature in degrees Celsius.
        iq_a: Phase current (IQ) in Amperes (raw / 100.0).
        speed_dps: Current speed in degrees per second (wire unit).
        angle_deg: Current angle in degrees.
    """

    motor_id: int
    temp_c: int
    iq_a: float
    speed_dps: int
    angle_deg: int

    REPLY_COMMAND_BYTES = (0xA1, 0xA2, 0xA4, 0x9C)

    @classmethod
    def from_bytes(cls, motor_id: int, data: bytes) -> "MyActuatorFeedback":
        """Deserialize from an 8-byte CAN reply payload.

        Args:
            motor_id: CAN ID of the responding motor.
            data: Raw 8-byte CAN payload from the motor.

        Returns:
            Decoded MyActuatorFeedback.

        Raises:
            ValueError: If ``data`` is shorter than 8 bytes or does not
                start with an implemented motor-status reply command byte.
                This is a public
                protocol-decoding API, so it is defensive against
                malformed input rather than raising a bare ``IndexError``.
        """
        if len(data) < 8:
            raise ValueError(
                f"Motor status reply must be at least 8 bytes, got {len(data)}"
            )
        if data[0] not in cls.REPLY_COMMAND_BYTES:
            raise ValueError(
                "Not an A2 or 0x9C reply (or A1/A4 status): "
                f"command byte 0x{data[0]:02X}"
            )
        temp_c = struct.unpack("b", bytes([data[1]]))[0]
        iq_a = struct.unpack("<h", bytes(data[2:4]))[0] / 100.0
        speed_dps = struct.unpack("<h", bytes(data[4:6]))[0]
        # A2/0x9C angles decode as unsigned; A1/A4 angles decode as signed
        # shaft degrees. Accurate multi-turn position comes from 0x92.
        angle_format = "<h" if data[0] in (0xA1, 0xA4) else "<H"
        angle_deg = struct.unpack(angle_format, bytes(data[6:8]))[0]
        return cls(
            motor_id=motor_id,
            temp_c=temp_c,
            iq_a=iq_a,
            speed_dps=speed_dps,
            angle_deg=angle_deg,
        )
