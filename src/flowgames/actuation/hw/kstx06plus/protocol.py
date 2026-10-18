"""CAN protocol for the KSTX06plus joint controllers.

The KSTX06plus are commercial servos fitted with a custom controller. Each
joint is a node on a 1 Mbit/s bus with 29-bit extended IDs. An ID packs the
message type into bits 28-24 and the node address into bits 23-16, bits 15-0
are zero, so a joint's telemetry, commands and replies never share an ID:

- type 1, telemetry, sent by the joint;
- type 2, commands, sent by the host;
- type 3, replies and unprompted notices, sent by the joint.

Payloads start with an ASCII tag. A frame is exactly its tag plus any value,
at most 8 bytes, and is never padded: the firmware answers a padded frame
with ``_E1_``. Angles are little-endian float32, in degrees.

Only the messages FlowGames uses are defined here: the driver's
(setpoints, the mode changes, angle telemetry and the replies) and the
operator tool's (the parameter dump, a new node address or bitrate, and
the raw ADC telemetry of a joint that is uncalibrated or in assembly
mode). Calibration, tuning and bench diagnostics are left to the
hydrofoil's own tools. The motor test, ``_MT_``, is never defined: it
drives a joint's motor at full duty for 100 ms each way, too aggressive
for the foil.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import ClassVar, Self

from flowgames.can import CanBitrate

SET_ANGLE_TAG = b"_SA_"
ANGLE_TAG = b"_AA_"
UNCALIBRATED_TAG = b"_TP_"
ASSEMBLY_TAG = b"_ADC_"
FRAME_LENGTH = 8

# The address every joint obeys besides its own: the firmware's second
# acceptance filter passes it. FlowGames never sends to it.
BROADCAST_ADDRESS = 255

# The settings a complete ``_PARAM_`` dump has, as the firmware prints them.
PARAMETER_KEYS = frozenset(
    {
        "addr",
        "ina219",
        "dac_pivot",
        "rf_over_rin_milli",
        "iir_fc_milli_hz",
        "iir_enabled",
        "pid_p_micro",
        "pid_i_micro",
        "pid_d_micro",
        "jiggle_band_milli_a",
        "stall_milli_a",
        "feedback_period_ms",
        "can_addr",
        "can_bitrate",
        "adc_per_angle_milli",
        "angle_span_deg_milli",
        "deadband_deg_milli",
        "deadband_hold_i",
    }
)

_ANGLE_FORMAT = "<f"
_ADC_FORMAT = "<H"
_BITRATE_CODES = {
    CanBitrate.RATE_125K: 0,
    CanBitrate.RATE_250K: 1,
    CanBitrate.RATE_500K: 2,
    CanBitrate.RATE_1M: 3,
}
_TYPE_SHIFT = 24
_NODE_SHIFT = 16
_TYPE_MASK = 0x1F
_NODE_MASK = 0xFF
_EXTENDED_ID_MAX = 0x1FFFFFFF


class MessageType(IntEnum):
    """Message type carried in bits 28-24 of the arbitration ID."""

    TELEMETRY = 1
    COMMAND = 2
    REPLY = 3


def arbitration_id(message_type: MessageType, node: int) -> int:
    """Build the 29-bit extended arbitration ID of a joint's message.

    Args:
        message_type: Type of the message.
        node: The joint's node address (0..255), e.g. 107 for joint 7.

    Returns:
        The ID with the type in bits 28-24, the node in bits 23-16 and
        bits 15-0 clear.

    Raises:
        ValueError: If the node does not fit the 8-bit node field.
    """
    if not 0 <= node <= _NODE_MASK:
        raise ValueError(f"node must be in 0..255, got {node}.")
    return (int(message_type) << _TYPE_SHIFT) | (node << _NODE_SHIFT)


def parse_arbitration_id(arb_id: int) -> tuple[int, int]:
    """Split a 29-bit extended arbitration ID into message type and node.

    Bits 15-0 are ignored. The type is returned as a plain integer, since a
    frame on a shared bus may carry a type this module does not define; it
    compares equal to the matching :class:`MessageType` member.

    Args:
        arb_id: A received arbitration ID.

    Returns:
        ``(message_type, node)``.

    Raises:
        ValueError: If the ID does not fit 29 bits.
    """
    if not 0 <= arb_id <= _EXTENDED_ID_MAX:
        raise ValueError(
            f"arb_id must be a 29-bit extended CAN ID, got {arb_id:#x}."
        )
    return (
        (arb_id >> _TYPE_SHIFT) & _TYPE_MASK,
        (arb_id >> _NODE_SHIFT) & _NODE_MASK,
    )


@dataclass(frozen=True)
class Kstx06PlusSetAngleCommand:
    """Setpoint (``_SA_``) for one joint; accepted in active mode only.

    Attributes:
        angle_deg: Reference angle, in degrees. The firmware clamps it to
            its own angle span.
    """

    angle_deg: float

    def __post_init__(self) -> None:
        """Refuses an angle that must never reach a joint.

        Raises:
            ValueError: If the angle is NaN or infinite.
        """
        if not math.isfinite(self.angle_deg):
            raise ValueError(f"angle_deg must be finite, got {self.angle_deg}.")

    def to_bytes(self) -> bytes:
        """Serializes to the 8-byte CAN payload.

        Returns:
            The ``_SA_`` tag followed by the angle as a little-endian
            float32.
        """
        return SET_ANGLE_TAG + struct.pack(_ANGLE_FORMAT, self.angle_deg)


@dataclass(frozen=True)
class _TagOnlyCommand:
    """A command whose whole payload is its ASCII tag."""

    TAG: ClassVar[bytes]

    def to_bytes(self) -> bytes:
        """Serializes to the CAN payload: exactly the tag, unpadded.

        Returns:
            The tag.
        """
        return self.TAG


@dataclass(frozen=True)
class Kstx06PlusActivateCommand(_TagOnlyCommand):
    """``_ACTIVE_``: leave diagnostic mode and follow setpoints.

    Answered with ``_OK_``, or ``_E1_`` if the joint is already active.
    """

    TAG: ClassVar[bytes] = b"_ACTIVE_"


@dataclass(frozen=True)
class Kstx06PlusDiagnosticCommand(_TagOnlyCommand):
    """``_DIAG_``: return to diagnostic mode, with the H-bridge off.

    Answered with ``_OK_`` if the joint was active, or ``_ACK_`` if it was
    already in diagnostic mode.
    """

    TAG: ClassVar[bytes] = b"_DIAG_"


@dataclass(frozen=True)
class Kstx06PlusHeartbeatCommand(_TagOnlyCommand):
    """``_HS_``: heartbeat; valid in diagnostic mode only.

    Answered with ``_ACK_``, or ``_E1_`` while the joint is active.
    """

    TAG: ClassVar[bytes] = b"_HS_"


@dataclass(frozen=True)
class Kstx06PlusParametersCommand(_TagOnlyCommand):
    """``_PARAM_``: ask for the joint's settings; diagnostic mode only.

    Answered with one text, ``_P_BEG_``, a ``key=value`` line per setting,
    then ``_P_END``, in about 48 frames, which
    :class:`flowgames.can.ParameterDumpAssembler` reassembles.
    """

    TAG: ClassVar[bytes] = b"_PARAM_"


@dataclass(frozen=True)
class Kstx06PlusNodeAddressCommand:
    """``_CANID_``: save a new node address; diagnostic mode only.

    The joint answers ``_OK_`` (``_E1_`` if the save failed) and reboots
    at once. Sent to the broadcast address, it would give every joint in
    diagnostic mode the same address, so it only ever goes to one joint.

    Attributes:
        address: The new node address (0..254).
    """

    TAG: ClassVar[bytes] = b"_CANID_"

    address: int

    def __post_init__(self) -> None:
        """Refuses an address the joint would refuse.

        Raises:
            ValueError: If the address is not one byte, or is the
                broadcast address 255.
        """
        if not 0 <= self.address < BROADCAST_ADDRESS:
            raise ValueError(
                "address must be in 0..254 (255 is broadcast), got"
                f" {self.address}."
            )

    def to_bytes(self) -> bytes:
        """Serializes to the 8-byte CAN payload.

        Returns:
            The tag followed by the address byte.
        """
        return self.TAG + bytes([self.address])


@dataclass(frozen=True)
class Kstx06PlusBitrateCommand:
    """``_CAN_``: save a new bus bitrate; diagnostic mode only.

    The joint answers ``_OK_`` (``_E1_`` if the save failed) and reboots
    onto the new bitrate at once.

    Attributes:
        bitrate: 125k, 250k, 500k or 1M; the joints support no other.
    """

    TAG: ClassVar[bytes] = b"_CAN_"

    bitrate: CanBitrate

    def __post_init__(self) -> None:
        """Refuses a bitrate the joints lack.

        Raises:
            ValueError: If the bitrate is not 125k, 250k, 500k or 1M.
        """
        if self.bitrate not in _BITRATE_CODES:
            raise ValueError(
                "bitrate must be 125K, 250K, 500K or 1M for the joints,"
                f" got {self.bitrate.value}."
            )

    def to_bytes(self) -> bytes:
        """Serializes to the 6-byte CAN payload.

        Returns:
            The tag followed by the rate's code, 0 (125k) to 3 (1M).
        """
        return self.TAG + bytes([_BITRATE_CODES[self.bitrate]])


@dataclass(frozen=True)
class Kstx06PlusAngleTelemetry:
    """Measured joint angle from an ``_AA_`` frame, streamed at 100 Hz.

    Attributes:
        angle_deg: The joint's angle, in degrees.
    """

    angle_deg: float

    @classmethod
    def from_bytes(cls, data: bytes) -> Kstx06PlusAngleTelemetry:
        """Deserializes an ``_AA_`` payload.

        Args:
            data: A received CAN payload.

        Returns:
            The decoded angle.

        Raises:
            ValueError: If the payload is not 8 bytes or does not start with
                the ``_AA_`` tag.
        """
        if len(data) != FRAME_LENGTH:
            raise ValueError(
                f"An _AA_ telemetry frame must be {FRAME_LENGTH} bytes, got"
                f" {len(data)}."
            )
        tag = bytes(data[: len(ANGLE_TAG)])
        if tag != ANGLE_TAG:
            raise ValueError(
                "An _AA_ telemetry frame must start with the _AA_ tag, got"
                f" {tag!r}."
            )
        (angle_deg,) = struct.unpack(
            _ANGLE_FORMAT, bytes(data[len(ANGLE_TAG) :])
        )
        return cls(angle_deg=angle_deg)


@dataclass(frozen=True)
class _RawAdcTelemetry:
    """A telemetry frame carrying the joint's raw ADC count: tag + uint16 LE.

    Attributes:
        adc_count: The joint's averaged ADC reading.
    """

    TAG: ClassVar[bytes]

    adc_count: int

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """Deserializes the frame.

        Args:
            data: A received CAN payload.

        Returns:
            The decoded ADC count.

        Raises:
            ValueError: If the payload is not the tag plus two bytes, or
                does not start with the tag.
        """
        name = cls.TAG.decode()
        length = len(cls.TAG) + struct.calcsize(_ADC_FORMAT)
        if len(data) != length:
            raise ValueError(
                f"A {name} telemetry frame must be {length} bytes, got"
                f" {len(data)}."
            )
        tag = bytes(data[: len(cls.TAG)])
        if tag != cls.TAG:
            raise ValueError(
                f"A {name} telemetry frame must start with the {name} tag,"
                f" got {tag!r}."
            )
        (adc_count,) = struct.unpack(_ADC_FORMAT, bytes(data[len(cls.TAG) :]))
        return cls(adc_count=adc_count)


@dataclass(frozen=True)
class Kstx06PlusUncalibratedTelemetry(_RawAdcTelemetry):
    """Raw ADC count from a ``_TP_`` frame, 6 bytes.

    A joint sends it instead of ``_AA_`` while it has no calibration (no
    ADC counts per degree), at the same rate.
    """

    TAG: ClassVar[bytes] = UNCALIBRATED_TAG


@dataclass(frozen=True)
class Kstx06PlusAssemblyTelemetry(_RawAdcTelemetry):
    """Raw ADC count from an ``_ADC_`` frame, 7 bytes.

    A joint streams it in assembly mode, with its motor coasting; ``_DIAG_``
    is the way out.
    """

    TAG: ClassVar[bytes] = ASSEMBLY_TAG


class Kstx06PlusReply(Enum):
    """The reply codes FlowGames recognises.

    ``_E1_`` is a general error (wrong mode, wrong length, a failed save),
    ``_E2_`` a value the joint refuses. Whether a code counts as a fault is
    the caller's decision, not the protocol's.
    """

    OK = b"_OK_"
    ACK = b"_ACK_"
    E0 = b"_E0_"
    E1 = b"_E1_"
    E2 = b"_E2_"
    OC = b"_OC_"


def decode_reply(data: bytes) -> Kstx06PlusReply:
    """Decodes a reply frame into its code.

    Only an exact, unpadded code is accepted.

    Args:
        data: A received CAN payload.

    Returns:
        The reply code.

    Raises:
        ValueError: If the payload is not exactly one of the codes.
    """
    try:
        return Kstx06PlusReply(bytes(data))
    except ValueError:
        raise ValueError(f"Unknown KSTX06plus reply {bytes(data)!r}.") from None
