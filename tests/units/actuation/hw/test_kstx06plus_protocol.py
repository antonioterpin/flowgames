"""Tests for the KSTX06plus joint CAN protocol: IDs and frame bytes.

The joint firmware parses frames exactly, so these tests pin the layout the
FlowGames driver relies on: 29-bit IDs built from the message type and the
node address; ASCII-tagged payloads sent at exactly their length, because
the firmware answers a padded frame with ``_E1_``; little-endian float32
angles in degrees; and the reply codes the driver has to recognise. The
expected bytes come from the firmware spec, including its own telemetry
example.
"""

import math
import struct

import pytest

from flowgames.actuation.hw.kstx06plus.protocol import (
    Kstx06PlusActivateCommand,
    Kstx06PlusAngleTelemetry,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusHeartbeatCommand,
    Kstx06PlusReply,
    Kstx06PlusSetAngleCommand,
    MessageType,
    arbitration_id,
    decode_reply,
    parse_arbitration_id,
)

JOINT_NODES = (101, 102, 103, 104, 105, 106, 107)


def _as_float32(value: float) -> float:
    """Round a value to float32, as it travels on the wire."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


# --- Arbitration IDs ------------------------------------------------------


@pytest.mark.parametrize(
    ("message_type", "node", "expected"),
    [
        (MessageType.TELEMETRY, 107, 0x016B0000),
        (MessageType.COMMAND, 107, 0x026B0000),
        (MessageType.REPLY, 107, 0x036B0000),
        (MessageType.COMMAND, 101, 0x02650000),
    ],
)
def test_arbitration_id_packs_type_and_node(
    message_type: MessageType, node: int, expected: int
) -> None:
    """An ID is (type << 24) | (node << 16), with bits 15-0 clear."""
    assert (
        arbitration_id(message_type, node) == expected
    ), "A wrong ID addresses another joint or message type on the bus"


@pytest.mark.parametrize("node", JOINT_NODES)
def test_each_joint_has_three_distinct_ids(node: int) -> None:
    """A joint's telemetry, command and reply IDs never coincide."""
    ids = {arbitration_id(message_type, node) for message_type in MessageType}
    assert (
        len(ids) == 3
    ), "Each ID must have exactly one sender, so the three types must differ"


@pytest.mark.parametrize("message_type", list(MessageType))
@pytest.mark.parametrize("node", JOINT_NODES)
def test_parse_arbitration_id_inverts_construction(
    message_type: MessageType, node: int
) -> None:
    """Parsing a built ID recovers its message type and node."""
    parsed = parse_arbitration_id(arbitration_id(message_type, node))
    assert parsed == (
        message_type,
        node,
    ), "A received frame must be attributed to the joint and type that sent it"


def test_parse_arbitration_id_ignores_low_bits() -> None:
    """Bits 15-0 do not change which joint or type a frame belongs to."""
    assert parse_arbitration_id(0x016BABCD) == (
        MessageType.TELEMETRY,
        107,
    ), "A frame must be attributed by bits 28-16 only"


@pytest.mark.parametrize("node", [-1, 256])
def test_arbitration_id_rejects_nodes_outside_8_bits(node: int) -> None:
    """A node that does not fit the 8-bit field would corrupt the type."""
    with pytest.raises(ValueError, match=r"node must be in 0\.\.255"):
        arbitration_id(MessageType.COMMAND, node)


@pytest.mark.parametrize("arb_id", [-1, 0x20000000])
def test_parse_arbitration_id_rejects_non_29_bit_ids(arb_id: int) -> None:
    """An ID that does not fit 29 bits is not an extended CAN ID."""
    with pytest.raises(ValueError, match="29-bit"):
        parse_arbitration_id(arb_id)


# --- Commands --------------------------------------------------------------


def test_set_angle_frame_matches_the_spec() -> None:
    """+2.5 deg is the _SA_ tag then 00 00 20 40."""
    data = Kstx06PlusSetAngleCommand(angle_deg=2.5).to_bytes()
    assert data == bytes.fromhex(
        "5F53415F00002040"
    ), "The setpoint must be the _SA_ tag then a little-endian float32"


@pytest.mark.parametrize("angle_deg", [0.0, 5.0, -5.0, 12.0, -0.123])
def test_set_angle_carries_a_float32_in_degrees(angle_deg: float) -> None:
    """Bytes 4-7 hold the angle as a little-endian float32."""
    data = Kstx06PlusSetAngleCommand(angle_deg=angle_deg).to_bytes()
    assert len(data) == 8, "A setpoint must fill exactly 8 bytes"
    assert data[:4] == b"_SA_", "A setpoint must start with the _SA_ tag"
    (decoded,) = struct.unpack("<f", data[4:])
    assert decoded == _as_float32(
        angle_deg
    ), "The angle must arrive as the same float32 value, in degrees"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_set_angle_rejects_non_finite_angles(bad: float) -> None:
    """A NaN or infinite setpoint is refused before it can reach a joint."""
    with pytest.raises(ValueError, match="angle_deg must be finite"):
        Kstx06PlusSetAngleCommand(angle_deg=bad)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (Kstx06PlusActivateCommand(), b"_ACTIVE_"),
        (Kstx06PlusDiagnosticCommand(), b"_DIAG_"),
        (Kstx06PlusHeartbeatCommand(), b"_HS_"),
    ],
    ids=["activate", "diagnostic", "heartbeat"],
)
def test_tag_only_commands_are_sent_unpadded(
    command: object, expected: bytes
) -> None:
    """A tag-only command is exactly its tag: a padded one gets _E1_."""
    data = command.to_bytes()  # pyright: ignore[reportAttributeAccessIssue]
    assert (
        data == expected
    ), "The firmware rejects a padded frame, so the bytes must be exact"


# --- Telemetry -------------------------------------------------------------


def test_angle_telemetry_matches_the_spec() -> None:
    """The spec's example 5F 41 41 5F 00 00 40 C0 reads as -3.0 deg."""
    telemetry = Kstx06PlusAngleTelemetry.from_bytes(
        bytes.fromhex("5F41415F000040C0")
    )
    assert (
        telemetry.angle_deg == -3.0
    ), "An _AA_ frame must decode to the joint's angle in degrees"


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (bytes.fromhex("5F41415F0000"), "must be 8 bytes"),
        (bytes.fromhex("5F53415F00002040"), "_AA_ tag"),
    ],
    ids=["short", "setpoint-not-telemetry"],
)
def test_angle_telemetry_rejects_malformed_frames(
    data: bytes, match: str
) -> None:
    """A frame of the wrong length or tag is not angle telemetry."""
    with pytest.raises(ValueError, match=match):
        Kstx06PlusAngleTelemetry.from_bytes(data)


# --- Replies ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "reply"),
    [
        (b"_OK_", Kstx06PlusReply.OK),
        (b"_ACK_", Kstx06PlusReply.ACK),
        (b"_E0_", Kstx06PlusReply.E0),
        (b"_E1_", Kstx06PlusReply.E1),
        (b"_OC_", Kstx06PlusReply.OC),
    ],
)
def test_reply_codes_decode(data: bytes, reply: Kstx06PlusReply) -> None:
    """Every reply code in scope is recognised."""
    assert (
        decode_reply(data) is reply
    ), "The driver must tell confirmations, refusals and trips apart"


@pytest.mark.parametrize(
    "data",
    [b"_CSP_\x40", b"_XX_", b"_OK_\x00"],
    ids=["out-of-scope", "unknown", "padded"],
)
def test_unknown_or_padded_replies_are_rejected(data: bytes) -> None:
    """Anything but an exact reply code in scope is not decoded."""
    with pytest.raises(ValueError, match="Unknown KSTX06plus reply"):
        decode_reply(data)
