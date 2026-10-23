"""Tests for the KSTX06plus joint CAN protocol: IDs and frame bytes.

The joint firmware parses frames exactly, so these tests pin the layout the
FlowGames driver relies on: 29-bit IDs built from the message type and the
node address; ASCII-tagged payloads sent at exactly their length, because
the firmware answers a padded frame with ``_E1_``; little-endian float32
angles in degrees; and the reply codes the driver has to recognise. The
expected bytes come from the firmware spec, including its own telemetry
example.

The operator tool adds the settings messages, pinned from the firmware's
source (``main.cpp``): the parameter dump and its keys, a new node address
or bitrate, the raw ADC telemetry of an uncalibrated joint or one in
assembly mode, and ``_E2_`` for a value out of range. The motor test,
``_MT_``, is never defined: it is too aggressive for the foil.
"""

import math
import struct

import pytest

from flowgames.actuation.hw.kstx06plus import protocol
from flowgames.actuation.hw.kstx06plus.protocol import (
    PARAMETER_KEYS,
    Kstx06PlusActivateCommand,
    Kstx06PlusAngleTelemetry,
    Kstx06PlusAssemblyTelemetry,
    Kstx06PlusBitrateCommand,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusHeartbeatCommand,
    Kstx06PlusNodeAddressCommand,
    Kstx06PlusParametersCommand,
    Kstx06PlusReply,
    Kstx06PlusSetAngleCommand,
    Kstx06PlusUncalibratedTelemetry,
    MessageType,
    arbitration_id,
    decode_reply,
    parse_arbitration_id,
)
from flowgames.can import CanBitrate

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
        (Kstx06PlusParametersCommand(), b"_PARAM_"),
    ],
    ids=["activate", "diagnostic", "heartbeat", "parameters"],
)
def test_tag_only_commands_are_sent_unpadded(
    command: object, expected: bytes
) -> None:
    """A tag-only command is exactly its tag: a padded one gets _E1_."""
    data = command.to_bytes()  # pyright: ignore[reportAttributeAccessIssue]
    assert (
        data == expected
    ), "The firmware rejects a padded frame, so the bytes must be exact"


@pytest.mark.parametrize(
    ("address", "expected"),
    [
        (103, b"_CANID_\x67"),
        (1, b"_CANID_\x01"),
        (0, b"_CANID_\x00"),
        (254, b"_CANID_\xfe"),
    ],
    ids=["joint-3", "factory", "lowest", "highest"],
)
def test_node_address_command_matches_the_firmware(
    address: int, expected: bytes
) -> None:
    """_CANID_ then the address byte, 8 bytes in all.

    The firmware reads the address from byte 7 and refuses a shorter frame
    with _E1_.
    """
    data = Kstx06PlusNodeAddressCommand(address=address).to_bytes()
    assert (
        data == expected
    ), f"A new address must be _CANID_ plus one byte, got {data!r}"


@pytest.mark.parametrize("address", [-1, 255, 256])
def test_a_node_address_must_be_one_byte_and_not_broadcast(
    address: int,
) -> None:
    """255 is the broadcast address, which the joint refuses too (_E2_)."""
    with pytest.raises(ValueError, match="address"):
        Kstx06PlusNodeAddressCommand(address=address)


@pytest.mark.parametrize(
    ("bitrate", "expected"),
    [
        (CanBitrate.RATE_125K, b"_CAN_\x00"),
        (CanBitrate.RATE_250K, b"_CAN_\x01"),
        (CanBitrate.RATE_500K, b"_CAN_\x02"),
        (CanBitrate.RATE_1M, b"_CAN_\x03"),
    ],
    ids=["125k", "250k", "500k", "1m"],
)
def test_bitrate_command_matches_the_firmware(
    bitrate: CanBitrate, expected: bytes
) -> None:
    """_CAN_ then the firmware's bitrate code, 6 bytes in all."""
    data = Kstx06PlusBitrateCommand(bitrate=bitrate).to_bytes()
    assert (
        data == expected
    ), f"A new bitrate must be _CAN_ plus its code, got {data!r}"


@pytest.mark.parametrize("bitrate", [CanBitrate.RATE_100K, CanBitrate.RATE_50K])
def test_a_bitrate_the_joints_cannot_take_is_refused(
    bitrate: CanBitrate,
) -> None:
    """The joints support 125k, 250k, 500k and 1M only."""
    with pytest.raises(ValueError, match="bitrate"):
        Kstx06PlusBitrateCommand(bitrate=bitrate)


def test_the_motor_test_is_never_defined() -> None:
    """Nothing in the protocol can send _MT_, the firmware's motor test.

    _MT_ drives a joint's motor at full duty for 100 ms each way, too
    aggressive for the foil, so FlowGames never defines it.
    """
    values = list(vars(protocol).values())
    tags = [getattr(value, "TAG", b"") for value in values]
    constants = [value for value in values if isinstance(value, bytes)]
    assert not any(
        isinstance(tag, bytes) and tag.startswith(b"_MT_") for tag in tags
    ), "No command may carry the _MT_ tag"
    assert not any(
        constant.startswith(b"_MT_") for constant in constants
    ), "No constant may hold the _MT_ tag"


# --- Parameter dump --------------------------------------------------------


def test_the_dump_keys_are_the_firmwares() -> None:
    """A complete dump has every setting the firmware's _PARAM_ prints."""
    assert PARAMETER_KEYS == {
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
    }, f"Got {PARAMETER_KEYS}"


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


def test_uncalibrated_telemetry_carries_the_raw_adc_count() -> None:
    """A joint with no calibration sends _TP_ and a uint16 LE, 6 bytes."""
    telemetry = Kstx06PlusUncalibratedTelemetry.from_bytes(
        bytes.fromhex("5F54505F0008")
    )
    assert (
        telemetry.adc_count == 2048
    ), "A _TP_ frame must decode to the joint's raw ADC count"


def test_assembly_telemetry_carries_the_raw_adc_count() -> None:
    """A joint in assembly mode sends _ADC_ and a uint16 LE, 7 bytes."""
    telemetry = Kstx06PlusAssemblyTelemetry.from_bytes(
        bytes.fromhex("5F4144435FD204")
    )
    assert (
        telemetry.adc_count == 1234
    ), "An _ADC_ frame must decode to the joint's raw ADC count"


@pytest.mark.parametrize(
    ("decoder", "data", "match"),
    [
        (
            Kstx06PlusUncalibratedTelemetry,
            bytes.fromhex("5F54505F00080000"),
            "must be 6 bytes",
        ),
        (
            Kstx06PlusUncalibratedTelemetry,
            bytes.fromhex("5F41415F0000"),
            "_TP_ tag",
        ),
        (
            Kstx06PlusAssemblyTelemetry,
            bytes.fromhex("5F4144435FD2"),
            "must be 7 bytes",
        ),
        (
            Kstx06PlusAssemblyTelemetry,
            bytes.fromhex("5F54505F000800"),
            "_ADC_ tag",
        ),
    ],
    ids=["tp-long", "tp-wrong-tag", "adc-short", "adc-wrong-tag"],
)
def test_raw_adc_telemetry_rejects_malformed_frames(
    decoder: type[
        Kstx06PlusUncalibratedTelemetry | Kstx06PlusAssemblyTelemetry
    ],
    data: bytes,
    match: str,
) -> None:
    """A frame of the wrong length or tag is not that telemetry."""
    with pytest.raises(ValueError, match=match):
        decoder.from_bytes(data)


# --- Replies ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "reply"),
    [
        (b"_OK_", Kstx06PlusReply.OK),
        (b"_ACK_", Kstx06PlusReply.ACK),
        (b"_E0_", Kstx06PlusReply.E0),
        (b"_E1_", Kstx06PlusReply.E1),
        (b"_E2_", Kstx06PlusReply.E2),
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
