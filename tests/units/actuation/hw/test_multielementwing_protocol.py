"""Tests for the multielementwing binary serial protocol.

The Teensy firmware (``wing_protocol.h`` / ``rl_server.cpp``) is the
reference for every byte. These tests pin the Python mirror to it with
hand-built bytes, so they need no hardware and no serial port.
"""

import math
import struct
from collections.abc import Callable
from enum import Enum

import pytest

from flowgames.actuation.hw.multielementwing.protocol import (
    DETAIL_NONE,
    MAX_PAYLOAD,
    MAX_PERIOD_US,
    MAX_STEP_DEG,
    MAX_TARE_SAMPLES,
    MIN_PERIOD_US,
    N_COORDS,
    N_FORCES,
    PROTOCOL_VERSION,
    SYNC,
    TELEMETRY_SIZE,
    Ack,
    Flag,
    Frame,
    FrameParser,
    HelloAck,
    MsgType,
    Status,
    Telemetry,
    check_target,
    crc16_ccitt_false,
    encode_frame,
    hello,
    hold,
    move_to,
    normalized_to_coord,
    ping,
    set_target,
    start_stream,
    stop_stream,
    tare,
)

# ─── Constants and enums ────────────────────────────────────────────────────

# Every value below is copied from wing_protocol.h.
FIRMWARE_MSG_TYPES = {
    "HELLO": 0x01,
    "START_STREAM": 0x02,
    "STOP_STREAM": 0x03,
    "SET_TARGET": 0x04,
    "CHECK_TARGET": 0x05,
    "MOVE_TO": 0x06,
    "HOLD": 0x07,
    "TARE": 0x08,
    "PING": 0x09,
    "HELLO_ACK": 0x81,
    "ACK": 0x82,
    "TELEMETRY": 0x83,
}
FIRMWARE_STATUS = {
    "OK": 0,
    "BAD_LENGTH": 1,
    "NOT_FINITE": 2,
    "OUT_OF_RANGE": 3,
    "INFEASIBLE_TARGET": 4,
    "INFEASIBLE_PATH": 5,
    "WRONG_STATE": 6,
    "ADC_ERROR": 7,
    "MOTION_FAILED": 8,
    "UNKNOWN_COMMAND": 9,
    "BAD_ARGUMENT": 10,
}
FIRMWARE_FLAGS = {
    "STREAMING": 1 << 0,
    "MOVING": 1 << 1,
    "PATH_BLOCKED": 1 << 2,
    "ADC_ERROR": 1 << 3,
    "WATCHDOG": 1 << 4,
    "TARED": 1 << 5,
}


def test_framing_constants_match_firmware() -> None:
    """Sync bytes, version and sizes equal the WING_* defines."""
    assert SYNC == b"\xa5\x5a", f"Frames must start with A5 5A, got {SYNC!r}"
    assert PROTOCOL_VERSION == 1, "The host must speak protocol version 1"
    assert N_COORDS == 12, "The setup has 4 elements x [x, y, t] coordinates"
    assert N_FORCES == 8, "The setup has 4 elements x [L, D] forces"
    assert MAX_PAYLOAD == 256, "The firmware drops payloads over 256 bytes"
    assert DETAIL_NONE == 0xFF, "0xFF must mean 'no coordinate or servo'"


@pytest.mark.parametrize(
    ("enum", "firmware"),
    [
        (MsgType, FIRMWARE_MSG_TYPES),
        (Status, FIRMWARE_STATUS),
        (Flag, FIRMWARE_FLAGS),
    ],
    ids=["MsgType", "Status", "Flag"],
)
def test_enum_matches_firmware(
    enum: type[Enum], firmware: dict[str, int]
) -> None:
    """Each enum has exactly the firmware's names, with the same numbers."""
    mirrored = {member.name: member.value for member in enum}
    assert (
        mirrored == firmware
    ), f"{enum.__name__} must mirror wing_protocol.h one to one"


# ─── CRC ────────────────────────────────────────────────────────────────────


def test_crc_matches_ccitt_false_check_value() -> None:
    """CRC-16/CCITT-FALSE of the standard check string is 0x29B1."""
    crc = crc16_ccitt_false(b"123456789")
    assert (
        crc == 0x29B1
    ), f"The CRC must be CCITT-FALSE (poly 0x1021, init 0xFFFF), got {crc:#06x}"


def test_crc_of_empty_input_is_the_init_value() -> None:
    """With no data the CRC is its init value 0xFFFF, not 0."""
    crc = crc16_ccitt_false(b"")
    assert crc == 0xFFFF, f"The CRC must start from 0xFFFF, got {crc:#06x}"


# ─── Frame encoding ─────────────────────────────────────────────────────────


def test_encode_frame_byte_layout() -> None:
    """Sync, type, seq and len come first, little-endian, then payload, CRC."""
    frame = encode_frame(MsgType.SET_TARGET, 0x1234, b"\x01\x02\x03")
    assert frame[:2] == b"\xa5\x5a", "A frame must start with the sync bytes"
    assert frame[2] == 0x04, "The type byte must follow the sync bytes"
    assert frame[3:5] == b"\x34\x12", "seq must be a little-endian u16"
    assert frame[5:7] == b"\x03\x00", "len must be a little-endian u16"
    assert frame[7:10] == b"\x01\x02\x03", "The payload must follow len"
    assert len(frame) == 9 + 3, "A frame is 9 bytes of framing + payload"


def test_encode_frame_crc_covers_type_through_payload() -> None:
    """The trailing little-endian CRC covers type ... payload, not the sync."""
    frame = encode_frame(MsgType.PING, 7, b"\xaa\xbb")
    expected = crc16_ccitt_false(frame[2:-2])
    assert frame[-2:] == expected.to_bytes(
        2, "little"
    ), "The CRC must be computed over type..payload and sent little-endian"


def test_encode_frame_accepts_the_largest_payload() -> None:
    """A payload of exactly MAX_PAYLOAD bytes is still a valid frame."""
    frame = encode_frame(MsgType.ACK, 0, bytes(MAX_PAYLOAD))
    assert len(frame) == 9 + MAX_PAYLOAD, "256 bytes must fit in one frame"


def test_encode_frame_rejects_oversized_payload() -> None:
    """A payload over 256 bytes raises: the firmware would drop the frame."""
    with pytest.raises(ValueError, match="payload"):
        encode_frame(MsgType.ACK, 0, bytes(MAX_PAYLOAD + 1))


@pytest.mark.parametrize(
    ("msg_type", "seq", "field"),
    [(0x100, 0, "msg_type"), (-1, 0, "msg_type"), (1, 0x10000, "seq")],
)
def test_encode_frame_rejects_fields_that_do_not_fit(
    msg_type: int, seq: int, field: str
) -> None:
    """A type or seq outside its u8/u16 field raises instead of wrapping."""
    with pytest.raises(ValueError, match=field):
        encode_frame(msg_type, seq, b"")


# ─── Frame parsing ──────────────────────────────────────────────────────────


def test_parser_returns_two_frames_from_one_chunk() -> None:
    """Two back-to-back frames in one read both come out, in order."""
    data = encode_frame(MsgType.ACK, 1, b"\x01") + encode_frame(
        MsgType.TELEMETRY, 2, b"\x02\x03"
    )
    frames = FrameParser().feed(data)
    assert frames == [
        Frame(MsgType.ACK, 1, b"\x01"),
        Frame(MsgType.TELEMETRY, 2, b"\x02\x03"),
    ], "Every frame in a chunk must be returned, in arrival order"


def test_parser_counts_no_drops_on_a_clean_stream() -> None:
    """Back-to-back valid frames discard no byte and count no error."""
    parser = FrameParser()
    parser.feed(encode_frame(MsgType.ACK, 1, b"\x01") * 3)
    drops = (parser.skipped_bytes, parser.length_errors, parser.crc_errors)
    assert drops == (0, 0, 0), "A clean stream must not count any drop"


@pytest.mark.parametrize("chunk_size", [1, 4, 10])
def test_parser_reassembles_a_frame_split_across_reads(chunk_size: int) -> None:
    """A frame split over several reads is returned once, on the last piece."""
    data = encode_frame(MsgType.HELLO_ACK, 9, bytes(range(8)))
    parser = FrameParser()
    pieces = [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]
    results = [parser.feed(piece) for piece in pieces]
    assert all(
        r == [] for r in results[:-1]
    ), "No frame may come out before its last byte arrived"
    assert results[-1] == [
        Frame(MsgType.HELLO_ACK, 9, bytes(range(8)))
    ], "The reassembled frame must equal the one that was sent"


def test_parser_resyncs_after_garbage() -> None:
    """Noise before a frame, even a lone sync byte, is skipped."""
    # 0xA5 0xA5 0x5A: the first A5 is noise, the second starts the frame.
    garbage = b"\x00\x5a\xff\xa5\x13\xa5"
    frame = encode_frame(MsgType.PING, 3)
    frames = FrameParser().feed(garbage + frame)
    assert frames == [
        Frame(MsgType.PING, 3, b"")
    ], "The parser must find the frame after any garbage"


def test_parser_counts_the_bytes_it_skips() -> None:
    """Every garbage byte, including a lone or repeated A5, is counted."""
    garbage = b"\x00\x5a\xff\xa5\x13\xa5"
    parser = FrameParser()
    parser.feed(garbage + encode_frame(MsgType.PING, 3))
    assert parser.skipped_bytes == len(garbage), (
        "skipped_bytes must count exactly the bytes thrown away while "
        "hunting for the sync bytes"
    )


def test_parser_drops_and_counts_a_bad_crc() -> None:
    """A corrupted frame is dropped and counted; the next one still parses."""
    bad = bytearray(encode_frame(MsgType.ACK, 1, b"\x00\x00"))
    bad[7] ^= 0x01  # flip one payload bit
    good = encode_frame(MsgType.ACK, 2, b"\x00\x00")
    parser = FrameParser()
    frames = parser.feed(bytes(bad) + good)
    assert frames == [
        Frame(MsgType.ACK, 2, b"\x00\x00")
    ], "A frame with a bad CRC must be dropped, the next one kept"
    assert parser.crc_errors == 1, "Each bad CRC must be counted once"


def test_parser_drops_an_oversized_length() -> None:
    """A header announcing more than 256 bytes is dropped, like the firmware."""
    # Header only: A5 5A, type, seq 0, len 257 -- no payload follows.
    oversized = SYNC + bytes([MsgType.ACK, 0, 0]) + (257).to_bytes(2, "little")
    good = encode_frame(MsgType.ACK, 5, b"\x01")
    parser = FrameParser()
    frames = parser.feed(oversized + good)
    assert frames == [
        Frame(MsgType.ACK, 5, b"\x01")
    ], "The parser must not wait for 257 bytes; it must resync instead"
    assert (
        parser.crc_errors == 0
    ), "Like the firmware, an oversized length is not a CRC error"
    assert parser.length_errors == 1, "The oversized header must be counted"


# ─── Payload builders ───────────────────────────────────────────────────────

POSE = [i / 11 for i in range(12)]  # 12 distinct values in [0, 1]


def test_firmware_limits_match_rl_server() -> None:
    """The host-side limits equal the constants in rl_server.cpp."""
    assert (MIN_PERIOD_US, MAX_PERIOD_US) == (
        12_000,
        1_000_000,
    ), "The tick period range must match the firmware's"
    assert MAX_STEP_DEG == 30.0, "The step limit must match the firmware's"
    assert MAX_TARE_SAMPLES == 5000, "The tare limit must match the firmware's"


@pytest.mark.parametrize(
    ("payload", "length"),
    [
        (hello(), 0),
        (start_stream(20_000, 3.0, 500), 12),
        (stop_stream(), 0),
        (set_target(POSE), 48),
        (check_target(POSE), 48),
        (move_to(POSE, 3.0, 20), 54),
        (hold(), 0),
        (tare(500), 2),
        (ping(), 0),
    ],
    ids=[
        "hello",
        "start_stream",
        "stop_stream",
        "set_target",
        "check_target",
        "move_to",
        "hold",
        "tare",
        "ping",
    ],
)
def test_payload_length_matches_firmware(payload: bytes, length: int) -> None:
    """Each payload has the exact length the firmware's handler checks."""
    assert (
        len(payload) == length
    ), "A wrong length is answered with BAD_LENGTH by the firmware"


def test_start_stream_packs_period_step_watchdog() -> None:
    """START_STREAM is u32 period_us, f32 max_step_deg, u32 watchdog_ms."""
    fields = struct.unpack("<IfI", start_stream(20_000, 3.0, 500))
    assert fields == (
        20_000,
        3.0,
        500,
    ), "The fields must be in the order and types rl_server.cpp reads"


@pytest.mark.parametrize("builder", [set_target, check_target])
def test_target_payload_is_twelve_float32(
    builder: Callable[..., bytes],
) -> None:
    """SET_TARGET and CHECK_TARGET carry the 12 coords as little-endian f32."""
    decoded = struct.unpack("<12f", builder(POSE))
    assert decoded == pytest.approx(
        POSE, abs=1e-7
    ), "The coordinates must arrive in order, as float32"


def test_move_to_appends_step_and_delay() -> None:
    """MOVE_TO is the 12 coords, then f32 max_step_deg and u16 step_delay_ms."""
    payload = move_to(POSE, 2.5, 40)
    assert struct.unpack_from("<fH", payload, 48) == (
        2.5,
        40,
    ), "Step and delay must follow the coordinates"


def test_tare_packs_sample_count() -> None:
    """TARE is one u16 sample count."""
    assert tare(500) == (500).to_bytes(2, "little"), "TARE must be a u16"


def test_builders_accept_the_firmware_boundaries() -> None:
    """Values exactly at the firmware's limits are accepted."""
    set_target([0.0] * 12)
    set_target([1.0] * 12)
    start_stream(MIN_PERIOD_US, MAX_STEP_DEG, 0)
    start_stream(MAX_PERIOD_US, 1e-3, 2**32 - 1)
    move_to(POSE, MAX_STEP_DEG, 0xFFFF)
    tare(1)
    tare(MAX_TARE_SAMPLES)


@pytest.mark.parametrize("builder", [set_target, check_target])
@pytest.mark.parametrize(
    ("coords", "match"),
    [
        ([0.5] * 11, "12 coordinates"),
        ([0.5] * 13, "12 coordinates"),
        ([0.5] * 5 + [math.nan] + [0.5] * 6, "coordinate 5 is not finite"),
        ([math.inf] + [0.5] * 11, "coordinate 0 is not finite"),
        ([0.5] * 11 + [-0.01], r"coordinate 11 .* outside \[0, 1\]"),
        ([1.01] + [0.5] * 11, r"coordinate 0 .* outside \[0, 1\]"),
    ],
    ids=["11", "13", "nan", "inf", "below-0", "above-1"],
)
def test_target_builders_reject_invalid_coords(
    builder: Callable[..., bytes], coords: list[float], match: str
) -> None:
    """Coords the firmware would refuse raise, naming the bad index."""
    with pytest.raises(ValueError, match=match):
        builder(coords)


def test_move_to_rejects_invalid_coords() -> None:
    """MOVE_TO validates its coordinates like SET_TARGET."""
    with pytest.raises(ValueError, match="coordinate 0 is not finite"):
        move_to([math.nan] + [0.5] * 11, 3.0, 20)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"period_us": MIN_PERIOD_US - 1}, "period_us"),
        ({"period_us": MAX_PERIOD_US + 1}, "period_us"),
        ({"max_step_deg": 0.0}, "max_step_deg"),
        ({"max_step_deg": -1.0}, "max_step_deg"),
        ({"max_step_deg": MAX_STEP_DEG + 0.5}, "max_step_deg"),
        ({"max_step_deg": math.nan}, "max_step_deg"),
        ({"watchdog_ms": -1}, "watchdog_ms"),
        ({"watchdog_ms": 2**32}, "watchdog_ms"),
    ],
)
def test_start_stream_rejects_invalid_arguments(
    kwargs: dict[str, float], match: str
) -> None:
    """START_STREAM arguments outside the firmware's ranges raise."""
    args = {"period_us": 20_000, "max_step_deg": 3.0, "watchdog_ms": 500}
    with pytest.raises(ValueError, match=match):
        start_stream(**{**args, **kwargs})


@pytest.mark.parametrize(
    ("max_step_deg", "step_delay_ms", "match"),
    [
        (0.0, 20, "max_step_deg"),
        (MAX_STEP_DEG + 0.5, 20, "max_step_deg"),
        (3.0, -1, "step_delay_ms"),
        (3.0, 0x10000, "step_delay_ms"),
    ],
)
def test_move_to_rejects_invalid_arguments(
    max_step_deg: float, step_delay_ms: int, match: str
) -> None:
    """MOVE_TO step and delay outside their ranges raise."""
    with pytest.raises(ValueError, match=match):
        move_to(POSE, max_step_deg, step_delay_ms)


@pytest.mark.parametrize("num_samples", [0, MAX_TARE_SAMPLES + 1])
def test_tare_rejects_invalid_sample_count(num_samples: int) -> None:
    """TARE needs 1 to 5000 samples."""
    with pytest.raises(ValueError, match="num_samples"):
        tare(num_samples)


# ─── Reply decoders ─────────────────────────────────────────────────────────

APPLIED = [i / 20 for i in range(12)]
TARGET = [1 - i / 20 for i in range(12)]
FORCES = [-1.5, 2.25, math.nan, 0.0, 3.5, -4.0, 5.0, math.nan]


def _telemetry_payload(flags: int = 0, forces: list[float] = FORCES) -> bytes:
    # u32 t_us | u32 tick | u16 flags | u16 last_cmd_seq | u8 last_status |
    # u8 last_detail | u16 rejected | f32 applied[12] | f32 target[12] |
    # f32 LD[8] -- the order of send_telemetry() in rl_server.cpp.
    return struct.pack(
        "<IIHHBBH12f12f8f",
        123_456_789,
        4242,
        flags,
        0xBEEF,
        Status.INFEASIBLE_PATH,
        3,
        17,
        *APPLIED,
        *TARGET,
        *forces,
    )


def test_hello_ack_decodes_version_counts_and_period() -> None:
    """HELLO_ACK is u16 version, u8 n_coords, u8 n_forces, u32 period."""
    ack = HelloAck.from_payload(struct.pack("<HBBI", 1, 12, 8, 20_000))
    assert ack == HelloAck(
        version=1, n_coords=12, n_forces=8, default_period_us=20_000
    ), "Every HELLO_ACK field must decode from its offset"


def test_ack_decodes_command_status_seq_detail() -> None:
    """ACK is u8 cmd_type, u8 status, u16 cmd_seq, u8 detail, u8 reserved."""
    payload = bytes([MsgType.SET_TARGET, 4]) + b"\x34\x12" + bytes([7, 0])
    ack = Ack.from_payload(payload)
    assert ack == Ack(
        cmd_type=MsgType.SET_TARGET,
        status=Status.INFEASIBLE_TARGET,
        cmd_seq=0x1234,
        detail=7,
    ), "Every ACK field must decode from its offset"
    assert isinstance(ack.status, Status), "The status must be a Status"


def test_ack_rejects_an_unknown_status() -> None:
    """A status code the protocol does not define raises."""
    payload = bytes([MsgType.PING, 99, 0, 0, DETAIL_NONE, 0])
    with pytest.raises(ValueError, match="Status"):
        Ack.from_payload(payload)


def test_telemetry_is_144_bytes() -> None:
    """The telemetry layout is the 144 bytes rl_server.cpp sends."""
    assert TELEMETRY_SIZE == 144, "Telemetry must be 16 + 48 + 48 + 32 bytes"


def test_telemetry_decodes_every_field() -> None:
    """Header fields, both poses and the forces decode from their offsets."""
    t = Telemetry.from_payload(_telemetry_payload())
    assert (t.t_us, t.tick, t.last_cmd_seq) == (
        123_456_789,
        4242,
        0xBEEF,
    ), "Time, tick and last command seq must decode from the header"
    assert t.last_status == Status.INFEASIBLE_PATH, "last_status is a Status"
    assert (t.last_detail, t.rejected) == (
        3,
        17,
    ), "Detail and rejected count must decode from the header"
    assert t.applied == pytest.approx(
        APPLIED, abs=1e-7
    ), "applied must be the 12 coords after the header"
    assert t.target == pytest.approx(
        TARGET, abs=1e-7
    ), "target must be the 12 coords after applied"
    assert len(t.forces) == 8, "There must be 8 forces"


def test_telemetry_keeps_nan_forces() -> None:
    """NaN forces (ADC error) stay NaN; the other values stay intact."""
    forces = Telemetry.from_payload(_telemetry_payload()).forces
    nan_at = [i for i, f in enumerate(forces) if math.isnan(f)]
    assert nan_at == [2, 7], "NaN forces must decode as NaN, in place"
    assert [forces[i] for i in (0, 1, 4)] == [
        -1.5,
        2.25,
        3.5,
    ], "Finite forces must decode exactly"


@pytest.mark.parametrize("flag", list(Flag))
def test_telemetry_decodes_each_flag_bit(flag: Flag) -> None:
    """Each flag bit on its own decodes to exactly that Flag."""
    t = Telemetry.from_payload(_telemetry_payload(flags=flag))
    assert t.flags == flag, f"Bit {int(flag):#x} must decode as {flag!r}"


def test_telemetry_decodes_all_flags_together() -> None:
    """All six bits set decode to all six flags."""
    every = 0b111111
    t = Telemetry.from_payload(_telemetry_payload(flags=every))
    assert all(f in t.flags for f in Flag), "Every set bit must be a Flag"


@pytest.mark.parametrize(
    ("decoder", "size"),
    [(HelloAck, 8), (Ack, 6), (Telemetry, TELEMETRY_SIZE)],
)
@pytest.mark.parametrize("delta", [-1, 1])
def test_decoders_reject_a_wrong_length(
    decoder: type, size: int, delta: int
) -> None:
    """A payload one byte short or long raises instead of misreading."""
    with pytest.raises(ValueError, match="bytes"):
        decoder.from_payload(bytes(size + delta))


# ─── Coordinate mapping ─────────────────────────────────────────────────────


@pytest.mark.parametrize(("v", "coord"), [(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)])
def test_normalized_to_coord_maps_flowgames_range(
    v: float, coord: float
) -> None:
    """FlowGames [-1, 1] maps linearly onto the firmware's [0, 1]."""
    assert (
        normalized_to_coord(v) == coord
    ), "coord = (v + 1) / 2 must send -1, 0, 1 to 0, 0.5, 1"
