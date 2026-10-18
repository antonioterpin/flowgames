"""Tests for the load cell's CAN protocol: IDs, telemetry and commands.

The load cell's firmware parses frames exactly, so these tests pin the
layout the FlowGames driver and operator tool rely on, from the firmware
source and the hydrofoil repository's protocol: the joints' 29-bit ID
scheme on node 108; converted telemetry, lift then drag as little-endian
float32 in mN, NaN for a stale channel; every command FlowGames sends, at
exactly its length (tare, the guided calibration, the sign flips, the
parameter dump, the node address and the bitrate); the replies, including
tare's bare ``Ack``/``Nack``; the unsolicited ``_CAL_`` stage pushes; and
the parameter dump reassembled from the 8-byte frames it arrives in.
"""

import math
import struct

import pytest

from flowgames.can import CanBitrate
from flowgames.loadcell.hw.protocol import (
    CALIBRATION_ERROR_TEXT,
    CALIBRATION_STAGE_TEXT,
    PARAMETER_KEYS,
    CalibrationError,
    CalibrationStage,
    LoadCellAbortCommand,
    LoadCellBitrateCommand,
    LoadCellCalibrateCommand,
    LoadCellConfirmCommand,
    LoadCellDragSignCommand,
    LoadCellLiftSignCommand,
    LoadCellNodeAddressCommand,
    LoadCellParametersCommand,
    LoadCellReading,
    LoadCellReply,
    LoadCellTareCommand,
    MessageType,
    ParameterDumpAssembler,
    arbitration_id,
    decode_calibration_status,
    decode_reply,
)

LOAD_CELL_NODE = 108


def _as_float32(value: float) -> float:
    """Round a value to float32, as it travels on the wire."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


# --- IDs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message_type", "expected"),
    [
        (MessageType.TELEMETRY, 0x016C0000),
        (MessageType.COMMAND, 0x026C0000),
        (MessageType.REPLY, 0x036C0000),
    ],
)
def test_ids_follow_the_joints_scheme_on_node_108(
    message_type: MessageType, expected: int
) -> None:
    """An ID is (type << 24) | (node << 16), as on the joints' bus."""
    assert (
        arbitration_id(message_type, LOAD_CELL_NODE) == expected
    ), "A wrong ID would talk to another node or message type"


@pytest.mark.parametrize("node", [-1, 256])
def test_ids_refuse_a_node_outside_one_byte(node: int) -> None:
    """The node address is one byte of the ID."""
    with pytest.raises(ValueError, match=r"node must be in 0\.\.255"):
        arbitration_id(MessageType.TELEMETRY, node)


# --- Telemetry -------------------------------------------------------------


def test_telemetry_is_lift_then_drag_in_mn() -> None:
    """Bytes 0-3 are lift and bytes 4-7 drag, little-endian float32, mN."""
    reading = LoadCellReading.from_bytes(struct.pack("<ff", -62.4, 10.0))

    assert reading.lift_mn == _as_float32(
        -62.4
    ), "Lift must be the first float, in mN"
    assert reading.drag_mn == _as_float32(
        10.0
    ), "Drag must be the second float, in mN"


def test_a_stale_channel_reads_nan() -> None:
    """The node sends NaN for a channel without a fresh reading."""
    reading = LoadCellReading.from_bytes(struct.pack("<ff", math.nan, 3.0))

    assert math.isnan(reading.lift_mn), "A stale lift must stay NaN"
    assert reading.drag_mn == 3.0, "The other channel must still decode"


@pytest.mark.parametrize("length", [0, 6, 9])
def test_telemetry_must_be_exactly_eight_bytes(length: int) -> None:
    """Anything but 8 bytes is not a reading."""
    with pytest.raises(ValueError, match="8 bytes"):
        LoadCellReading.from_bytes(bytes(length))


# --- Commands --------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (LoadCellTareCommand(), b"_T_"),
        (
            LoadCellCalibrateCommand(proof_mass_g=112.34),
            b"_LD_" + struct.pack("<f", 112.34),
        ),
        (LoadCellConfirmCommand(), b"_LDA_"),
        (LoadCellAbortCommand(), b"_LDX_"),
        (LoadCellLiftSignCommand(negated=True), b"_LN_\x01"),
        (LoadCellLiftSignCommand(negated=False), b"_LN_\x00"),
        (LoadCellDragSignCommand(negated=True), b"_DN_\x01"),
        (LoadCellDragSignCommand(negated=False), b"_DN_\x00"),
        (LoadCellParametersCommand(), b"_PARAM_"),
        (LoadCellNodeAddressCommand(address=108), b"_CANID_\x6c"),
        (LoadCellBitrateCommand(bitrate=CanBitrate.RATE_125K), b"_CAN_\x00"),
        (LoadCellBitrateCommand(bitrate=CanBitrate.RATE_250K), b"_CAN_\x01"),
        (LoadCellBitrateCommand(bitrate=CanBitrate.RATE_500K), b"_CAN_\x02"),
        (LoadCellBitrateCommand(bitrate=CanBitrate.RATE_1M), b"_CAN_\x03"),
    ],
    ids=[
        "tare",
        "calibrate",
        "confirm",
        "abort",
        "lift-negated",
        "lift-normal",
        "drag-negated",
        "drag-normal",
        "parameters",
        "node-address",
        "bitrate-125k",
        "bitrate-250k",
        "bitrate-500k",
        "bitrate-1m",
    ],
)
def test_commands_are_exactly_their_bytes(
    command: (
        LoadCellTareCommand
        | LoadCellCalibrateCommand
        | LoadCellConfirmCommand
        | LoadCellAbortCommand
        | LoadCellLiftSignCommand
        | LoadCellDragSignCommand
        | LoadCellParametersCommand
        | LoadCellNodeAddressCommand
        | LoadCellBitrateCommand
    ),
    expected: bytes,
) -> None:
    """Each command is its tag plus any value, unpadded.

    The firmware matches tare, confirm, abort and the parameter dump by
    their exact length, so a padded frame would be refused.
    """
    assert (
        command.to_bytes() == expected
    ), f"{type(command).__name__} must be exactly {expected!r}"


@pytest.mark.parametrize("mass_g", [0.05, 0.0, -1.0, math.nan, math.inf])
def test_a_proof_mass_must_be_finite_and_at_least_a_tenth_of_a_gram(
    mass_g: float,
) -> None:
    """The node refuses a mass under 0.1 g, the divisor of its factors."""
    with pytest.raises(ValueError, match="proof_mass_g"):
        LoadCellCalibrateCommand(proof_mass_g=mass_g)


@pytest.mark.parametrize("address", [-1, 255, 256])
def test_a_node_address_must_be_one_byte_and_not_broadcast(
    address: int,
) -> None:
    """0xFF is the broadcast address, which the node refuses too."""
    with pytest.raises(ValueError, match="address"):
        LoadCellNodeAddressCommand(address=address)


@pytest.mark.parametrize("bitrate", [CanBitrate.RATE_100K, CanBitrate.RATE_50K])
def test_a_bitrate_the_load_cell_cannot_take_is_refused(
    bitrate: CanBitrate,
) -> None:
    """The node supports 125k, 250k, 500k and 1M only."""
    with pytest.raises(ValueError, match="bitrate"):
        LoadCellBitrateCommand(bitrate=bitrate)


# --- Replies and calibration pushes ----------------------------------------


@pytest.mark.parametrize(
    ("data", "reply"),
    [
        (b"Ack", LoadCellReply.ACK),
        (b"Nack", LoadCellReply.NACK),
        (b"_OK_", LoadCellReply.OK),
        (b"_E1_", LoadCellReply.E1),
        (b"_E2_", LoadCellReply.E2),
    ],
)
def test_replies_decode(data: bytes, reply: LoadCellReply) -> None:
    """Tare answers a bare Ack/Nack; the other commands _OK_/_E1_/_E2_."""
    assert decode_reply(data) is reply, f"{data!r} must decode as {reply.name}"


@pytest.mark.parametrize("data", [b"_OK_\x00", b"Ackk", b"_E4_", b""])
def test_unknown_or_padded_replies_are_refused(data: bytes) -> None:
    """Only an exact, known code is a reply."""
    with pytest.raises(ValueError, match="Unknown load cell reply"):
        decode_reply(data)


@pytest.mark.parametrize(
    ("data", "stage", "error"),
    [
        (b"_CAL_\x00", CalibrationStage.TARE_LIFT, None),
        (b"_CAL_\x01", CalibrationStage.PROMPT_LIFT, None),
        (b"_CAL_\x09", CalibrationStage.DONE, None),
        (
            b"_CAL_\xfe\x04",
            CalibrationStage.ERROR,
            CalibrationError.ABORTED_BY_HOST,
        ),
        (
            b"_CAL_\xfe\x02",
            CalibrationStage.ERROR,
            CalibrationError.SINGULAR_MATRIX,
        ),
    ],
    ids=["tare-lift", "prompt-lift", "done", "aborted", "singular"],
)
def test_calibration_pushes_decode(
    data: bytes,
    stage: CalibrationStage,
    error: CalibrationError | None,
) -> None:
    """A _CAL_ push is a stage byte, plus a reason byte for an error."""
    assert decode_calibration_status(data) == (
        stage,
        error,
    ), f"{data!r} must decode as {stage.name}, {error}"


def test_a_reply_is_not_a_calibration_push() -> None:
    """Ordinary replies share the reply ID; they decode as no push."""
    assert (
        decode_calibration_status(b"_OK_") is None
    ), "A reply that is not _CAL_ must not be read as a stage"


@pytest.mark.parametrize(
    "data",
    [b"_CAL_", b"_CAL_\x0a", b"_CAL_\x01\x00", b"_CAL_\xfe", b"_CAL_\xfe\x09"],
    ids=[
        "no-stage",
        "unknown-stage",
        "stage-with-extra-byte",
        "error-without-reason",
        "unknown-reason",
    ],
)
def test_malformed_calibration_pushes_are_refused(data: bytes) -> None:
    """A _CAL_ push that cannot be read raises instead of looking quiet."""
    with pytest.raises(ValueError, match="_CAL_"):
        decode_calibration_status(data)


def test_only_the_three_prompts_wait_for_the_operator() -> None:
    """The sequence stops for a person only to hang or remove the mass."""
    waiting = {stage for stage in CalibrationStage if stage.waits_for_operator}

    assert waiting == {
        CalibrationStage.PROMPT_LIFT,
        CalibrationStage.PROMPT_UNLOAD_DRAG,
        CalibrationStage.PROMPT_DRAG,
    }, f"Only the three prompts may wait for _LDA_, got {waiting}"
    assert {stage for stage in CalibrationStage if stage.is_terminal} == {
        CalibrationStage.DONE,
        CalibrationStage.ERROR,
    }, "Only DONE and ERROR may end the sequence"


def test_every_stage_and_reason_has_its_operator_text() -> None:
    """Whatever the node pushes, the operator is told what it means."""
    stages = set(CalibrationStage) - set(CALIBRATION_STAGE_TEXT)
    reasons = set(CalibrationError) - set(CALIBRATION_ERROR_TEXT)

    assert not stages, f"Stages without a text: {stages}"
    assert not reasons, f"Reasons without a text: {reasons}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            CALIBRATION_STAGE_TEXT[CalibrationStage.PROMPT_LIFT],
            "Hang the proof mass on the LIFT pulley, then confirm.",
        ),
        (
            CALIBRATION_STAGE_TEXT[CalibrationStage.DONE],
            "Calibration complete -- S^-1 is live.",
        ),
        (
            CALIBRATION_ERROR_TEXT[CalibrationError.ABORTED_BY_HOST],
            "Aborted. Nothing was written.",
        ),
    ],
    ids=["prompt-lift", "done", "aborted"],
)
def test_the_texts_are_the_hydrofoil_tools_word_for_word(
    text: str, expected: str
) -> None:
    """Both tools tell the operator the same thing at the same step."""
    assert text == expected, f"Expected the can_ui's {expected!r}, got {text!r}"


# --- The parameter dump ----------------------------------------------------

_DUMP_TEXT = (
    b"_P_BEG_"
    b"can_addr=0x6C\r\n"
    b"can_bitrate=3\r\n"
    b"gain_idx=5\r\n"
    b"rate_idx=4\r\n"
    b"inv_ll_milli=1002\r\n"
    b"inv_ld_milli=-31\r\n"
    b"inv_dl_milli=4\r\n"
    b"inv_dd_milli=998\r\n"
    b"negate_rows=0\r\n"
    b"cal_mass_milli=112340\r\n"
    b"raw_mode=0\r\n"
    b"_P_END"
)


def _frames(data: bytes) -> list[bytes]:
    """Split a dump into the 8-byte frames the firmware sends it in."""
    return [data[i : i + 8] for i in range(0, len(data), 8)]


def test_parameter_dump_is_reassembled_from_its_frames() -> None:
    """Every key=value line comes back once the _P_END frame arrives."""
    assembler = ParameterDumpAssembler()
    frames = _frames(_DUMP_TEXT)

    partial = [assembler.add(frame) for frame in frames[:-1]]
    parameters = assembler.add(frames[-1])

    assert all(
        result is None for result in partial
    ), "Nothing may be returned before the dump has ended"
    assert parameters == {
        "can_addr": "0x6C",
        "can_bitrate": "3",
        "gain_idx": "5",
        "rate_idx": "4",
        "inv_ll_milli": "1002",
        "inv_ld_milli": "-31",
        "inv_dl_milli": "4",
        "inv_dd_milli": "998",
        "negate_rows": "0",
        "cal_mass_milli": "112340",
        "raw_mode": "0",
    }, f"The dump must parse to every key and value, got {parameters}"


def test_the_dump_keys_are_the_firmwares() -> None:
    """A complete dump has every setting the firmware's _PARAM_ prints."""
    assert PARAMETER_KEYS == {
        "can_addr",
        "can_bitrate",
        "gain_idx",
        "rate_idx",
        "inv_ll_milli",
        "inv_ld_milli",
        "inv_dl_milli",
        "inv_dd_milli",
        "negate_rows",
        "cal_mass_milli",
        "raw_mode",
    }, f"Got {PARAMETER_KEYS}"


def test_a_dump_with_lost_frames_parses_what_is_left() -> None:
    """Frames lost on the bus garble lines; the dump never raises.

    The node's firmware never resends a frame that lost arbitration, so a
    dump can arrive with whole frames missing (on the setup, 2026-10-18).
    Raising here would stop the driver's read thread; instead a line with
    no ``=`` is skipped, and the missing keys show the dump is incomplete.
    """
    assembler = ParameterDumpAssembler()

    parameters = assembler.add(
        b"_P_BEG_can_addr=0x6C\r\nbroken line\r\nraw_mode=0\r\n_P_END"
    )

    assert parameters is not None, "The dump ended, so it must parse"
    assert parameters == {
        "can_addr": "0x6C",
        "raw_mode": "0",
    }, f"Only the well-formed lines, got {parameters}"
    assert not PARAMETER_KEYS <= parameters.keys(), "Keys must be missing"


def test_frames_before_a_dump_begins_are_ignored() -> None:
    """Replies already queued, or a dump's tail, cannot start a dump."""
    assembler = ParameterDumpAssembler()

    assert assembler.add(b"_OK_") is None, "A reply cannot start a dump"
    assert assembler.add(b"=0\r\n") is None, "A stray chunk cannot either"
    for frame in _frames(_DUMP_TEXT)[:-1]:
        assembler.add(frame)
    parameters = assembler.add(_frames(_DUMP_TEXT)[-1])

    assert parameters is not None, "The dump must still end after them"
    assert (
        parameters["can_addr"] == "0x6C"
    ), "The dump must still parse after unrelated frames"
