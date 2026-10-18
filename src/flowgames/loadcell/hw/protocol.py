"""CAN protocol for the lift/drag load cell.

The load cell is a node on the joints' bus (node 108 once commissioned)
with the same 29-bit extended IDs: the message type in bits 28-24, the node
address in bits 23-16, bits 15-0 zero.

- type 1, telemetry: lift then drag, little-endian float32 in mN, untagged,
  streamed at 100 Hz from power-up; NaN for a channel without a fresh
  reading.
- type 2, commands, sent by the host: an ASCII tag plus any value, never
  padded. The firmware matches ``_T_``, ``_LDA_``, ``_LDX_`` and
  ``_PARAM_`` by their exact length.
- type 3, replies and unprompted notices: tare answers a bare ``Ack`` or
  ``Nack``, every other command ``_OK_``, ``_E1_`` or ``_E2_``. The guided
  calibration pushes ``_CAL_`` plus a stage byte (and a reason byte for an
  error), and ``_PARAM_`` answers one text split into 8-byte frames.

Only the commands FlowGames uses are defined here: tare, the guided
calibration, the sign flips, the parameter dump, the node address and the
bitrate. The amplifier's gain and output rate (``_GAIN_``, ``_ODR_``) and
raw mode (``_RAW_``) are left to the firmware's development tools.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import ClassVar

from flowgames.can import CanBitrate

FRAME_LENGTH = 8
MIN_PROOF_MASS_G = 0.1
BROADCAST_ADDRESS = 0xFF

CALIBRATION_TAG = b"_CAL_"
PARAMETERS_BEGIN = b"_P_BEG_"
PARAMETERS_END = b"_P_END"

# The settings a complete ``_PARAM_`` dump has, as the firmware prints them.
PARAMETER_KEYS = frozenset(
    {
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
    }
)

_READING_FORMAT = "<ff"
_MASS_FORMAT = "<f"
_TYPE_SHIFT = 24
_NODE_SHIFT = 16
_NODE_MASK = 0xFF
_BITRATE_CODES = {
    CanBitrate.RATE_125K: 0,
    CanBitrate.RATE_250K: 1,
    CanBitrate.RATE_500K: 2,
    CanBitrate.RATE_1M: 3,
}


class MessageType(IntEnum):
    """Message type carried in bits 28-24 of the arbitration ID."""

    TELEMETRY = 1
    COMMAND = 2
    REPLY = 3


def arbitration_id(message_type: MessageType, node: int) -> int:
    """Build the 29-bit extended arbitration ID of a load cell message.

    Args:
        message_type: Type of the message.
        node: The load cell's node address (0..255), e.g. 108.

    Returns:
        The ID with the type in bits 28-24, the node in bits 23-16 and
        bits 15-0 clear.

    Raises:
        ValueError: If the node does not fit the 8-bit node field.
    """
    if not 0 <= node <= _NODE_MASK:
        raise ValueError(f"node must be in 0..255, got {node}.")
    return (int(message_type) << _TYPE_SHIFT) | (node << _NODE_SHIFT)


@dataclass(frozen=True)
class LoadCellReading:
    """One telemetry frame: lift and drag, in mN.

    Attributes:
        lift_mn: Lift, in mN; NaN if the lift channel is stale.
        drag_mn: Drag, in mN; NaN if the drag channel is stale.
    """

    lift_mn: float
    drag_mn: float

    @classmethod
    def from_bytes(cls, data: bytes) -> LoadCellReading:
        """Deserializes a telemetry payload.

        Args:
            data: A received CAN payload.

        Returns:
            The decoded reading, NaN passed through.

        Raises:
            ValueError: If the payload is not 8 bytes.
        """
        if len(data) != FRAME_LENGTH:
            raise ValueError(
                f"A load cell reading must be {FRAME_LENGTH} bytes, got"
                f" {len(data)}."
            )
        lift_mn, drag_mn = struct.unpack(_READING_FORMAT, bytes(data))
        return cls(lift_mn=lift_mn, drag_mn=drag_mn)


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
class LoadCellTareCommand(_TagOnlyCommand):
    """``_T_``: zero both channels on whatever load is on them now.

    Answered with ``Ack``, or ``Nack`` if the tare failed or a calibration
    is in progress. The node is busy for about 0.3 s, so one or two NaN
    readings follow.
    """

    TAG: ClassVar[bytes] = b"_T_"


@dataclass(frozen=True)
class LoadCellCalibrateCommand:
    """``_LD_``: start the guided calibration with a proof mass.

    Answered with ``_OK_``, then ``_CAL_`` pushes as the sequence runs.

    Attributes:
        proof_mass_g: The proof mass, in grams.
    """

    TAG: ClassVar[bytes] = b"_LD_"

    proof_mass_g: float

    def __post_init__(self) -> None:
        """Refuses a mass the node would refuse.

        Raises:
            ValueError: If the mass is not finite or is under 0.1 g.
        """
        if not (
            math.isfinite(self.proof_mass_g)
            and self.proof_mass_g >= MIN_PROOF_MASS_G
        ):
            raise ValueError(
                f"proof_mass_g must be finite and at least {MIN_PROOF_MASS_G}"
                f" g, got {self.proof_mass_g}."
            )

    def to_bytes(self) -> bytes:
        """Serializes to the 8-byte CAN payload.

        Returns:
            The tag followed by the mass as a little-endian float32.
        """
        return self.TAG + struct.pack(_MASS_FORMAT, self.proof_mass_g)


@dataclass(frozen=True)
class LoadCellConfirmCommand(_TagOnlyCommand):
    """``_LDA_``: the operator has done what the current prompt asked."""

    TAG: ClassVar[bytes] = b"_LDA_"


@dataclass(frozen=True)
class LoadCellAbortCommand(_TagOnlyCommand):
    """``_LDX_``: abandon the calibration; nothing is saved."""

    TAG: ClassVar[bytes] = b"_LDX_"


@dataclass(frozen=True)
class _SignCommand:
    """A command flipping one channel's sign, saved on the node."""

    TAG: ClassVar[bytes]

    negated: bool

    def to_bytes(self) -> bytes:
        """Serializes to the 5-byte CAN payload.

        Returns:
            The tag followed by 1 if the channel is negated, else 0.
        """
        return self.TAG + bytes([int(self.negated)])


@dataclass(frozen=True)
class LoadCellLiftSignCommand(_SignCommand):
    """``_LN_``: negate the lift channel, or not.

    Attributes:
        negated: Whether lift is reported with its sign flipped.
    """

    TAG: ClassVar[bytes] = b"_LN_"


@dataclass(frozen=True)
class LoadCellDragSignCommand(_SignCommand):
    """``_DN_``: negate the drag channel, or not.

    Attributes:
        negated: Whether drag is reported with its sign flipped.
    """

    TAG: ClassVar[bytes] = b"_DN_"


@dataclass(frozen=True)
class LoadCellParametersCommand(_TagOnlyCommand):
    """``_PARAM_``: dump the saved settings as ``key=value`` text."""

    TAG: ClassVar[bytes] = b"_PARAM_"


@dataclass(frozen=True)
class LoadCellNodeAddressCommand:
    """``_CANID_``: save a new node address; the node then reboots.

    Attributes:
        address: The new node address (0..254).
    """

    TAG: ClassVar[bytes] = b"_CANID_"

    address: int

    def __post_init__(self) -> None:
        """Refuses an address the node would refuse.

        Raises:
            ValueError: If the address is not one byte, or is the
                broadcast address 0xFF.
        """
        if not 0 <= self.address < BROADCAST_ADDRESS:
            raise ValueError(
                "address must be in 0..254 (0xFF is broadcast), got"
                f" {self.address}."
            )

    def to_bytes(self) -> bytes:
        """Serializes to the 8-byte CAN payload.

        Returns:
            The tag followed by the address byte.
        """
        return self.TAG + bytes([self.address])


@dataclass(frozen=True)
class LoadCellBitrateCommand:
    """``_CAN_``: save a new bus bitrate; the node then reboots onto it.

    Attributes:
        bitrate: 125k, 250k, 500k or 1M; the node supports no other.
    """

    TAG: ClassVar[bytes] = b"_CAN_"

    bitrate: CanBitrate

    def __post_init__(self) -> None:
        """Refuses a bitrate the node lacks.

        Raises:
            ValueError: If the bitrate is not 125k, 250k, 500k or 1M.
        """
        if self.bitrate not in _BITRATE_CODES:
            raise ValueError(
                "bitrate must be 125K, 250K, 500K or 1M for the load cell,"
                f" got {self.bitrate.value}."
            )

    def to_bytes(self) -> bytes:
        """Serializes to the 6-byte CAN payload.

        Returns:
            The tag followed by the rate's code, 0 (125k) to 3 (1M).
        """
        return self.TAG + bytes([_BITRATE_CODES[self.bitrate]])


class LoadCellReply(Enum):
    """The reply codes: tare's ``Ack``/``Nack``, the others' ``_OK_``/``_E#_``.

    ``_E1_`` is a general error (wrong moment, wrong length, a failed save),
    ``_E2_`` a value the node refuses. Whether a code is a fault is the
    caller's decision, not the protocol's.
    """

    ACK = b"Ack"
    NACK = b"Nack"
    OK = b"_OK_"
    E1 = b"_E1_"
    E2 = b"_E2_"


def decode_reply(data: bytes) -> LoadCellReply:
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
        return LoadCellReply(bytes(data))
    except ValueError:
        raise ValueError(f"Unknown load cell reply {bytes(data)!r}.") from None


class CalibrationStage(IntEnum):
    """The guided calibration's stages, as pushed in ``_CAL_`` frames.

    The node runs the stages in this order, stopping at each prompt until
    ``_LDA_`` (or ``_LDX_``) arrives; any stage may end in ``ERROR``.
    """

    TARE_LIFT = 0x00
    PROMPT_LIFT = 0x01
    SAMPLE_LIFT = 0x02
    PROMPT_UNLOAD_DRAG = 0x03
    TARE_DRAG = 0x04
    PROMPT_DRAG = 0x05
    SAMPLE_DRAG = 0x06
    COMPUTE = 0x07
    SAVE = 0x08
    DONE = 0x09
    ERROR = 0xFE

    @property
    def waits_for_operator(self) -> bool:
        """Whether the node waits here for ``_LDA_`` or ``_LDX_``."""
        return self in _PROMPT_STAGES

    @property
    def is_terminal(self) -> bool:
        """Whether the sequence has ended, saved or not."""
        return self in _TERMINAL_STAGES


_PROMPT_STAGES = frozenset(
    {
        CalibrationStage.PROMPT_LIFT,
        CalibrationStage.PROMPT_UNLOAD_DRAG,
        CalibrationStage.PROMPT_DRAG,
    }
)
_TERMINAL_STAGES = frozenset({CalibrationStage.DONE, CalibrationStage.ERROR})


class CalibrationError(IntEnum):
    """Why a calibration ended in ``ERROR``; nothing new is saved."""

    SAMPLE_TIMEOUT = 0x00
    INVALID_MASS = 0x01
    SINGULAR_MATRIX = 0x02
    NV_SAVE_FAILED = 0x03
    ABORTED_BY_HOST = 0x04
    STAGE_TIMEOUT = 0x05


CALIBRATION_STAGE_TEXT: dict[CalibrationStage, str] = {
    CalibrationStage.TARE_LIFT: "Taring both channels for the lift axis...",
    CalibrationStage.PROMPT_LIFT: (
        "Hang the proof mass on the LIFT pulley, then confirm."
    ),
    CalibrationStage.SAMPLE_LIFT: "Sampling the lift axis...",
    CalibrationStage.PROMPT_UNLOAD_DRAG: (
        "Remove the mass from the LIFT pulley, then confirm."
    ),
    CalibrationStage.TARE_DRAG: "Re-taring both channels for the drag axis...",
    CalibrationStage.PROMPT_DRAG: (
        "Hang the proof mass on the DRAG pulley, then confirm."
    ),
    CalibrationStage.SAMPLE_DRAG: "Sampling the drag axis...",
    CalibrationStage.COMPUTE: "Inverting the interaction matrix...",
    CalibrationStage.SAVE: "Saving to non-volatile memory...",
    CalibrationStage.DONE: "Calibration complete -- S^-1 is live.",
    CalibrationStage.ERROR: "Calibration failed.",
}
"""What to tell the operator at each stage.

Word for word the hydrofoil ``can_ui``'s (``LOADCELL_CAL_STAGE_TEXT``),
kept beside the stages as there: the wording belongs to the procedure, and
a tool that worded a prompt differently would be telling the operator to
do something subtly different at the same physical step."""


CALIBRATION_ERROR_TEXT: dict[CalibrationError, str] = {
    CalibrationError.SAMPLE_TIMEOUT: (
        "ADC sample timed out during a tare or sample burst."
    ),
    CalibrationError.INVALID_MASS: "The node rejected the proof mass value.",
    CalibrationError.SINGULAR_MATRIX: (
        "Interaction matrix is singular -- a cell barely responded to "
        "loading. Check that both cells are wired and that the mass "
        "actually hung on the pulley."
    ),
    CalibrationError.NV_SAVE_FAILED: (
        "Saving to non-volatile memory failed; the stored calibration "
        "may be in an undefined state."
    ),
    CalibrationError.ABORTED_BY_HOST: "Aborted. Nothing was written.",
    CalibrationError.STAGE_TIMEOUT: (
        "Timed out waiting for confirmation; the sequence was abandoned."
    ),
}
"""What to tell the operator for each failure, word for word the hydrofoil
``can_ui``'s (``LOADCELL_CAL_ERROR_TEXT``)."""


def decode_calibration_status(
    data: bytes,
) -> tuple[CalibrationStage, CalibrationError | None] | None:
    """Decodes a ``_CAL_`` push from the reply ID.

    Args:
        data: A received CAN payload.

    Returns:
        ``(stage, reason)``, the reason set for ``ERROR`` only, or None if
        the frame is not a ``_CAL_`` push.

    Raises:
        ValueError: If a ``_CAL_`` push has an unknown stage or reason, or
            the wrong length for its stage.
    """
    data = bytes(data)
    if not data.startswith(CALIBRATION_TAG):
        return None
    body = data[len(CALIBRATION_TAG) :]
    if not body:
        raise ValueError(f"A _CAL_ push must carry a stage, got {data!r}.")
    try:
        stage = CalibrationStage(body[0])
    except ValueError:
        raise ValueError(f"Unknown _CAL_ stage in {data!r}.") from None
    expected = 2 if stage is CalibrationStage.ERROR else 1
    if len(body) != expected:
        raise ValueError(
            f"A _CAL_ {stage.name} push must carry {expected} byte(s) after"
            f" the tag, got {data!r}."
        )
    if stage is not CalibrationStage.ERROR:
        return stage, None
    try:
        return stage, CalibrationError(body[1])
    except ValueError:
        raise ValueError(f"Unknown _CAL_ error reason in {data!r}.") from None


class ParameterDumpAssembler:
    """Reassembles a ``_PARAM_`` dump from its 8-byte reply frames.

    The node answers ``_PARAM_`` with one text, ``_P_BEG_``, then one
    ``key=value`` line per setting, each ending in CR LF, then ``_P_END``,
    sent as consecutive frames of up to 8 bytes. Frames before a dump
    begins are ignored, and a new ``_P_BEG_`` restarts the dump.

    The node never resends a frame that lost arbitration, so a dump can
    arrive with frames missing, gluing lines together. A line left without
    ``=`` is skipped rather than raised on: a dump that is missing any of
    :data:`PARAMETER_KEYS` is incomplete, and the caller asks again.
    """

    def __init__(self) -> None:
        """Starts with no dump in progress."""
        self._text: bytearray | None = None

    def add(self, frame: bytes) -> dict[str, str] | None:
        """Takes the next reply frame.

        Args:
            frame: A received CAN payload from the reply ID.

        Returns:
            The parameters, keys to their text values, once the frame that
            ends the dump arrives; otherwise None.
        """
        frame = bytes(frame)
        if frame.startswith(PARAMETERS_BEGIN):
            self._text = bytearray()
        if self._text is None:
            return None
        self._text += frame
        if not self._text.endswith(PARAMETERS_END):
            return None
        text = bytes(self._text[len(PARAMETERS_BEGIN) : -len(PARAMETERS_END)])
        self._text = None
        lines = text.decode("ascii", errors="replace").split("\r\n")
        return dict(line.split("=", 1) for line in lines if "=" in line)
