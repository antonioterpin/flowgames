"""Serial protocol between the multielementwing actuator and its Teensy.

Defines the frame format, the message types and the payload layouts, as
well as functions to build frames and to decode them, so that the
actuator speaks the same protocol as the Teensy firmware.

Frame layout (all multi-byte fields little-endian)::

    | 0xA5 | 0x5A | type u8 | seq u16 | len u16 | payload[len] | crc u16 |

The CRC is CRC-16/CCITT-FALSE over the bytes from ``type`` to the end of
the payload. The Teensy uses this protocol on its second USB CDC port
(USB type "Dual Serial"); the first port carries debug text. The Teensy
reports its protocol version in ``HELLO_ACK``; this module speaks version
``PROTOCOL_VERSION``, which must match the Teensy's firmware version.

This module builds and parses bytes and never touches a port.
"""

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag

SYNC = b"\xa5\x5a"
# Reported in HELLO_ACK; the host refuses to talk to any other version.
PROTOCOL_VERSION = 1
# Normalized coordinates: [x, y, t] for each of the 4 elements.
N_COORDS = 12
# Corrected forces: L1 D1 L2 D2 L3 D3 L4 D4.
N_FORCES = 8
# Largest payload the firmware accepts; telemetry (144 bytes) is the largest.
MAX_PAYLOAD = 256
# ``detail`` value meaning "no specific coordinate or servo".
DETAIL_NONE = 0xFF

# Argument limits enforced by the firmware (rl_server.cpp). The host checks
# them early for a clear error; the firmware stays the authority.
MIN_PERIOD_US = 12_000  # one ADC capture (~10 ms) must fit in a tick
MAX_PERIOD_US = 1_000_000
MAX_STEP_DEG = 30.0  # servo-angle norm per tick or interpolation step
MAX_TARE_SAMPLES = 5000

# type u8 | seq u16 | len u16, right after the sync bytes.
_HEADER = struct.Struct("<BHH")
# Sync bytes + header: the payload starts at this offset in a frame.
_PAYLOAD_OFFSET = len(SYNC) + _HEADER.size


class MsgType(IntEnum):
    """Message types: host -> Teensy commands and Teensy -> host replies."""

    HELLO = 0x01
    START_STREAM = 0x02
    STOP_STREAM = 0x03
    SET_TARGET = 0x04
    CHECK_TARGET = 0x05
    MOVE_TO = 0x06
    HOLD = 0x07
    TARE = 0x08
    PING = 0x09
    HELLO_ACK = 0x81
    ACK = 0x82
    TELEMETRY = 0x83


class Status(IntEnum):
    """Command status in ``ACK.status`` and ``TELEMETRY.last_status``."""

    OK = 0
    BAD_LENGTH = 1
    NOT_FINITE = 2
    OUT_OF_RANGE = 3
    INFEASIBLE_TARGET = 4
    INFEASIBLE_PATH = 5
    WRONG_STATE = 6
    ADC_ERROR = 7
    MOTION_FAILED = 8
    UNKNOWN_COMMAND = 9
    BAD_ARGUMENT = 10


class Flag(IntFlag):
    """Telemetry flag bits."""

    # Control tick and ADC capture are running.
    STREAMING = 1 << 0
    # The applied pose has not reached the target yet.
    MOVING = 1 << 1
    # This tick's step was infeasible; the target was dropped to the pose.
    PATH_BLOCKED = 1 << 2
    # This tick's ADC capture timed out; the forces are NaN.
    ADC_ERROR = 1 << 3
    # The host went silent; the target was frozen at the applied pose.
    WATCHDOG = 1 << 4
    # The load cells were zeroed since boot.
    TARED = 1 << 5


def crc16_ccitt_false(data: bytes | bytearray) -> int:
    """Compute CRC-16/CCITT-FALSE, bit for bit like the firmware's wing_crc16.

    Args:
        data: Bytes to checksum.

    Returns:
        The 16-bit CRC (poly 0x1021, init 0xFFFF, no reflection, no final
        XOR).
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def encode_frame(msg_type: int, seq: int, payload: bytes = b"") -> bytes:
    """Build one complete frame, like the firmware's wing_send_frame.

    Args:
        msg_type: Message type (a ``MsgType`` or any u8).
        seq: Sequence number (u16).
        payload: Payload bytes, at most ``MAX_PAYLOAD``.

    Returns:
        Sync bytes, header, payload and CRC, ready to write to the port.

    Raises:
        ValueError: If the payload is too long, or ``msg_type`` or ``seq``
            does not fit its field.
    """
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(
            f"payload is {len(payload)} bytes, the firmware accepts at most "
            f"{MAX_PAYLOAD}"
        )
    if not 0 <= msg_type <= 0xFF:
        raise ValueError(f"msg_type {msg_type} does not fit in a u8")
    if not 0 <= seq <= 0xFFFF:
        raise ValueError(f"seq {seq} does not fit in a u16")
    body = _HEADER.pack(msg_type, seq, len(payload)) + bytes(payload)
    return SYNC + body + struct.pack("<H", crc16_ccitt_false(body))


@dataclass(frozen=True)
class Frame:
    """One complete, CRC-valid frame.

    Attributes:
        msg_type: Message type byte; compare it with ``MsgType`` members.
        seq: Sequence number from the header.
        payload: Payload bytes.
    """

    msg_type: int
    seq: int
    payload: bytes


class FrameParser:
    """Incremental frame parser, mirroring the firmware's WingFrameParser.

    Feed it bytes as they arrive from the port, in chunks of any size; it
    returns every complete frame whose CRC checks out. Garbage, an
    oversized length or a bad CRC reset it to looking for the sync bytes.

    Attributes:
        crc_errors: Number of frames dropped because of a bad CRC.
        skipped_bytes: Bytes discarded while looking for the sync bytes.
        length_errors: Headers dropped because they announce more than
            ``MAX_PAYLOAD`` bytes.
    """

    def __init__(self) -> None:
        """Start looking for the sync bytes."""
        self.crc_errors = 0
        self.skipped_bytes = 0
        self.length_errors = 0
        # Bytes of the frame in progress; its length is the firmware's pos.
        self._buf = bytearray()
        self._payload_len = 0

    def feed(self, data: bytes) -> list[Frame]:
        """Consume a chunk of received bytes.

        Args:
            data: Bytes read from the port, in arrival order.

        Returns:
            The frames completed by this chunk, oldest first; empty if none.
        """
        frames = []
        for byte in data:
            frame = self._feed_byte(byte)
            if frame is not None:
                frames.append(frame)
        return frames

    def _feed_byte(self, byte: int) -> Frame | None:
        buf = self._buf
        if not buf:
            if byte == SYNC[0]:
                buf.append(byte)
            else:
                self.skipped_bytes += 1
            return None
        if len(buf) == 1:
            if byte == SYNC[1]:
                buf.append(byte)
            elif byte == SYNC[0]:
                # A repeated SYNC[0] may start the real frame: keep waiting
                # for SYNC[1]; only the earlier SYNC[0] is discarded.
                self.skipped_bytes += 1
            else:
                self.skipped_bytes += 2
                buf.clear()
            return None

        buf.append(byte)
        if len(buf) == _PAYLOAD_OFFSET:
            self._payload_len = _HEADER.unpack_from(buf, len(SYNC))[2]
            if self._payload_len > MAX_PAYLOAD:
                self.length_errors += 1
                buf.clear()
            return None
        if len(buf) < _PAYLOAD_OFFSET + self._payload_len + 2:
            return None

        # Header, payload and CRC are complete.
        msg_type, seq, length = _HEADER.unpack_from(buf, len(SYNC))
        payload = bytes(buf[_PAYLOAD_OFFSET : _PAYLOAD_OFFSET + length])
        received = struct.unpack_from("<H", buf, _PAYLOAD_OFFSET + length)[0]
        computed = crc16_ccitt_false(buf[len(SYNC) : _PAYLOAD_OFFSET + length])
        buf.clear()
        if received != computed:
            self.crc_errors += 1
            return None
        return Frame(msg_type, seq, payload)


# ─── Command payloads ───────────────────────────────────────────────────────


def _coords_payload(coords: Sequence[float]) -> bytes:
    """Pack 12 coordinates as little-endian f32 after checking them."""
    if len(coords) != N_COORDS:
        raise ValueError(f"expected {N_COORDS} coordinates, got {len(coords)}")
    for i, value in enumerate(coords):
        if not math.isfinite(value):
            raise ValueError(f"coordinate {i} is not finite: {value}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"coordinate {i} = {value} is outside [0, 1]")
    return struct.pack(f"<{N_COORDS}f", *coords)


def _check_step(max_step_deg: float) -> None:
    if not (math.isfinite(max_step_deg) and 0.0 < max_step_deg <= MAX_STEP_DEG):
        raise ValueError(
            f"max_step_deg must be in (0, {MAX_STEP_DEG}], got {max_step_deg}"
        )


def hello() -> bytes:
    """Build the HELLO payload (empty).

    Returns:
        The payload.
    """
    return b""


def start_stream(
    period_us: int, max_step_deg: float, watchdog_ms: int
) -> bytes:
    """Build the START_STREAM payload.

    Args:
        period_us: Control-tick period in microseconds.
        max_step_deg: Largest servo-angle step per tick, in degrees.
        watchdog_ms: Host silence after which the firmware freezes the
            target; 0 disables the watchdog.

    Returns:
        The 12-byte payload.

    Raises:
        ValueError: If an argument is outside the firmware's range.
    """
    if not MIN_PERIOD_US <= period_us <= MAX_PERIOD_US:
        raise ValueError(
            f"period_us must be in [{MIN_PERIOD_US}, {MAX_PERIOD_US}], "
            f"got {period_us}"
        )
    _check_step(max_step_deg)
    if not 0 <= watchdog_ms <= 0xFFFFFFFF:
        raise ValueError(f"watchdog_ms {watchdog_ms} does not fit in a u32")
    return struct.pack("<IfI", period_us, max_step_deg, watchdog_ms)


def stop_stream() -> bytes:
    """Build the STOP_STREAM payload (empty).

    Returns:
        The payload.
    """
    return b""


def set_target(coords: Sequence[float]) -> bytes:
    """Build the SET_TARGET payload.

    Args:
        coords: 12 normalized coordinates in [0, 1], ``x1 y1 t1 ... t4``.

    Returns:
        The 48-byte payload.

    Raises:
        ValueError: If there are not 12 coordinates, or one is not finite
            or outside [0, 1].
    """
    return _coords_payload(coords)


def check_target(coords: Sequence[float]) -> bytes:
    """Build the CHECK_TARGET payload (same layout as SET_TARGET).

    Args:
        coords: 12 normalized coordinates in [0, 1], ``x1 y1 t1 ... t4``.

    Returns:
        The 48-byte payload.

    Raises:
        ValueError: If there are not 12 coordinates, or one is not finite
            or outside [0, 1].
    """
    return _coords_payload(coords)


def move_to(
    coords: Sequence[float], max_step_deg: float, step_delay_ms: int
) -> bytes:
    """Build the MOVE_TO payload for a blocking, interpolated move.

    Args:
        coords: 12 normalized coordinates in [0, 1], ``x1 y1 t1 ... t4``.
        max_step_deg: Largest servo-angle step per interpolation step.
        step_delay_ms: Pause after each interpolation step.

    Returns:
        The 54-byte payload.

    Raises:
        ValueError: If a coordinate, the step or the delay is invalid.
    """
    payload = _coords_payload(coords)
    _check_step(max_step_deg)
    if not 0 <= step_delay_ms <= 0xFFFF:
        raise ValueError(f"step_delay_ms {step_delay_ms} does not fit in a u16")
    return payload + struct.pack("<fH", max_step_deg, step_delay_ms)


def hold() -> bytes:
    """Build the HOLD payload (empty).

    Returns:
        The payload.
    """
    return b""


def tare(num_samples: int) -> bytes:
    """Build the TARE payload. The flow must be off while the setup tares.

    Args:
        num_samples: Samples averaged per channel, 1 to ``MAX_TARE_SAMPLES``.

    Returns:
        The 2-byte payload.

    Raises:
        ValueError: If ``num_samples`` is outside its range.
    """
    if not 1 <= num_samples <= MAX_TARE_SAMPLES:
        raise ValueError(
            f"num_samples must be in [1, {MAX_TARE_SAMPLES}], got {num_samples}"
        )
    return struct.pack("<H", num_samples)


def ping() -> bytes:
    """Build the PING payload (empty).

    Returns:
        The payload.
    """
    return b""


# ─── Reply payloads ─────────────────────────────────────────────────────────

_HELLO_ACK = struct.Struct("<HBBI")
# The trailing reserved byte is always 0 and is not decoded.
_ACK = struct.Struct("<BBHBx")
# send_telemetry() in rl_server.cpp: t_us, tick, flags, last_cmd_seq,
# last_status, last_detail, rejected, applied[12], target[12], LD[8].
_TELEMETRY = struct.Struct(f"<IIHHBBH{N_COORDS}f{N_COORDS}f{N_FORCES}f")
TELEMETRY_SIZE = _TELEMETRY.size


def _check_size(name: str, payload: bytes, size: int) -> None:
    if len(payload) != size:
        raise ValueError(
            f"{name} payload must be {size} bytes, got {len(payload)}"
        )


@dataclass(frozen=True)
class HelloAck:
    """Reply to HELLO: what the firmware speaks.

    Attributes:
        version: Protocol version; must equal ``PROTOCOL_VERSION``.
        n_coords: Number of coordinates (12).
        n_forces: Number of forces (8).
        default_period_us: The firmware's default tick period.
    """

    version: int
    n_coords: int
    n_forces: int
    default_period_us: int

    @classmethod
    def from_payload(cls, payload: bytes) -> "HelloAck":
        """Decode a HELLO_ACK payload.

        Args:
            payload: The 8 payload bytes.

        Returns:
            The decoded reply.

        Raises:
            ValueError: If the payload is not 8 bytes long.
        """
        _check_size("HELLO_ACK", payload, _HELLO_ACK.size)
        return cls(*_HELLO_ACK.unpack(payload))


@dataclass(frozen=True)
class Ack:
    """Reply to every command except HELLO.

    Attributes:
        cmd_type: Type of the command this answers.
        status: Outcome of the command.
        cmd_seq: Sequence number of the command this answers.
        detail: Offending coordinate or servo index, or ``DETAIL_NONE``. For
            an OK ``MOVE_TO``, 1 means ``precision()`` was skipped near a PWM
            limit.
    """

    cmd_type: int
    status: Status
    cmd_seq: int
    detail: int

    @classmethod
    def from_payload(cls, payload: bytes) -> "Ack":
        """Decode an ACK payload.

        Args:
            payload: The 6 payload bytes.

        Returns:
            The decoded reply.

        Raises:
            ValueError: If the payload is not 6 bytes long or carries an
                unknown status code.
        """
        _check_size("ACK", payload, _ACK.size)
        cmd_type, status, cmd_seq, detail = _ACK.unpack(payload)
        return cls(cmd_type, Status(status), cmd_seq, detail)


@dataclass(frozen=True)
class Telemetry:
    """One control-tick sample from the setup.

    Attributes:
        t_us: Teensy ``micros()`` at the start of the tick (wraps at 2^32).
        tick: Tick counter since streaming first started.
        flags: State of this tick.
        last_cmd_seq: Sequence number of the last answered command.
        last_status: Status of the last answered command, or
            ``INFEASIBLE_PATH`` after a blocked step.
        last_detail: Detail of ``last_status``.
        rejected: Number of rejected commands since boot (wraps at 2^16).
        applied: Applied pose, 12 normalized coordinates.
        target: Commanded target, 12 normalized coordinates.
        forces: Corrected ``L1 D1 L2 D2 L3 D3 L4 D4``; NaN when
            ``Flag.ADC_ERROR`` is set.
    """

    t_us: int
    tick: int
    flags: Flag
    last_cmd_seq: int
    last_status: Status
    last_detail: int
    rejected: int
    applied: tuple[float, ...]
    target: tuple[float, ...]
    forces: tuple[float, ...]

    @classmethod
    def from_payload(cls, payload: bytes) -> "Telemetry":
        """Decode a TELEMETRY payload.

        Args:
            payload: The ``TELEMETRY_SIZE`` (144) payload bytes.

        Returns:
            The decoded sample.

        Raises:
            ValueError: If the payload has the wrong length or carries an
                unknown status code.
        """
        _check_size("TELEMETRY", payload, TELEMETRY_SIZE)
        values = _TELEMETRY.unpack(payload)
        t_us, tick, flags, seq, status, detail, rejected = values[:7]
        floats = values[7:]
        return cls(
            t_us=t_us,
            tick=tick,
            flags=Flag(flags),
            last_cmd_seq=seq,
            last_status=Status(status),
            last_detail=detail,
            rejected=rejected,
            applied=floats[:N_COORDS],
            target=floats[N_COORDS : 2 * N_COORDS],
            forces=floats[2 * N_COORDS :],
        )


def normalized_to_coord(v: float) -> float:
    """Map a FlowGames command in [-1, 1] to a firmware coordinate in [0, 1].

    Args:
        v: Normalized FlowGames command.

    Returns:
        The coordinate ``(v + 1) / 2``. Values outside [-1, 1] map outside
        [0, 1] and are then refused by the payload builders.
    """
    return (v + 1.0) / 2.0
