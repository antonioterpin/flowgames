"""A fake multielementwing Teensy for ActuatorMultiElementWing tests.

The driver talks to the setup through the Teensy's data port: it writes
command frames and reads ACKs and telemetry (``protocol.py``). This stands
in for that port, so the driver can be built and driven with no hardware, no
USB device and no real time passing.

The fake answers each command like the Teensy firmware: the same checks in
the same order, the same status codes and details, and the same effect on
the target and on the telemetry's ``last_*`` fields.

Three things differ on purpose:

- **Time is driven by the test.** Telemetry is sent only by :meth:`tick`,
  one control tick per call, and the watchdog counts ticks. A blocking
  ``MOVE_TO`` or ``TARE`` lasts a configured number of ticks, during which
  no telemetry is sent and further commands wait, as on the real Teensy.
- **The kinematics are linear.** The firmware limits each step by the norm
  of the servo-angle change through its nonlinear coordinate map; the fake
  uses ``deg_per_coord`` degrees per unit of every coordinate and the same
  Euclidean norm. Feasibility is a predicate the test chooses.
- **``PING`` and ``CHECK_TARGET`` leave ``last_*`` alone.** Only commands
  that change the target update ``last_cmd_seq``, ``last_status`` and
  ``last_detail`` in the telemetry.

Faults are injected with :meth:`drop` (frames lost on USB),
:meth:`block_next_step` (``PATH_BLOCKED``), ``adc_error``, ``infeasible``,
:meth:`inject` (raw bytes on the wire) and :meth:`fail_reads` (port
errors).
"""

from __future__ import annotations

import math
import struct
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pytest
import serial

from flowgames.actuation.hw.multielementwing.protocol import (
    DETAIL_NONE,
    MAX_PERIOD_US,
    MAX_STEP_DEG,
    MAX_TARE_SAMPLES,
    MIN_PERIOD_US,
    N_COORDS,
    N_FORCES,
    PROTOCOL_VERSION,
    Flag,
    Frame,
    FrameParser,
    MsgType,
    Status,
    encode_frame,
)

# The firmware's defaults, reported in HELLO_ACK.
DEFAULT_PERIOD_US = 20_000
DEFAULT_MAX_STEP_DEG = 3.0
DEFAULT_WATCHDOG_MS = 500
# Payload sizes per command, as checked by the firmware.
_COORDS_BYTES = 4 * N_COORDS
_START_STREAM_BYTES = 12
_MOVE_TO_BYTES = _COORDS_BYTES + 6
_TARE_BYTES = 2
# Below this servo-angle distance the pose counts as reached.
_REACHED_DEG = 1e-6


@dataclass
class _Drop:
    """Lose the next ``count`` frames of one type (one command's ACKs)."""

    msg_type: int
    cmd_type: int | None
    count: int


@dataclass
class _Blocking:
    """A ``MOVE_TO`` or ``TARE`` in progress; ``ticks`` None never ends."""

    cmd_type: int
    seq: int
    ticks: int | None
    goal: list[float] | None = None


class FakeTeensy:
    """Stateful stand-in for the Teensy's data port.

    Implements the part of ``serial.Serial`` the driver uses
    (``in_waiting``, ``read``, ``write``, ``close``, ``is_open``) and is
    safe to use from the driver's RX thread and the test thread at once.

    Attributes:
        applied: Applied pose, 12 normalized coordinates.
        target: Target the tick moves toward.
        streaming: Whether the control tick runs.
        tared: Whether a ``TARE`` succeeded.
        forces: Forces sent in each telemetry frame (``L1 D1 ... D4``).
        adc_error: Make every tick an ADC error (NaN forces).
        infeasible: Predicate marking a target ``INFEASIBLE_TARGET``.
        move_to_ticks: Ticks a ``MOVE_TO`` blocks; None never answers.
        tare_ticks: Ticks a ``TARE`` blocks; None never answers.
        move_to_detail: ``detail`` of an OK ``MOVE_TO`` (1: no hysteresis
            compensation).
        move_to_status: Status a ``MOVE_TO`` ends with, e.g.
            ``MOTION_FAILED``; the setup still stands at the goal.
        deg_per_coord: Servo degrees per unit of each coordinate.
        version: Protocol version reported in ``HELLO_ACK``.
        n_coords: Coordinate count reported in ``HELLO_ACK``.
        n_forces: Force count reported in ``HELLO_ACK``.
        received: Every command frame written to the port, in order.
        port: Name the driver opened the port by (set by ``patch_teensy``).
        ticks: Control ticks run (the telemetry ``tick`` counter).
    """

    def __init__(
        self,
        *,
        initial_pose: Sequence[float] | None = None,
        infeasible: Callable[[Sequence[float]], bool] | None = None,
        move_to_ticks: int | None = 0,
        tare_ticks: int | None = 0,
        move_to_detail: int = DETAIL_NONE,
        move_to_status: Status = Status.OK,
        deg_per_coord: float = 30.0,
        version: int = PROTOCOL_VERSION,
        n_coords: int = N_COORDS,
        n_forces: int = N_FORCES,
        read_timeout_s: float = 0.005,
    ) -> None:
        """Build a fake Teensy that has just booted (not streaming).

        Args:
            initial_pose: Pose at boot; defaults to all zeros.
            infeasible: Predicate on a target's 12 coordinates; True makes
                it ``INFEASIBLE_TARGET``. Defaults to every target feasible.
            move_to_ticks: Ticks a ``MOVE_TO`` blocks before its ACK; 0
                answers at once, None never.
            tare_ticks: Ticks a ``TARE`` blocks before its ACK.
            move_to_detail: ``detail`` sent with an OK ``MOVE_TO``.
            move_to_status: Status a valid ``MOVE_TO`` ends with.
            deg_per_coord: Servo degrees per unit of each coordinate.
            version: Protocol version to report.
            n_coords: Coordinate count to report.
            n_forces: Force count to report.
            read_timeout_s: Real time an idle ``read`` waits, like the
                port timeout.
        """
        pose = [0.0] * N_COORDS if initial_pose is None else initial_pose
        self.applied = [float(v) for v in pose]
        self.target = list(self.applied)
        self.streaming = False
        self.tared = False
        self.forces = [0.0] * N_FORCES
        self.adc_error = False
        self.infeasible = infeasible
        self.move_to_ticks = move_to_ticks
        self.tare_ticks = tare_ticks
        self.move_to_detail = move_to_detail
        self.move_to_status = move_to_status
        self.deg_per_coord = deg_per_coord
        self.version = version
        self.n_coords = n_coords
        self.n_forces = n_forces
        self.received: list[Frame] = []
        self.port: str | None = None
        self.ticks = 0
        self._read_timeout_s = read_timeout_s
        self._open = True
        self._cond = threading.Condition()
        self._out = bytearray()
        self._parser = FrameParser()
        # Commands that arrived while a MOVE_TO or TARE blocks.
        self._pending: list[Frame] = []
        self._blocking: _Blocking | None = None
        self._drops: list[_Drop] = []
        self._block_next_step = False
        self._read_failures: list[tuple[Exception, int]] = []
        self._period_us = DEFAULT_PERIOD_US
        self._max_step_deg = DEFAULT_MAX_STEP_DEG
        self._watchdog_ms = DEFAULT_WATCHDOG_MS
        self._ticks_since_host = 0
        self._watchdog_tripped = False
        self._telemetry_seq = 0
        self._last_cmd_seq = 0
        self._last_status = Status.OK
        self._last_detail = DETAIL_NONE
        self._rejected = 0

    # ─── Serial port ────────────────────────────────────────────────────

    @property
    def is_open(self) -> bool:
        """Whether the port is open."""
        return self._open

    @property
    def in_waiting(self) -> int:
        """Number of reply bytes ready to read."""
        with self._cond:
            return len(self._out)

    def read(self, size: int = 1) -> bytes:
        """Return up to ``size`` reply bytes, waiting briefly if none.

        Args:
            size: Most bytes to return.

        Returns:
            The bytes, oldest first; empty if none arrived in time.

        Raises:
            serial.PortNotOpenError: If the port is closed.
            Exception: The error set by :meth:`fail_reads`, while it lasts.
        """
        with self._cond:
            self._check_open()
            if not self._out and not self._read_failures:
                self._cond.wait(self._read_timeout_s)
                self._check_open()
            if self._read_failures:
                error, count = self._read_failures[0]
                if count == 1:
                    self._read_failures.pop(0)
                else:
                    self._read_failures[0] = (error, count - 1)
                raise error
            data = bytes(self._out[:size])
            del self._out[:size]
            return data

    def write(self, data: bytes, /) -> int:
        """Receive command bytes and answer every complete frame.

        Args:
            data: Bytes from the host, in any chunking.

        Returns:
            The number of bytes written.

        Raises:
            serial.PortNotOpenError: If the port is closed.
        """
        with self._cond:
            self._check_open()
            for frame in self._parser.feed(bytes(data)):
                self.received.append(frame)
                self._pending.append(frame)
            self._run_pending()
            return len(data)

    def close(self) -> None:
        """Close the port; a waiting ``read`` raises."""
        with self._cond:
            self._open = False
            self._cond.notify_all()

    def reopen(self) -> None:
        """Open the port again, as a new driver does after ``close``.

        The Teensy keeps its pose, target and stream state; reply bytes
        nobody read are gone.
        """
        with self._cond:
            self._out.clear()
            self._parser = FrameParser()
            self._open = True

    def _check_open(self) -> None:
        if not self._open:
            raise serial.PortNotOpenError()

    # ─── Test controls ──────────────────────────────────────────────────

    def tick(self, n: int = 1) -> None:
        """Run ``n`` control ticks, like the firmware's loop.

        A tick first advances a blocking ``MOVE_TO`` / ``TARE``. Otherwise,
        while streaming, it checks the watchdog, steps the pose toward the
        target and sends one telemetry frame.

        Args:
            n: Number of ticks.
        """
        with self._cond:
            for _ in range(n):
                self._tick()

    def drop(
        self, msg_type: int, count: int = 1, cmd_type: int | None = None
    ) -> None:
        """Lose the next ``count`` outgoing frames of ``msg_type``.

        The firmware still acts as if it sent them: only the host never
        sees them.

        Args:
            msg_type: ``MsgType.ACK``, ``MsgType.TELEMETRY`` or
                ``MsgType.HELLO_ACK``.
            count: Frames to lose.
            cmd_type: For ACKs, only those answering this command type.
        """
        with self._cond:
            self._drops.append(_Drop(msg_type, cmd_type, count))

    def inject(self, raw: bytes) -> None:
        """Put raw bytes on the wire to the host, e.g. garbage or bad frames.

        Args:
            raw: Bytes the host reads next, after any pending replies.
        """
        with self._cond:
            self._out += raw
            self._cond.notify_all()

    @property
    def failing_reads(self) -> int:
        """Reads still set to fail by :meth:`fail_reads`."""
        with self._cond:
            return sum(count for _, count in self._read_failures)

    def fail_reads(self, error: Exception, count: int = 1) -> None:
        """Make the next ``count`` reads raise ``error``.

        Args:
            error: Exception each failing read raises.
            count: Reads that fail before reading works again.
        """
        with self._cond:
            self._read_failures.append((error, count))
            self._cond.notify_all()

    def block_next_step(self) -> None:
        """Make the next tick's step infeasible (``PATH_BLOCKED``)."""
        with self._cond:
            self._block_next_step = True

    # ─── Firmware ───────────────────────────────────────────────────────

    def _send(
        self, msg_type: int, seq: int, payload: bytes, cmd_type: int | None
    ) -> None:
        for rule in self._drops:
            if rule.msg_type == msg_type and rule.cmd_type in (None, cmd_type):
                rule.count -= 1
                if rule.count == 0:
                    self._drops.remove(rule)
                return
        self._out += encode_frame(msg_type, seq, payload)
        self._cond.notify_all()

    def _ack(
        self, cmd_type: int, seq: int, status: Status, detail: int
    ) -> None:
        payload = struct.pack("<BBHBB", cmd_type, status, seq, detail, 0)
        self._send(MsgType.ACK, seq, payload, cmd_type)
        # Questions and keepalives do not show up in the telemetry.
        if cmd_type in (MsgType.CHECK_TARGET, MsgType.PING):
            return
        self._last_cmd_seq = seq
        self._last_status = status
        self._last_detail = detail
        if status != Status.OK:
            self._rejected = (self._rejected + 1) & 0xFFFF

    def _run_pending(self) -> None:
        while self._pending and self._blocking is None:
            self._handle(self._pending.pop(0))

    def _handle(self, frame: Frame) -> None:
        self._ticks_since_host = 0
        self._watchdog_tripped = False
        msg_type, seq, payload = frame.msg_type, frame.seq, frame.payload
        if msg_type == MsgType.HELLO:
            self.target = list(self.applied)
            hello_ack = struct.pack(
                "<HBBI",
                self.version,
                self.n_coords,
                self.n_forces,
                DEFAULT_PERIOD_US,
            )
            self._send(MsgType.HELLO_ACK, seq, hello_ack, None)
        elif msg_type == MsgType.START_STREAM:
            self._start_stream(seq, payload)
        elif msg_type == MsgType.STOP_STREAM:
            self.streaming = False
            self.target = list(self.applied)
            self._ack(msg_type, seq, Status.OK, DETAIL_NONE)
        elif msg_type in (MsgType.SET_TARGET, MsgType.CHECK_TARGET):
            self._set_target(msg_type, seq, payload)
        elif msg_type == MsgType.MOVE_TO:
            self._move_to(seq, payload)
        elif msg_type == MsgType.HOLD:
            self.target = list(self.applied)
            self._ack(msg_type, seq, Status.OK, DETAIL_NONE)
        elif msg_type == MsgType.TARE:
            self._tare(seq, payload)
        elif msg_type == MsgType.PING:
            self._ack(msg_type, seq, Status.OK, DETAIL_NONE)
        else:
            self._ack(msg_type, seq, Status.UNKNOWN_COMMAND, DETAIL_NONE)

    def _start_stream(self, seq: int, payload: bytes) -> None:
        cmd = MsgType.START_STREAM
        if len(payload) != _START_STREAM_BYTES:
            self._ack(cmd, seq, Status.BAD_LENGTH, DETAIL_NONE)
            return
        period_us, max_step, watchdog_ms = struct.unpack("<IfI", payload)
        if not MIN_PERIOD_US <= period_us <= MAX_PERIOD_US:
            self._ack(cmd, seq, Status.BAD_ARGUMENT, 0)
            return
        if not _valid_step(max_step):
            self._ack(cmd, seq, Status.BAD_ARGUMENT, 1)
            return
        self._period_us = period_us
        self._max_step_deg = max_step
        self._watchdog_ms = watchdog_ms
        self.streaming = True
        self._ack(cmd, seq, Status.OK, DETAIL_NONE)

    def _validate(self, coords: Sequence[float]) -> tuple[Status, int]:
        for i, value in enumerate(coords):
            if not math.isfinite(value):
                return Status.NOT_FINITE, i
            if not 0.0 <= value <= 1.0:
                return Status.OUT_OF_RANGE, i
        if self.infeasible is not None and self.infeasible(coords):
            return Status.INFEASIBLE_TARGET, 0
        return Status.OK, DETAIL_NONE

    def _set_target(self, cmd: int, seq: int, payload: bytes) -> None:
        if len(payload) != _COORDS_BYTES:
            self._ack(cmd, seq, Status.BAD_LENGTH, DETAIL_NONE)
            return
        coords = list(struct.unpack(f"<{N_COORDS}f", payload))
        status, detail = self._validate(coords)
        if cmd == MsgType.CHECK_TARGET or status != Status.OK:
            self._ack(cmd, seq, status, detail)
            return
        if not self.streaming:
            self._ack(cmd, seq, Status.WRONG_STATE, DETAIL_NONE)
            return
        self.target = coords
        self._ack(cmd, seq, Status.OK, DETAIL_NONE)

    def _move_to(self, seq: int, payload: bytes) -> None:
        cmd = MsgType.MOVE_TO
        if len(payload) != _MOVE_TO_BYTES:
            self._ack(cmd, seq, Status.BAD_LENGTH, DETAIL_NONE)
            return
        goal = list(struct.unpack_from(f"<{N_COORDS}f", payload))
        (max_step,) = struct.unpack_from("<f", payload, _COORDS_BYTES)
        if not _valid_step(max_step):
            self._ack(cmd, seq, Status.BAD_ARGUMENT, 1)
            return
        status, detail = self._validate(goal)
        if status != Status.OK:
            self._ack(cmd, seq, status, detail)
            return
        self._block(_Blocking(cmd, seq, self.move_to_ticks, goal))

    def _tare(self, seq: int, payload: bytes) -> None:
        cmd = MsgType.TARE
        if len(payload) != _TARE_BYTES:
            self._ack(cmd, seq, Status.BAD_LENGTH, DETAIL_NONE)
            return
        (n,) = struct.unpack("<H", payload)
        if not 1 <= n <= MAX_TARE_SAMPLES:
            self._ack(cmd, seq, Status.BAD_ARGUMENT, 0)
            return
        self._block(_Blocking(cmd, seq, self.tare_ticks))

    def _block(self, blocking: _Blocking) -> None:
        self._blocking = blocking
        if blocking.ticks == 0:
            self._finish_blocking()

    def _finish_blocking(self) -> None:
        blocking = self._blocking
        assert blocking is not None, "No MOVE_TO or TARE is in progress"
        self._blocking = None
        status = Status.OK
        detail = DETAIL_NONE
        if blocking.goal is not None:
            self.applied = list(blocking.goal)
            self.target = list(blocking.goal)
            status = self.move_to_status
            if status == Status.OK:
                detail = self.move_to_detail
        else:
            self.tared = True
        # The firmware restarts the watchdog timer before this ACK.
        self._ticks_since_host = 0
        self._ack(blocking.cmd_type, blocking.seq, status, detail)
        self._run_pending()

    def _tick(self) -> None:
        blocking = self._blocking
        if blocking is not None:
            if blocking.ticks is not None:
                blocking.ticks -= 1
                if blocking.ticks <= 0:
                    self._finish_blocking()
            return
        if not self.streaming:
            return
        self._ticks_since_host += 1
        silent_us = self._ticks_since_host * self._period_us
        if (
            self._watchdog_ms > 0
            and not self._watchdog_tripped
            and silent_us > self._watchdog_ms * 1000
        ):
            self._watchdog_tripped = True
            self.target = list(self.applied)

        flags = Flag.STREAMING
        if self._step_toward_target():
            flags |= Flag.PATH_BLOCKED
        if self._distance_deg() > _REACHED_DEG:
            flags |= Flag.MOVING
        forces = self.forces
        if self.adc_error:
            flags |= Flag.ADC_ERROR
            forces = [math.nan] * N_FORCES
        if self._watchdog_tripped:
            flags |= Flag.WATCHDOG
        if self.tared:
            flags |= Flag.TARED
        payload = struct.pack(
            f"<IIHHBBH{N_COORDS}f{N_COORDS}f{N_FORCES}f",
            (self.ticks * self._period_us) & 0xFFFFFFFF,
            self.ticks,
            flags,
            self._last_cmd_seq,
            self._last_status,
            self._last_detail,
            self._rejected,
            *self.applied,
            *self.target,
            *forces,
        )
        self._send(MsgType.TELEMETRY, self._telemetry_seq, payload, None)
        self._telemetry_seq = (self._telemetry_seq + 1) & 0xFFFF
        self.ticks += 1

    def _distance_deg(self) -> float:
        return self.deg_per_coord * math.dist(self.applied, self.target)

    def _step_toward_target(self) -> bool:
        distance = self._distance_deg()
        if distance <= _REACHED_DEG:
            return False
        if self._block_next_step:
            self._block_next_step = False
            self.target = list(self.applied)
            self._last_status = Status.INFEASIBLE_PATH
            self._last_detail = 0
            return True
        frac = min(1.0, self._max_step_deg / distance)
        self.applied = [
            a + frac * (t - a) for a, t in zip(self.applied, self.target)
        ]
        return False


def _valid_step(max_step_deg: float) -> bool:
    return math.isfinite(max_step_deg) and 0.0 < max_step_deg <= MAX_STEP_DEG


def patch_teensy(
    monkeypatch: pytest.MonkeyPatch, fake: FakeTeensy
) -> FakeTeensy:
    """Point the multielementwing driver's port opening at ``fake``.

    The driver opens its data port through ``_open_port``; replacing it
    hands every new driver this fake as its port, opened again if a driver
    closed it. The name the driver asked for is kept in ``fake.port``.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        fake: The fake Teensy every opened port returns.

    Returns:
        The fake, for the test to drive and assert against.
    """

    def _open(port: str) -> FakeTeensy:
        fake.port = port
        if not fake.is_open:
            fake.reopen()
        return fake

    monkeypatch.setattr(
        "flowgames.actuation.hw.multielementwing.actuator._open_port", _open
    )
    return fake
