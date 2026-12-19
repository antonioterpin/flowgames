"""Actuator for the multielementwing setup over the Teensy's binary protocol.

Threading model
---------------
A daemon RX thread (:meth:`ActuatorMultiElementWing._rx_loop`) owns every
read from the data port. It feeds the bytes to a ``FrameParser``, keeps the
newest telemetry frame (with its arrival time) under its own lock, and
hands each ACK to the command that waits for it (matched by seq). The
forces of every telemetry frame go through the configured filter chain
there, so the filter runs at the telemetry rate. The command path only
writes frames and waits on a condition variable for its reply, so no two
threads ever read the port.

The RX thread also feeds the firmware watchdog: when no frame was written
for a quarter of ``watchdog_ms``, it sends a ``PING`` whose ACK nobody
waits for. It pauses while the Teensy is blocked in ``MOVE_TO`` or
``TARE``: the firmware cannot read then, and restarts its watchdog when it
is done.

The RX thread reads greedily, ``read(max(in_waiting, 4096))``: on macOS,
received bytes left waiting in the driver after a short read are lost when
the host writes.

Replies can still be lost on USB, so a command whose reply does not arrive
within ``reply_timeout_s`` is resent once, if resending it is harmless.
Only a second loss raises.
"""

import math
import re
import threading
import time
from collections.abc import Sequence
from typing import Protocol

import goggles as gg
import numpy as np
import serial

from flowgames.actuation.actuator import ActuationCommand, Actuator
from flowgames.logging import log_value, logging_state
from flowgames.usb import UsbSerialPort, group_by_device, list_usb_serial_ports

from ..config import ActuatorConfigMultiElementWing
from ..coordinates import coords_to_command
from ..feedback import FEEDBACK_NAMES, FEEDBACK_SIZE
from ..protocol import (
    N_COORDS,
    N_FORCES,
    PROTOCOL_VERSION,
    Ack,
    Flag,
    Frame,
    FrameParser,
    HelloAck,
    MsgType,
    Status,
    Telemetry,
    check_target,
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

__all__ = [
    "FEEDBACK_NAMES",
    "FEEDBACK_SIZE",
    "ActuatorMultiElementWing",
    "aoa_sine_pose",
    "coords_to_command",
]

# Port read timeout: the longest the RX thread blocks in one read, and so
# the shortest time close() waits for it.
_READ_TIMEOUT_S = 0.005
# Bytes asked for per read; far more than a frame, so every byte that has
# arrived is drained at once (see the module docstring).
_READ_CHUNK = 4096
# pyserial raises a bare SerialException with this text when select()
# reports the port readable but read() returns nothing. It happens on a
# live Teensy link on macOS and is not an error.
_EMPTY_READ_MESSAGE = "returned no data"
# Pause after a real read error, so a dead port does not pin a core.
_RX_ERROR_BACKOFF_S = 0.05
# Longest close() waits for the RX thread to leave its read.
_RX_JOIN_TIMEOUT_S = 1.0
# USB IDs of a Teensy built with USB Type "Dual Serial".
_TEENSY_VID = 0x16C0
_TEENSY_DUAL_SERIAL_PID = 0x048B
# USB interface number at the end of a pyserial location: "1-1:1.2" on
# Linux, "1-1:x.2" on Windows. macOS reports only "1-1".
_LOCATION_INTERFACE = re.compile(r":[^:.]*\.(\d+)$")

# First payload byte of the ACKs of MOVE_TO and TARE, the commands that change
# the pose or the zero the forces are measured at.
_RESTART_ACKS = (bytes([MsgType.MOVE_TO]), bytes([MsgType.TARE]))

# Statuses meaning "the firmware refused this target": a warning and a
# feedback flag, never an exception (the setup keeps its previous target).
_REFUSED_TARGET = frozenset(
    {
        Status.NOT_FINITE,
        Status.OUT_OF_RANGE,
        Status.INFEASIBLE_TARGET,
        Status.INFEASIBLE_PATH,
    }
)


class SerialPort(Protocol):
    """The part of ``serial.Serial`` the driver uses."""

    @property
    def in_waiting(self) -> int:
        """Number of bytes ready to read."""
        ...

    def read(self, size: int = 1) -> bytes:
        """Read up to ``size`` bytes, waiting at most the port timeout."""
        ...

    def write(self, data: bytes, /) -> int | None:
        """Write ``data`` to the port."""
        ...

    def close(self) -> None:
        """Close the port."""
        ...


def _open_port(port: str) -> SerialPort:
    """Open the Teensy's data port (tests replace this with a fake).

    Args:
        port: Device path, e.g. ``/dev/ttyACM1``.

    Returns:
        The open port. USB CDC ignores the baud rate.
    """
    return serial.Serial(port, timeout=_READ_TIMEOUT_S)


def _settle(seconds: float) -> None:
    """Wait while the setup comes to rest (tests replace this).

    Args:
        seconds: How long to wait.
    """
    time.sleep(seconds)


def aoa_sine_pose(
    start_pose: Sequence[float],
    elements: Sequence[int],
    center: float,
    amplitude: float,
    period_s: float,
    time_s: float,
) -> list[float]:
    """Pose of a sinusoidal angle-of-attack sweep at ``time_s``.

    The ``t`` (angle) coordinate of each chosen element follows
    ``center + amplitude * sin(2 pi time_s / period_s)``; every other
    coordinate stays at ``start_pose``. At ``time_s = 0`` this is the safe
    pose the sweep starts from: ``start_pose`` with ``t = center``.

    Args:
        start_pose: 12 coordinates in [0, 1], ``x1 y1 t1 ... t4``.
        elements: Elements to sweep, numbered 1 to 4.
        center: Mean ``t`` of the sweep.
        amplitude: Peak deviation of ``t`` from ``center``.
        period_s: Period of the sine in seconds.
        time_s: Time since the sweep started, in seconds.

    Returns:
        The 12 coordinates at ``time_s``.

    Raises:
        ValueError: If ``start_pose`` has not 12 coordinates, an element is
            not 1 to 4, the period is not positive, or ``center +-
            amplitude`` leaves [0, 1].
    """
    if len(start_pose) != N_COORDS:
        raise ValueError(
            f"start_pose needs {N_COORDS} coordinates, got {len(start_pose)}."
        )
    n_elements = N_COORDS // 3
    for element in elements:
        if not 1 <= element <= n_elements:
            raise ValueError(
                f"element {element} does not exist; elements are 1 to "
                f"{n_elements}."
            )
    if not period_s > 0:
        raise ValueError(f"period_s must be positive, got {period_s}.")
    if not 0.0 <= center - abs(amplitude) <= center + abs(amplitude) <= 1.0:
        raise ValueError(
            f"t = {center} +- {amplitude} leaves the coordinate range [0, 1]."
        )
    t = center + amplitude * math.sin(2.0 * math.pi * time_s / period_s)
    pose = list(start_pose)
    for element in elements:
        pose[3 * (element - 1) + 2] = t
    return pose


class ActuatorMultiElementWing(Actuator):
    """The multielementwing setup (12 servos, 8 load cells) as one actuator.

    Commands are absolute poses: 12 coordinates ``x1 y1 t1 ... t4``. The
    Teensy firmware checks every target and rate-limits the motion; this
    driver sends targets and reads telemetry.
    """

    hw: bool = True

    def __init__(self, config: ActuatorConfigMultiElementWing) -> None:
        """Connect to the Teensy and start its control tick.

        Sends ``HELLO`` and checks the reply, then ``START_STREAM``, then a
        blocking ``MOVE_TO`` to ``config.home_pose`` if one is set, then,
        if ``config.tare_on_start``, a wait of ``config.tare_settle_s`` and
        ``TARE``. Without a home pose nothing
        moves: ``HELLO`` resets the firmware's target to the current pose.

        Args:
            config: Configuration for the multielementwing.

        Raises:
            ConnectionError: If the firmware speaks another protocol
                version or reports other coordinate or force counts.
            TimeoutError: If a reply is lost twice, the home ``MOVE_TO`` is
                not answered within ``config.wait_timeout_s``, or ``TARE``
                is not answered within ``config.tare_timeout_s``.
            RuntimeError: If the firmware refuses ``START_STREAM``, the
                home pose or ``TARE``.
        """
        super().__init__(config)
        self.config: ActuatorConfigMultiElementWing = config
        self._reply_timeout_s = config.reply_timeout_s

        # _cond guards the reply bookkeeping; _tx_lock keeps seq order and
        # frame writes together when several threads send. It is reentrant
        # because the keepalive checks and sends under it.
        self._cond = threading.Condition()
        self._tx_lock = threading.RLock()
        self._seq = 0
        # Commands sent a second time because their reply was lost.
        self._resends = 0
        # Seqs of commands waiting for a reply, and the replies that came.
        # A reply nobody waits for (late, or a keepalive's) is dropped.
        self._awaiting: set[int] = set()
        self._replies: dict[int, Frame] = {}
        self._parser = FrameParser()
        self._rx_stop = threading.Event()
        self._closed = False
        # Set once START_STREAM succeeded: only then does close() hold the
        # setup and stop the stream.
        self._streaming = False
        # Time of the last frame written, for the keepalive (under _tx_lock).
        self._last_send = time.monotonic()
        self._keepalive_s = config.watchdog_ms / 4000.0
        # Newest telemetry, its filtered forces and its host arrival time
        # (time.monotonic()), and whether the last target was refused; all
        # read by get_feedback.
        self._fb_cond = threading.Condition()
        self._force_filter = gg.filters.create_concat_filter(
            config.filter_configs
        )
        self._telemetry: Telemetry | None = None
        self._forces = np.full(N_FORCES, np.nan)
        self._raw_log_errors = 0
        self._telemetry_at = 0.0
        self._target_refused = False
        self._last_ack: Ack | None = None
        # True while a MOVE_TO or TARE blocks the Teensy (no telemetry, no
        # reading); written under _tx_lock and _fb_cond. _busy_ended_at is
        # when it last cleared: the stale window restarts there.
        self._teensy_busy = False
        self._busy_ended_at = 0.0
        # Serializes the public commands. _commanded is the last target the
        # firmware accepted, None until the first telemetry is known.
        self._cmd_lock = threading.Lock()
        self._commanded: list[float] | None = None
        # Telemetry must have arrived after this time (time.monotonic()) to
        # re-read the commanded pose, e.g. after a failed MOVE_TO.
        self._resync_after = 0.0

        self._summary_logger.info(
            f"Opening multielementwing data port {config.port}."
        )
        self._port = _open_port(config.port)
        self._rx_thread = threading.Thread(
            target=self._rx_loop,
            name=f"multielementwing-rx-{config.name}",
            daemon=True,
        )
        self._rx_thread.start()
        try:
            self._connect()
        except BaseException:
            self.close()
            raise

    def _connect(self) -> None:
        """Run the HELLO / START_STREAM / MOVE_TO home / TARE handshake."""
        cfg = self.config
        reply = self._request(MsgType.HELLO, hello())
        if reply.msg_type != MsgType.HELLO_ACK:
            raise ConnectionError(
                f"HELLO was answered by type {reply.msg_type:#04x}, "
                "not HELLO_ACK."
            )
        info = HelloAck.from_payload(reply.payload)
        if info.version != PROTOCOL_VERSION:
            raise ConnectionError(
                f"Firmware speaks protocol version {info.version}, this "
                f"driver speaks {PROTOCOL_VERSION}."
            )
        if info.n_coords != N_COORDS:
            raise ConnectionError(
                f"Firmware reports {info.n_coords} coordinates, expected "
                f"{N_COORDS}."
            )
        if info.n_forces != N_FORCES:
            raise ConnectionError(
                f"Firmware reports {info.n_forces} forces, expected "
                f"{N_FORCES}."
            )
        self._summary_logger.info(
            f"Multielementwing firmware: protocol v{info.version}, "
            f"{info.n_coords} coordinates, {info.n_forces} forces."
        )

        self._require_ok(
            self._request(
                MsgType.START_STREAM,
                start_stream(cfg.period_us, cfg.max_step_deg, cfg.watchdog_ms),
            ),
            "START_STREAM",
        )
        self._streaming = True
        if cfg.home_pose is not None:
            home = list(cfg.home_pose)
            self._summary_logger.info(
                f"Moving the multielementwing home: {home}"
            )
            self._require_ok(
                self._request(
                    MsgType.MOVE_TO,
                    move_to(
                        home, cfg.move_to_step_deg, cfg.move_to_step_delay_ms
                    ),
                    timeout_s=cfg.wait_timeout_s,
                    blocking=True,
                ),
                "MOVE_TO home",
            )
            self._commanded = home
        if cfg.tare_on_start:
            if cfg.tare_settle_s > 0:
                self._summary_logger.info(
                    f"Waiting {cfg.tare_settle_s} s for the setup to settle "
                    "before the tare."
                )
                _settle(cfg.tare_settle_s)
            self._summary_logger.info(
                f"Taring the load cells ({cfg.tare_samples} samples); the "
                "flow must be off."
            )
            self._require_ok(
                self._request(
                    MsgType.TARE,
                    tare(cfg.tare_samples),
                    timeout_s=cfg.tare_timeout_s,
                    blocking=True,
                ),
                "TARE",
            )

    # ------------------------------------------------------------------ #
    # Link: send, wait for the reply, resend once
    # ------------------------------------------------------------------ #
    def _send(
        self,
        msg_type: MsgType,
        payload: bytes,
        *,
        await_reply: bool = True,
        blocking: bool = False,
    ) -> int:
        """Write one command frame with the next seq.

        The seq is registered as awaited before the write, so a reply that
        arrives at once is not dropped.

        Args:
            msg_type: Command type.
            payload: Command payload.
            await_reply: Register the seq, so ``_wait_reply`` can get the
                reply. False for the keepalive, whose ACK is dropped.
            blocking: The Teensy blocks while it executes this command; set
                ``teensy_busy`` before the write, so no keepalive follows.

        Returns:
            The seq the reply will echo.
        """
        with self._tx_lock:
            # 1..65535: the firmware reports seq 0 before any command.
            self._seq = self._seq % 0xFFFF + 1
            seq = self._seq
            if await_reply:
                with self._cond:
                    self._awaiting.add(seq)
            if blocking:
                with self._fb_cond:
                    self._teensy_busy = True
            self._port.write(encode_frame(msg_type, seq, payload))
            self._last_send = time.monotonic()
        return seq

    def _wait_reply(self, seq: int, timeout_s: float) -> Frame | None:
        """Wait for the reply to ``seq``; stop awaiting it either way.

        Args:
            seq: Seq returned by ``_send``.
            timeout_s: Longest time to wait.

        Returns:
            The reply frame, or None if it did not arrive in time.
        """
        deadline = time.monotonic() + timeout_s
        with self._cond:
            try:
                while seq not in self._replies:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                return self._replies.pop(seq)
            finally:
                self._awaiting.discard(seq)

    def _request(
        self,
        msg_type: MsgType,
        payload: bytes,
        *,
        timeout_s: float | None = None,
        blocking: bool = False,
    ) -> Frame:
        """Send a command and wait for its reply, resending once if lost.

        Args:
            msg_type: Command type.
            payload: Command payload.
            timeout_s: Wait per attempt; defaults to ``reply_timeout_s``.
            blocking: The Teensy blocks until the command is done
                (``MOVE_TO``, ``TARE``): no resend, which would run it a
                second time, and ``teensy_busy`` is set while waiting.

        Returns:
            The reply frame (``ACK`` or ``HELLO_ACK``).

        Raises:
            TimeoutError: If every attempt goes unanswered.
        """
        timeout = self._reply_timeout_s if timeout_s is None else timeout_s
        attempts = 1 if blocking else 2
        for attempt in range(1, attempts + 1):
            seq = self._send(msg_type, payload, blocking=blocking)
            try:
                reply = self._wait_reply(seq, timeout)
            finally:
                if blocking:
                    with self._tx_lock, self._fb_cond:
                        self._teensy_busy = False
                        self._busy_ended_at = time.monotonic()
            if reply is not None:
                return reply
            if attempt < attempts:
                with self._cond:
                    self._resends += 1
                self._episodic_logger.warning(
                    f"No reply to {msg_type.name} (seq {seq}) within "
                    f"{timeout} s; resending once."
                )
        raise TimeoutError(
            f"No reply to {msg_type.name} after {attempts} attempt(s) of "
            f"{timeout} s each."
        )

    @staticmethod
    def _require_ok(reply: Frame, what: str) -> Ack:
        """Decode an ACK and raise unless the command succeeded.

        Args:
            reply: Reply frame from ``_request``.
            what: Command name for the error message.

        Returns:
            The decoded ACK.

        Raises:
            RuntimeError: If the firmware refused the command.
        """
        ack = Ack.from_payload(reply.payload)
        if ack.status != Status.OK:
            raise RuntimeError(
                f"Firmware refused {what}: {ack.status.name} "
                f"(detail {ack.detail})."
            )
        return ack

    # ------------------------------------------------------------------ #
    # Background RX
    # ------------------------------------------------------------------ #
    def _rx_loop(self) -> None:
        """Read the port until ``close()``; dispatch every frame.

        Runs on a dedicated daemon thread. After each read it sends the
        keepalive if one is due. A zero-byte read is retried at once; any
        other serial error is logged (rate-limited) and followed by a short
        back-off.
        """
        consecutive_errors = 0
        while not self._rx_stop.is_set():
            try:
                data = self._port.read(max(self._port.in_waiting, _READ_CHUNK))
                for frame in self._parser.feed(data):
                    self._dispatch(frame)
                self._keepalive()
            except serial.SerialException as exc:
                if self._rx_stop.is_set():
                    return
                if _EMPTY_READ_MESSAGE in str(exc):
                    continue
                consecutive_errors += 1
                if consecutive_errors <= 3 or consecutive_errors % 200 == 0:
                    self._episodic_logger.warning(
                        f"Multielementwing RX error #{consecutive_errors}: "
                        f"{exc}"
                    )
                self._rx_stop.wait(_RX_ERROR_BACKOFF_S)
                continue
            consecutive_errors = 0

    def _keepalive(self) -> None:
        """Send a PING if nothing was written for a quarter watchdog.

        Checked and sent under ``_tx_lock``, so no PING can slip in right
        after a blocking command's frame.
        """
        with self._tx_lock:
            if self._teensy_busy:
                return
            if time.monotonic() - self._last_send >= self._keepalive_s:
                self._send(MsgType.PING, ping(), await_reply=False)

    def _dispatch(self, frame: Frame) -> None:
        """Filter and store telemetry, or hand on a reply to its command.

        A frame that does not decode, or has an unexpected type, is logged
        and skipped. Forces with an ADC error or a nonfinite value skip the
        filter chain, and the next valid sample continues its window. The
        ACK of a ``MOVE_TO`` or ``TARE`` resets the filter chain: the Teensy
        sends it before the first sample at the new pose or zero.

        Args:
            frame: A CRC-valid frame from the parser.
        """
        if frame.msg_type == MsgType.TELEMETRY:
            try:
                sample = Telemetry.from_payload(frame.payload)
            except ValueError as exc:
                self._episodic_logger.warning(
                    f"Skipping an undecodable TELEMETRY frame: {exc}"
                )
                return
            forces = np.array(sample.forces)
            valid = (
                Flag.ADC_ERROR not in sample.flags and np.isfinite(forces).all()
            )
            with self._fb_cond:
                self._telemetry = sample
                # A NaN in a window makes every output NaN until it leaves.
                self._forces = self._force_filter(forces) if valid else forces
                self._telemetry_at = time.monotonic()
                self._fb_cond.notify_all()
            if self.config.filter_configs:
                self._log_raw_forces(forces)
        elif frame.msg_type in (MsgType.ACK, MsgType.HELLO_ACK):
            if frame.msg_type == MsgType.ACK and frame.payload.startswith(
                _RESTART_ACKS
            ):
                with self._fb_cond:
                    self._force_filter.reset()
            with self._cond:
                if frame.seq in self._awaiting:
                    self._replies[frame.seq] = frame
                    self._cond.notify_all()
        else:
            self._episodic_logger.warning(
                f"Ignoring a frame of unexpected type {frame.msg_type:#04x}."
            )

    def _log_raw_forces(self, forces: np.ndarray) -> None:
        """Log the raw forces of one sample; a failure is rate-limited.

        A failing log call is caught, so the RX thread keeps reading.

        Args:
            forces: The 8 forces as they arrived.
        """
        # log_value needs the start time of an episode.
        if logging_state.episode_start_time is None:
            return
        try:
            log_value(
                forces,
                prefix=f"{self.config.name}/raw_forces",
                logger_type="episodic",
            )
        except Exception as exc:
            self._raw_log_errors += 1
            count = self._raw_log_errors
            if count <= 3 or count % 200 == 0:
                self._episodic_logger.warning(
                    f"Logging the raw forces failed (#{count}): {exc}"
                )

    def latest_telemetry(self) -> Telemetry | None:
        """Return the newest telemetry sample, without waiting.

        Returns:
            The newest decoded sample, or None before the first one.
        """
        with self._fb_cond:
            return self._telemetry

    # ------------------------------------------------------------------ #
    # Actuator interface
    # ------------------------------------------------------------------ #
    @property
    def target_refused(self) -> bool:
        """Whether the firmware refused the last target sent."""
        with self._fb_cond:
            return self._target_refused

    @property
    def resends(self) -> int:
        """How many commands were sent again because a reply was lost."""
        with self._cond:
            return self._resends

    @property
    def last_ack(self) -> Ack | None:
        """The ACK of the last ``SET_TARGET`` or ``MOVE_TO``, if any."""
        with self._fb_cond:
            return self._last_ack

    @property
    def teensy_busy(self) -> bool:
        """Whether a blocking ``MOVE_TO`` or ``TARE`` is in progress."""
        with self._fb_cond:
            return self._teensy_busy

    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Send a new target: the commanded pose with ``command`` applied.

        Keys are coordinate indices ``0..11`` (``x1 y1 t1 ... t4``); a value
        ``v`` in [-1, 1] is mapped linearly onto the coordinate's band,
        ``coord_min + (v + 1) / 2 * (coord_max - coord_min)``. Unnamed
        coordinates keep their commanded value.

        Without ``wait`` the target is sent with ``SET_TARGET`` and the call
        waits for its ACK only; the firmware then moves rate-limited, tick
        by tick. With ``wait`` it is sent with a blocking ``MOVE_TO`` (for
        resets and safe positions), and the call returns when the setup is
        there; the Teensy sends no telemetry meanwhile.

        A refused target is logged and flagged (``target_refused``); the setup
        keeps its previous target, and so does the commanded pose.

        Args:
            command: Coordinate index -> normalized value in [-1, 1].
            wait: Move with a blocking ``MOVE_TO``.

        Returns:
            An empty dict: hardware publishes nothing.

        Raises:
            ValueError: If a key names no coordinate.
            TimeoutError: If no telemetry arrived yet to start from, the
                ``SET_TARGET`` ACK is lost twice, or ``MOVE_TO`` is not
                answered within ``wait_timeout_s``.
            RuntimeError: If the firmware answers with a status that is not
                a target refusal (e.g. ``WRONG_STATE``, ``MOTION_FAILED``).
        """
        for key in command:
            if not isinstance(key, int) or not 0 <= key < N_COORDS:
                raise ValueError(
                    f"Command key {key!r} names no coordinate; keys are "
                    f"0..{N_COORDS - 1} (x1 y1 t1 ... t4)."
                )
        if not command:
            return {}
        with self._cmd_lock:
            self._require_open()
            pose = self._commanded_pose()
            for key, value in command.items():
                low = self.config.coord_min[key]
                high = self.config.coord_max[key]
                pose[key] = low + normalized_to_coord(value) * (high - low)
            self._send_target(pose, wait=wait)
        return {}

    def _commanded_pose(self) -> list[float]:
        """Return a copy of the commanded pose, starting from telemetry.

        ``HELLO`` reset the firmware's target to the pose the setup stands
        at, so the first telemetry's ``target`` is where commands start.

        Returns:
            The 12 commanded coordinates.

        Raises:
            TimeoutError: If no telemetry arrives within
                ``feedback_stale_after_s``.
        """
        if self._commanded is None:
            timeout = self.config.feedback_stale_after_s
            with self._fb_cond:
                if not self._fb_cond.wait_for(
                    lambda: self._telemetry is not None
                    and self._telemetry_at > self._resync_after,
                    timeout,
                ):
                    raise TimeoutError(
                        f"No telemetry within {timeout} s: the commanded "
                        "pose is unknown."
                    )
                assert self._telemetry is not None, "wait_for checked it"
                self._commanded = list(self._telemetry.target)
        return list(self._commanded)

    def check_target(self, pose: Sequence[float]) -> Ack:
        """Ask the firmware whether ``pose`` is feasible; nothing moves.

        Runs the same checks as ``SET_TARGET`` from the current pose (values,
        PWM limits, straight path). Neither the commanded pose nor
        ``target_refused`` changes, and the telemetry's ``last_status``
        keeps the last real command.

        Args:
            pose: 12 coordinates in [0, 1], ``x1 y1 t1 ... t4``.

        Returns:
            The ACK: ``OK``, or the reason the pose would be refused.

        Raises:
            ValueError: If ``pose`` has not 12 coordinates or one is not in
                [0, 1] (the host refuses to send it).
            TimeoutError: If the ACK is lost twice.
        """
        with self._cmd_lock:
            self._require_open()
            reply = self._request(MsgType.CHECK_TARGET, check_target(pose))
        return Ack.from_payload(reply.payload)

    def _forget_commanded(self) -> None:
        """Mark the commanded pose unknown until fresh telemetry arrives.

        After a failed or unanswered ``MOVE_TO`` the setup may have stopped
        anywhere; the firmware's target is then the pose it reached.
        """
        self._commanded = None
        self._resync_after = time.monotonic()

    def _send_target(self, pose: list[float], *, wait: bool) -> None:
        """Send ``SET_TARGET`` (or a blocking ``MOVE_TO``); handle its ACK.

        Args:
            pose: The 12 coordinates, each in [0, 1].
            wait: Send ``MOVE_TO`` and wait up to ``wait_timeout_s``.

        Raises:
            TimeoutError: If the ACK does not arrive (``SET_TARGET``: twice).
            RuntimeError: If the status is not OK and not a refusal.
        """
        cfg = self.config
        started = time.monotonic()
        if wait:
            msg_type = MsgType.MOVE_TO
            try:
                reply = self._request(
                    msg_type,
                    move_to(
                        pose, cfg.move_to_step_deg, cfg.move_to_step_delay_ms
                    ),
                    timeout_s=cfg.wait_timeout_s,
                    blocking=True,
                )
            except TimeoutError:
                self._forget_commanded()
                raise
        else:
            msg_type = MsgType.SET_TARGET
            reply = self._request(msg_type, set_target(pose))
        ack = Ack.from_payload(reply.payload)
        with self._fb_cond:
            self._last_ack = ack
            self._target_refused = ack.status != Status.OK
        if ack.status == Status.OK:
            self._commanded = pose
            if wait:
                self._episodic_logger.info(
                    f"MOVE_TO done in {time.monotonic() - started:.2f} s "
                    f"(detail {ack.detail}; 1 means no hysteresis "
                    "compensation)."
                )
        elif ack.status in _REFUSED_TARGET:
            self._episodic_logger.warning(
                f"Target refused ({msg_type.name}): {ack.status.name} "
                f"(detail {ack.detail}); the setup keeps its previous target."
            )
        else:
            if wait:
                self._forget_commanded()
            raise RuntimeError(
                f"Firmware answered {msg_type.name} with {ack.status.name} "
                f"(detail {ack.detail})."
            )

    def _get_feedback(self) -> np.ndarray:
        """Return the newest telemetry as the fixed 25-value layout.

        ============  ==================================================
        Index         Content
        ============  ==================================================
        0-11          applied pose ``x1 y1 t1 ... t4``, normalized [0, 1]
        12-19         ``L1 D1 ... L4 D4`` in the firmware's force units,
                      after the filter chain; NaN when ``adc_error`` is 1
        20            1.0 if the firmware refused the last target this
                      driver sent (from its ACKs), else 0.0
        21            ``MOVING``: the pose has not reached the target
        22            ``PATH_BLOCKED``: this tick's step was infeasible
        23            ``ADC_ERROR``: this tick's forces are invalid
        24            telemetry ``last_status`` (a ``Status`` code)
        ============  ==================================================

        Index 24 is the status of the last command, or ``INFEASIBLE_PATH``
        after a blocked step. The firmware keeps it across ``PING`` and
        ``CHECK_TARGET``, so a refusal stays visible until the next command.

        While a ``MOVE_TO`` or ``TARE`` blocks the Teensy, no telemetry
        arrives and the last sample is returned unchanged, with its filtered
        forces. It stays until the first frame after the command.

        Returns:
            The ``FEEDBACK_SIZE`` values, in the order of
            ``FEEDBACK_NAMES``.

        Raises:
            TimeoutError: If no telemetry arrived yet, or, outside a
                blocking command, the newest frame is older than
                ``feedback_stale_after_s``. The base class then logs a
                warning and keeps the last sample.
        """
        with self._fb_cond:
            sample = self._telemetry
            forces = self._forces
            arrived_at = self._telemetry_at
            busy = self._teensy_busy
            busy_ended_at = self._busy_ended_at
            refused = self._target_refused
        if sample is None:
            raise TimeoutError("No telemetry received yet.")
        if not busy:
            stale_after = self.config.feedback_stale_after_s
            age = time.monotonic() - max(arrived_at, busy_ended_at)
            if age > stale_after:
                raise TimeoutError(
                    f"Telemetry is stale: no frame for {age:.3f} s "
                    f"(limit {stale_after} s)."
                )
        flags = sample.flags
        return np.array(
            [
                *sample.applied,
                *forces,
                float(refused),
                float(Flag.MOVING in flags),
                float(Flag.PATH_BLOCKED in flags),
                float(Flag.ADC_ERROR in flags),
                float(sample.last_status),
            ],
            dtype=float,
        )

    def _require_open(self) -> None:
        """Raise if ``close()`` was called.

        Raises:
            RuntimeError: If the driver is closed.
        """
        if self._closed:
            raise RuntimeError("The multielementwing driver is closed.")

    def set_mode(self, mode: str) -> None:
        """Check the actuation mode; the setup only takes poses.

        Args:
            mode: The requested actuation mode.

        Raises:
            ValueError: If ``mode`` is not ``"position"``.
        """
        if mode != "position":
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for the "
                "multielementwing. Only 'position' mode is supported."
            )
        self._summary_logger.info("Multielementwing mode: position")

    def stop(self) -> None:
        """Hold the setup where it stands (``HOLD``). No-op once closed.

        The firmware's target becomes the applied pose, so the commanded
        pose is re-read from the next telemetry frame.

        Raises:
            TimeoutError: If the ACK is lost twice.
            RuntimeError: If the firmware refuses ``HOLD``.
        """
        with self._cmd_lock:
            if self._closed:
                self._summary_logger.info(
                    "Multielementwing already closed; nothing to stop."
                )
                return
            self._summary_logger.info("Holding the multielementwing.")
            self._require_ok(self._request(MsgType.HOLD, hold()), "HOLD")
            self._forget_commanded()

    def close(self) -> None:
        """Hold the setup, stop the stream and release the port.

        Sends ``HOLD`` and ``STOP_STREAM`` (only if the stream was started),
        then stops the RX thread and closes the port. Every step is
        best-effort: a failure is logged and the next step still runs, so
        the port is released even when the Teensy is gone. Safe to call
        twice and from a context manager.

        A command still running (e.g. a ``MOVE_TO``) is waited for at most
        ``wait_timeout_s``; then the driver closes anyway.
        """
        if self._closed:
            return
        acquired = self._cmd_lock.acquire(timeout=self.config.wait_timeout_s)
        if not acquired:
            self._summary_logger.warning(
                "A command is still running; closing the multielementwing "
                "anyway."
            )
        try:
            if self._closed:
                return
            self._closed = True
            if self._streaming:
                self._close_step(MsgType.HOLD, hold())
                self._close_step(MsgType.STOP_STREAM, stop_stream())
            self._rx_stop.set()
            if self._rx_thread.is_alive():
                self._rx_thread.join(timeout=_RX_JOIN_TIMEOUT_S)
            try:
                self._port.close()
            except Exception as exc:
                self._summary_logger.warning(
                    f"Closing the multielementwing port failed: {exc}"
                )
        finally:
            if acquired:
                self._cmd_lock.release()

    def _close_step(self, msg_type: MsgType, payload: bytes) -> None:
        """Send one shutdown command and log a failure.

        Args:
            msg_type: ``HOLD`` or ``STOP_STREAM``.
            payload: Its payload.
        """
        try:
            self._require_ok(self._request(msg_type, payload), msg_type.name)
        except Exception as exc:
            self._summary_logger.warning(
                f"{msg_type.name} during close failed: {exc}"
            )

    def __enter__(self) -> "ActuatorMultiElementWing":
        """Enter the runtime context.

        Returns:
            This driver.
        """
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the driver on leaving the context, also after an error."""
        self.close()

    @classmethod
    def detect_port(cls) -> list[str]:
        """Find the data port of every connected multielementwing Teensy.

        A Teensy built with USB Type "Dual Serial" shows up as two serial
        ports: ``Serial`` (debug text, USB interface 0) and ``SerialUSB1``
        (the binary protocol, interface 2). Per Teensy, grouped by USB
        serial number, the data port is the one with the higher interface:

        - Linux and Windows report the interface at the end of ``location``
          (``1-1:1.2``, ``1-1:x.2``); the ``ttyACM`` / ``COM`` numbers carry
          no meaning.
        - macOS reports no interface; its names end in the interface plus
          one (``...01`` debug, ``...03`` data), so the name order decides.

        A Teensy with other than two ports runs another USB type, so it
        cannot run the RL server firmware; it is skipped with a warning.

        The rule follows pyserial's ``location`` format. On a new machine,
        compare it with ``--list-ports`` of the bring-up script once.

        Returns:
            One data port per connected setup; empty if none is connected.
        """
        groups = group_by_device(
            list_usb_serial_ports(vid=_TEENSY_VID, pid=_TEENSY_DUAL_SERIAL_PID)
        )
        ports: list[str] = []
        for key, group in groups.items():
            if len(group) != 2:
                _module_logger().warning(
                    f"Teensy {key} exposes {len(group)} serial port(s); "
                    "USB Type 'Dual Serial' has 2. Skipping it."
                )
                continue
            ports.append(_data_port(group).device)
        return ports

    # ------------------------------------------------------------------ #
    # Loggers
    # ------------------------------------------------------------------ #
    def _set_loggers(self) -> None:
        """Resolve instance loggers, falling back to a module logger."""
        general, episodic = self.get_loggers()
        if general is None or episodic is None:
            general = gg.get_logger(
                "flowgames.actuation.multielementwing.hw",
                scope="flowgames.actuation.multielementwing.hw",
                with_metrics=True,
            )
            episodic = general
        self._summary_logger: gg.GogglesLogger = general
        self._episodic_logger: gg.GogglesLogger = episodic


def _usb_interface(port: UsbSerialPort) -> int | None:
    """Return the USB interface number in a port's location, if any.

    Args:
        port: A listed serial port.

    Returns:
        The interface number, or None if the location carries none (macOS).
    """
    match = _LOCATION_INTERFACE.search(port.location or "")
    return int(match.group(1)) if match else None


def _data_port(group: list[UsbSerialPort]) -> UsbSerialPort:
    """Pick the data port among the two ports of one Teensy.

    Args:
        group: The Teensy's ports, sorted by device name.

    Returns:
        The port with the higher USB interface; by name if unknown.
    """
    interfaces = [_usb_interface(port) for port in group]
    if any(interface is None for interface in interfaces):
        return group[-1]
    return max(zip(interfaces, group), key=lambda pair: pair[0] or 0)[1]


def _module_logger() -> gg.GogglesLogger:
    """Logger for class-level code that has no instance loggers."""
    return gg.get_logger(
        "flowgames.actuation.multielementwing.hw",
        scope="flowgames.actuation.multielementwing.hw",
        with_metrics=True,
    )
