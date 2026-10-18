"""CAN driver for the lift/drag load cell.

Threading model
---------------
One daemon RX thread (:meth:`CanLoadCell._rx_loop`) reads every frame on
the channel and sorts it by ID: the node's telemetry becomes the latest
reading (and is handed to the ``on_reading`` callback, outside a tare);
its replies answer the waiting request, a tare or a command, its ``_CAL_``
pushes are queued in order, and the frames of a parameter dump are
reassembled; a command to the node that this driver did not send latches
a fault; and every other frame (the joints', other drivers') is ignored.
Nothing streams to the node, so there is no sending thread: requests are
written from the caller's thread, one at a time.

Lifecycle
---------
Construction takes the run lock on the channel
(:class:`flowgames.can.CanBusLock`), so no operator tool can use the bus
while forces are read, or the operator lock when the operator tool builds
the driver, then opens the channel and waits for a first reading.
``close()`` ends the thread, releases the channel, then the lock.

Watchdog
--------
The adapter never hands this handle its own frames, so a command on the
node's command ID was sent by another process or machine, such as the
hydrofoil's ``can_ui``: a tare from it would move the zero under the run.
The RX thread latches it as a fault naming the command, and every later
``read()`` and ``tare()`` raises.
"""

import contextlib
import math
import queue
import re
import threading
import time
from typing import Any, Protocol

import goggles as gg
import numpy as np

from flowgames.can import (
    EXTENDED_ID_FLAG,
    CanBitrate,
    CanBusLock,
    CanBusRole,
    to_canlib_bitrate,
)
from flowgames.logging import get_loggers

from ..load_cell import LoadCell, ReadingCallback
from .protocol import (
    PARAMETER_KEYS,
    CalibrationError,
    CalibrationStage,
    LoadCellCalibrateCommand,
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

# canlib loads the Kvaser driver (libcanlib) at import time, and its loader
# calls ``exit(1)`` when the driver is absent, so the guard catches
# BaseException. Without the driver this module still imports; __init__
# raises a clear ImportError instead. Tests inject fakes via these names.
_Frame: Any = None
_canlib_module: Any = None
try:
    from canlib import Frame as _Frame
    from canlib import canlib as _canlib_module
except BaseException:  # pragma: no cover - driver-absent path
    pass

# Blocking timeout (ms) for each RX-thread ``read`` call. Small so the
# thread reacts quickly to shutdown without busy-spinning.
_RX_READ_TIMEOUT_MS = 5

# Back-off after a real RX error, so a persistent one does not pin a core.
_RX_ERROR_BACKOFF_S = 0.05

# Upper bound on joining the RX thread during shutdown.
_THREAD_JOIN_TIMEOUT_S = 1.0

# The ASCII tag a command starts with, such as ``_T_``, to name a command
# another sender sent.
_COMMAND_TAG = re.compile(rb"^_[A-Z0-9]+_")

_TARE = LoadCellTareCommand().to_bytes()

# The only replies that answer a tare; every other command is answered
# with _OK_, _E1_ or _E2_.
_TARE_ANSWERS = frozenset({LoadCellReply.ACK, LoadCellReply.NACK})
_COMMAND_ANSWERS = frozenset(
    {LoadCellReply.OK, LoadCellReply.E1, LoadCellReply.E2}
)

_PARAMETERS = LoadCellParametersCommand().to_bytes()

# How many times a request is tried when its answer is lost on the bus.
# The node never resends a frame that lost arbitration to the joints'
# telemetry, so a tare's Ack, or frames of a parameter dump, can go missing
# (on the setup, 2026-10-18). Only requests safe to repeat are retried.
_ATTEMPTS = 3

# A _CAL_ push: the stage, and the reason when the stage is ERROR.
CalibrationStatus = tuple[CalibrationStage, CalibrationError | None]


class _Command(Protocol):
    """Any of the protocol's commands."""

    def to_bytes(self) -> bytes:
        """The command's exact payload."""
        ...


class CanLoadCell(LoadCell):
    """Hardware driver for the lift/drag load cell on the CAN bus.

    :meth:`read` returns the latest ``[lift, drag]`` in mN; :meth:`tare`
    zeroes both channels on the load they carry now. The operator tool
    also uses :meth:`send`, :meth:`next_calibration_status` and
    :meth:`read_parameters`.
    """

    def __init__(
        self,
        *,
        channel: int = 0,
        bitrate: CanBitrate = CanBitrate.RATE_1M,
        node: int = 108,
        startup_timeout_s: float = 2.0,
        stale_after_s: float = 0.1,
        reply_timeout_s: float = 1.0,
        tare_settle_s: float = 2.0,
        on_reading: ReadingCallback | None = None,
        lock_role: CanBusRole = "run",
    ) -> None:
        """Opens the CAN channel and waits for the node's first reading.

        Args:
            channel: Kvaser CAN channel index.
            bitrate: The bus bitrate; every node on the bus shares it.
            node: The load cell's node address.
            startup_timeout_s: How long to wait for a first reading.
            stale_after_s: A reading older than this reads NaN.
            reply_timeout_s: How long to wait for the tare's answer.
            tare_settle_s: How long after the tare's answer the readings
                are still settling, and reported as NaN.
            on_reading: Called on the RX thread with each new
                ``[lift, drag]`` reading, NaN included, except from a
                tare's ``_T_`` until its settle ends. A callback that
                raises is logged and called again for the next reading.
            lock_role: ``"run"`` for a run's node; ``"operator"`` for the
                operator tool, which must have the bus to itself.

        Raises:
            ImportError: If the canlib package or Kvaser drivers are absent.
            CanBusBusyError: If an operator tool holds the channel; nothing
                is sent.
            RuntimeError: If the node sends no reading in time, or another
                sender commands it meanwhile. The channel and the run lock
                are released before the error propagates.
        """
        if _canlib_module is None or _Frame is None:
            raise ImportError(
                "canlib (Kvaser driver) is required for CanLoadCell but is "
                "not available on this machine."
            )
        self.channel = channel
        self.node = node
        self._startup_timeout_s = startup_timeout_s
        self._stale_after_s = stale_after_s
        self._reply_timeout_s = reply_timeout_s
        self._tare_settle_s = tare_settle_s
        self._on_reading_cb = on_reading
        self._callback_errors = 0
        self._summary_logger, self._episodic_logger = _loggers()

        # Shared with the RX thread; guarded by (and notified through)
        # ``_state``.
        self._state = threading.Condition()
        self._reading = (math.nan, math.nan)
        self._reading_ts: float | None = None
        # Readings received at or before this instant are not reported:
        # they predate the last tare's settled zero.
        self._valid_after = -math.inf
        self._settling = False
        # The request waiting for an answer: the replies that answer it,
        # and the first one that came.
        self._awaiting: frozenset[LoadCellReply] = frozenset()
        self._answer: LoadCellReply | None = None
        # A parameter dump being reassembled, and its result.
        self._dump: ParameterDumpAssembler | None = None
        self._parameters: dict[str, str] | None = None
        # Every _CAL_ push, in order; a malformed one as its ValueError.
        self._statuses: queue.Queue[CalibrationStatus | ValueError] = (
            queue.Queue()
        )
        self._fault: str | None = None

        # One request at a time: a tare, a command, or a dump.
        self._request_lock = threading.Lock()
        self._rx_stop = threading.Event()
        self._closed = False
        self._can_no_msg: type[BaseException] = _canlib_module.CanNoMsg

        self._summary_logger.info(
            f"Connecting to the load cell, node {node}, on CAN channel "
            f"{channel} ({bitrate.value})."
        )
        self._bus_lock = CanBusLock(channel, lock_role)
        self._ch = self._open_locked_channel(to_canlib_bitrate(bitrate))
        try:
            self._rx_thread = threading.Thread(
                target=self._rx_loop, name=f"loadcell-rx-{node}", daemon=True
            )
            self._rx_thread.start()
            self._await_first_reading()
            self._raise_if_faulted()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ #
    # Startup
    # ------------------------------------------------------------------ #
    def _open_locked_channel(self, bitrate: int) -> Any:
        """Takes the run lock, then opens the channel and goes bus-on.

        The lock comes first, so a run refused by an operator tool never
        touches the bus. If the channel will not open or go bus-on, the
        handle is closed and the lock released before the error propagates.

        Args:
            bitrate: canlib's constant for the bus bitrate.

        Returns:
            The bus-on canlib channel.
        """
        self._bus_lock.acquire()
        handle = None
        try:
            handle = _canlib_module.openChannel(self.channel)
            handle.setBusParams(bitrate)
            handle.busOn()
        except BaseException:
            if handle is not None:
                with contextlib.suppress(Exception):
                    handle.close()
            self._bus_lock.release()
            raise
        return handle

    def _await_first_reading(self) -> None:
        """Blocks until the node has sent a reading.

        Raises:
            RuntimeError: If the node stays silent for the startup timeout.
        """
        deadline = time.perf_counter() + self._startup_timeout_s
        with self._state:
            while self._reading_ts is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise RuntimeError(
                        f"No telemetry from load cell node {self.node} within "
                        f"{self._startup_timeout_s} s. Check the node's "
                        "address, its power and the bitrate."
                    )
                self._state.wait(remaining)

    # ------------------------------------------------------------------ #
    # Background RX
    # ------------------------------------------------------------------ #
    def _rx_loop(self) -> None:
        """Sorts every frame on the bus into readings, replies and faults.

        Only canlib's read timeout counts as "nothing to do"; any other
        exception is logged (rate-limited) and backed off from.
        """
        telemetry_id = arbitration_id(MessageType.TELEMETRY, self.node)
        reply_id = arbitration_id(MessageType.REPLY, self.node)
        command_id = arbitration_id(MessageType.COMMAND, self.node)
        consecutive_errors = 0

        while not self._rx_stop.is_set():
            try:
                frame = self._ch.read(timeout=_RX_READ_TIMEOUT_MS)
            except self._can_no_msg:
                continue
            except Exception as exc:  # real bus/hardware error
                consecutive_errors += 1
                if consecutive_errors <= 3 or consecutive_errors % 200 == 0:
                    self._episodic_logger.warning(
                        f"Load cell RX error #{consecutive_errors}: {exc}"
                    )
                self._rx_stop.wait(_RX_ERROR_BACKOFF_S)
                continue

            consecutive_errors = 0
            data = bytes(frame.data)
            if frame.id == telemetry_id:
                self._on_reading(data)
            elif frame.id == reply_id:
                self._on_reply(data)
            elif frame.id == command_id:
                self._on_another_senders_command(data)

    def _on_reading(self, data: bytes) -> None:
        """Records a telemetry frame as the latest reading."""
        try:
            reading = LoadCellReading.from_bytes(data)
        except ValueError as exc:
            self._episodic_logger.warning(
                f"Malformed reading from load cell node {self.node}: {exc}"
            )
            return
        now = time.perf_counter()
        with self._state:
            self._reading = (reading.lift_mn, reading.drag_mn)
            self._reading_ts = now
            settling = self._settling
            self._state.notify_all()
        callback = self._on_reading_cb
        if callback is not None and not settling:
            self._hand_on(
                callback, np.array([reading.lift_mn, reading.drag_mn])
            )

    def _hand_on(self, callback: ReadingCallback, reading: np.ndarray) -> None:
        """Calls the reading callback; a failure is logged, rate-limited."""
        try:
            callback(reading)
        except Exception as exc:
            self._callback_errors += 1
            count = self._callback_errors
            if count <= 3 or count % 200 == 0:
                self._episodic_logger.warning(
                    f"Load cell reading callback failed (#{count}): {exc}"
                )

    def _on_reply(self, data: bytes) -> None:
        """Sorts the reply ID's frames: pushes, answers and the dump.

        A ``_CAL_`` push is queued for :meth:`next_calibration_status`. A
        reply code answers the waiting request only if it is one of that
        request's answers: ``Ack``/``Nack`` for a tare, ``_OK_``/``_E1_``/
        ``_E2_`` for anything else. Any other frame is a piece of a
        parameter dump, if one is awaited, and is ignored otherwise.
        """
        try:
            status = decode_calibration_status(data)
        except ValueError as exc:
            self._statuses.put(exc)
            return
        if status is not None:
            self._statuses.put(status)
            return
        try:
            reply: LoadCellReply | None = decode_reply(data)
        except ValueError:
            reply = None
        with self._state:
            if reply is not None:
                if reply in self._awaiting and self._answer is None:
                    self._answer = reply
                    self._state.notify_all()
                return
            if self._dump is not None:
                parameters = self._dump.add(data)
                if parameters is not None:
                    self._parameters = parameters
                    self._dump = None
                    self._state.notify_all()

    def _on_another_senders_command(self, data: bytes) -> None:
        """Latches a fault: another sender commanded the node."""
        match = _COMMAND_TAG.match(data)
        command = match.group().decode() if match else repr(data)
        fault = (
            f"Another sender sent {command} to load cell node {self.node}. "
            "Close any other tool on the bus, such as the hydrofoil's "
            "can_ui, during a run."
        )
        with self._state:
            first = self._fault is None
            if first:
                self._fault = fault
            self._state.notify_all()
        if first:
            self._summary_logger.error(f"Load cell fault: {fault}")

    def _raise_if_faulted(self) -> None:
        """Raises the latched fault, if there is one.

        Raises:
            RuntimeError: If a fault was latched.
        """
        with self._state:
            fault = self._fault
        if fault is not None:
            raise RuntimeError(f"Load cell fault: {fault}")

    # ------------------------------------------------------------------ #
    # Reading and tare
    # ------------------------------------------------------------------ #
    def read(self) -> np.ndarray:
        """Returns the latest lift and drag, in mN.

        Returns:
            ``[lift, drag]``. A channel the node sends as NaN stays NaN;
            both are NaN when no reading arrived within ``stale_after_s``,
            while a tare is in progress, and until a reading taken after
            the tare's settle arrives.

        Raises:
            RuntimeError: If a fault was latched.
        """
        self._raise_if_faulted()
        now = time.perf_counter()
        with self._state:
            ts = self._reading_ts
            if (
                self._settling
                or ts is None
                or ts <= self._valid_after
                or now - ts > self._stale_after_s
            ):
                return np.array([math.nan, math.nan])
            return np.array(self._reading, dtype=float)

    def tare(self) -> None:
        """Zeroes both channels on their present load, then lets it settle.

        Sends ``_T_`` and waits for ``Ack``, then ``tare_settle_s``; when it
        returns, the new zero is good. Readings are NaN meanwhile. Only
        tare with the flow stopped and settled, or the zero takes in the
        flow's own drag.

        Raises:
            RuntimeError: If the node refuses the tare (``Nack``: a
                calibration is running, or a cell timed out; the old zero
                is kept), does not answer in time, or a fault is latched.
        """
        with self._request_lock:
            self._raise_if_faulted()
            with self._state:
                self._settling = True
            try:
                answer = None
                for _ in range(_ATTEMPTS):
                    # A lost Ack is asked for again: tare again, which is
                    # safe with the flow off, as any tare must be.
                    answer = self._request(_TARE, _TARE_ANSWERS)
                    self._raise_if_faulted()
                    if answer is not None:
                        break
                if answer is None:
                    raise RuntimeError(
                        f"Load cell node {self.node} did not answer the tare "
                        f"in {_ATTEMPTS} tries of {self._reply_timeout_s} s."
                    )
                if answer is LoadCellReply.NACK:
                    raise RuntimeError(
                        f"Load cell node {self.node} refused the tare (Nack): "
                        "a calibration is running, or a cell timed out. The "
                        "old zero is kept."
                    )
                self._rx_stop.wait(self._tare_settle_s)
            finally:
                with self._state:
                    self._settling = False
                    self._valid_after = time.perf_counter()

    # ------------------------------------------------------------------ #
    # The operator tool's requests
    # ------------------------------------------------------------------ #
    def send(self, command: _Command) -> LoadCellReply:
        """Sends a command and returns the node's answer.

        Starting a calibration first forgets any ``_CAL_`` push still
        queued, so the pushes that follow are this calibration's.

        Args:
            command: Any command but the tare, which has :meth:`tare`.

        Returns:
            ``_OK_``, or ``_E1_``/``_E2_`` when the node refuses; whether
            a refusal is an error is the caller's call.

        Raises:
            ValueError: For a tare.
            RuntimeError: If the node does not answer within
                ``reply_timeout_s``, or a fault is latched.
        """
        payload = command.to_bytes()
        if payload == _TARE:
            raise ValueError("Use tare() to tare: it waits for its settle.")
        with self._request_lock:
            self._raise_if_faulted()
            if isinstance(command, LoadCellCalibrateCommand):
                self._forget_statuses()
            answer = self._request(payload, _COMMAND_ANSWERS)
            self._raise_if_faulted()
        if answer is None:
            match = _COMMAND_TAG.match(payload)
            name = match.group().decode() if match else repr(payload)
            raise RuntimeError(
                f"Load cell node {self.node} did not answer {name} within "
                f"{self._reply_timeout_s} s."
            )
        return answer

    def next_calibration_status(
        self, timeout_s: float
    ) -> CalibrationStatus | None:
        """Waits for the next ``_CAL_`` push.

        Args:
            timeout_s: How long to wait.

        Returns:
            ``(stage, reason)``, the reason set for ``ERROR`` only, or None
            if no push came in time.

        Raises:
            ValueError: If the push cannot be read: the tool and the node
                disagree about the protocol.
        """
        try:
            item = self._statuses.get(timeout=timeout_s)
        except queue.Empty:
            return None
        if isinstance(item, ValueError):
            raise item
        return item

    def read_parameters(self) -> dict[str, str]:
        """Reads every saved setting with ``_PARAM_``.

        A dump that does not end, or ends without every one of
        :data:`PARAMETER_KEYS` (frames lost on the bus), is asked for
        again, up to three tries in all.

        Returns:
            The settings, keys to their text values, as the node sends them.

        Raises:
            RuntimeError: If no complete dump arrives in three tries of
                ``reply_timeout_s`` each, or a fault is latched.
        """
        with self._request_lock:
            for _ in range(_ATTEMPTS):
                parameters = self._read_dump_once()
                if (
                    parameters is not None
                    and PARAMETER_KEYS <= parameters.keys()
                ):
                    return parameters
        raise RuntimeError(
            f"Load cell node {self.node} did not send a complete parameter "
            f"dump in {_ATTEMPTS} tries: frames are being lost on the bus, "
            "and the node does not resend them."
        )

    def _read_dump_once(self) -> dict[str, str] | None:
        """Asks for one parameter dump; the caller holds the request lock.

        Returns:
            The dump's settings, complete or not, or None if it did not end
            within ``reply_timeout_s``.

        Raises:
            RuntimeError: If a fault is latched.
        """
        self._raise_if_faulted()
        with self._state:
            self._dump = ParameterDumpAssembler()
            self._parameters = None
        try:
            self._write(_PARAMETERS)
            deadline = time.perf_counter() + self._reply_timeout_s
            with self._state:
                while self._parameters is None and self._fault is None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._state.wait(remaining)
                parameters = self._parameters
        finally:
            with self._state:
                self._dump = None
        self._raise_if_faulted()
        return parameters

    def _request(
        self, payload: bytes, answers: frozenset[LoadCellReply]
    ) -> LoadCellReply | None:
        """Writes a command and waits for one of its answers.

        Args:
            payload: The command's payload.
            answers: The replies that answer it.

        Returns:
            The answer, or None if none came within ``reply_timeout_s`` or
            a fault was latched meanwhile.
        """
        with self._state:
            self._awaiting = answers
            self._answer = None
        try:
            self._write(payload)
            deadline = time.perf_counter() + self._reply_timeout_s
            with self._state:
                while self._answer is None and self._fault is None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._state.wait(remaining)
                return self._answer
        finally:
            with self._state:
                self._awaiting = frozenset()

    def _forget_statuses(self) -> None:
        """Drops every queued ``_CAL_`` push."""
        while True:
            try:
                self._statuses.get_nowait()
            except queue.Empty:
                return

    def _write(self, payload: bytes) -> None:
        """Writes one unpadded command frame to the node."""
        self._ch.write(
            _Frame(
                id_=arbitration_id(MessageType.COMMAND, self.node),
                data=payload,
                dlc=len(payload),
                flags=EXTENDED_ID_FLAG,
            )
        )

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """Ends the RX thread, releases the channel, then the run lock.

        Idempotent.
        """
        if self._closed:
            return
        self._closed = True
        self._rx_stop.set()
        thread = getattr(self, "_rx_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
        with contextlib.suppress(Exception):
            self._ch.busOff()
        with contextlib.suppress(Exception):
            self._ch.close()
        self._bus_lock.release()

    def __enter__(self) -> "CanLoadCell":
        """Enter the runtime context (returns self)."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the CAN channel on context exit."""
        self.close()


def _loggers() -> tuple[Any, Any]:
    """The run's summary and episodic loggers, or this module's own.

    Returns:
        ``(summary, episodic)`` loggers.
    """
    summary, episodic = get_loggers()
    if summary is None or episodic is None:
        summary = gg.get_logger(
            "flowgames.loadcell", scope="flowgames.loadcell"
        )
        episodic = summary
    return summary, episodic
