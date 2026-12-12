"""Actuator interface implementation for MyActuator L-series CAN motors.

Threading model
---------------
A dedicated daemon RX thread (:meth:`ActuatorMyActuator._rx_loop`)
continuously drains CAN replies and updates timestamped feedback. Speed and
current commands write frames without waiting for replies. Position commands
acquire an accurate multi-turn reference after initialization or a mode change;
subsequent commands retain that reference revolution until the mode changes.

Feedback reads request status (0x9C) in speed/current mode or accurate position
(0x92) in position mode, independently of command acknowledgements.

Every feedback read requires a fresh reply from every motor within
``config.read_timeout_ms``; missing replies raise a feedback timeout.

Every process on a Kvaser channel hears the others' frames, so the driver
holds the run lock on its channel (:class:`flowgames.can.CanBusLock`)
from before it opens the channel until :meth:`close`: the CLI and the
dashboard's bus scan, which take the operator lock, are refused meanwhile.

The adapter never hands this handle its own frames, so a command on one of
its motors' command IDs, or on 0x300 where every motor's ID is read and
changed, was sent by another process or machine. The RX thread latches it
as a fault naming the command; every later command raises, so the run
ends, while :meth:`stop` and :meth:`close` still stop the motors.
"""

import contextlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, cast

import goggles as gg
import numpy as np

from flowgames.actuation.actuator import ActuationCommand, Actuator
from flowgames.can import (
    ERROR_FRAME_FLAG,
    CanBitrate,
    CanBusLock,
    diagnose_missing_channels,
    to_canlib_bitrate,
)
from flowgames.utils import TimeoutError as FeedbackTimeoutError
from flowgames.utils import synchronized

from ..config import ActuatorConfigMyActuator
from .protocol import (
    CANID_CONFIG_ARB_ID,
    DEG_S_PER_RPM,
    MyActuatorCurrentCommand,
    MyActuatorFeedback,
    MyActuatorPositionCommand,
    MyActuatorPositionFeedback,
    MyActuatorReadPositionCommand,
    MyActuatorReadStatusCommand,
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
    tx_id,
)

# canlib loads the Kvaser driver (libcanlib) at import time. Guard it so
# this module is importable -- and its tests collectable -- on machines
# without the driver; __init__ raises a clear ImportError if it is
# actually needed but missing. Tests inject fakes via these names.
# canlib's dll loader calls ``exit(1)`` (raising SystemExit, *not*
# Exception) when libcanlib is absent, so the guard must catch
# BaseException.
# Typed as Any: canlib is dynamically typed, and these names are either the
# real module or None depending on whether the driver is present. Any keeps the
# call sites clean while __init__ enforces presence at runtime.
_Frame: Any = None
_canlib_module: Any = None
try:
    from canlib import Frame as _Frame
    from canlib import canlib as _canlib_module
except BaseException:  # pragma: no cover - driver-absent path
    pass

# canlib ``Stat`` bits that mean the controller left the healthy
# (error-active) state: ERROR_PASSIVE (0x1), BUS_OFF (0x2), ERROR_WARNING
# (0x4). After a scan that heard nothing they help distinguish "bus idle"
# from "bus faulted while we transmitted".
_STAT_ERROR_MASK = 0x7

# RX lock-acquisition timeout and idle backoff (ms). CAN reads themselves
# are nonblocking so they do not hold up motor commands.
_RX_READ_TIMEOUT_MS = 5

# Poll interval while ``wait=True`` blocks until motors reach setpoint.
_WAIT_POLL_S = 0.002

# Kvaser ChannelCap.VIRTUAL, stored in ChannelData.channel_cap.
_CHANNEL_CAP_VIRTUAL = 0x00010000

# Log the no-channel diagnosis once per process: paths (detect_channel,
# scan_bus) may retry many times and must not spam the same error.
_no_channel_diagnosis_logged = threading.Event()


@dataclass
class _ScanEvidence:
    """Bus-health evidence accumulated during a MyActuator scan."""

    tx_acked: bool | None = None
    write_errors: int = 0
    error_frames: int = 0
    read_errors: int = 0


class _NoTimeoutSentinel(BaseException):
    """Never raised; used when canlib.CanNoMsg is unavailable (mocked).

    Catching this matches nothing, so a mocked canlib module cannot
    accidentally make real errors look like read timeouts.
    """


def _can_no_msg_type() -> type[BaseException]:
    """Return canlib's read-timeout exception, or a never-matching sentinel.

    ``CanNoMsg`` is the normal "no frame available" signal, not an error.
    The scan helpers are class/static methods, so they cannot use the
    instance attribute resolved in ``__init__``; this is the same lookup
    for them. Resolved per call rather than at import so a test that swaps
    ``_canlib_module`` is honoured.

    Returns:
        The ``CanNoMsg`` class, or :class:`_NoTimeoutSentinel` when canlib
        is absent or mocked without one.
    """
    return getattr(_canlib_module, "CanNoMsg", _NoTimeoutSentinel)


class ActuatorMyActuator(Actuator):
    """Hardware actuator for MyActuator L-series motors over Kvaser CAN.

    Supports speed (A2), current (A1) and absolute position (A4) control
    on a shared CAN bus. Speed uses RPM publicly and deg/s on CAN
    (0.01 deg/s per LSB). Current uses mA publicly and A on CAN;
    position uses orientation from encoder zero modulo one turn publicly,
    and absolute degrees on CAN. A background thread decodes status and
    accurate 0x92 positions.
    """

    hw: bool = True

    def __init__(self, config: ActuatorConfigMyActuator) -> None:
        """Initializes the MyActuator CAN actuator.

        Args:
            config: Configuration for the MyActuator actuator.

        Raises:
            ImportError: If the canlib package or Kvaser drivers are absent.
            ValueError: If the actuation mode is unsupported.
            CanBusBusyError: If an operator tool, such as the CLI or the
                dashboard's bus scan, holds the channel; nothing is sent.
        """
        super().__init__(config)

        if _canlib_module is None or _Frame is None:
            raise ImportError(
                "canlib (Kvaser driver) is required for ActuatorMyActuator "
                "but is not available on this machine."
            )

        if self.mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode '{self.mode}' for MyActuator. "
                "Supported modes are speed, current, position."
            )

        self.config = config
        # config.__post_init__ guarantees motor_ids is a non-None tuple and
        # max_actuation_speed a per-motor tuple, which the declared input types
        # (permissive for callers) do not capture.
        self.motor_ids: list[int] = list(
            config.motor_ids  # pyright: ignore[reportArgumentType]
        )
        self.feedback_motor_ids = list(
            cast(tuple[int, ...], config.feedback_motor_ids)
        )
        self._max_speed: dict[int, float] = dict(
            zip(
                self.motor_ids,
                config.max_actuation_speed,  # pyright: ignore[reportArgumentType]
            )
        )
        self._max_current = dict(
            zip(
                self.motor_ids,
                cast(tuple[float, ...], config.max_actuation_current),
            )
        )
        self._position_min = dict(
            zip(self.motor_ids, cast(tuple[float, ...], config.position_min))
        )
        self._position_max = dict(
            zip(self.motor_ids, cast(tuple[float, ...], config.position_max))
        )
        self._position_tolerance = dict(
            zip(
                self.motor_ids,
                cast(tuple[float, ...], config.position_tolerance),
            )
        )
        self._position_revolution: dict[int, int] = {}
        self._last_position: dict[int, float] = {}
        self._last_position_ts: dict[int, int] = {}
        self.read_timeout_ms = config.read_timeout_ms
        self._wait_timeout_s = config.wait_timeout_s

        self._last_feedback: dict[int, MyActuatorFeedback] = {}
        self._last_feedback_ts: dict[int, int] = {}
        self._synchronization_lock = threading.RLock()
        self._fb_condition = threading.Condition(self._synchronization_lock)
        self._fault_lock = threading.Lock()
        self._fault: str | None = None
        self._rx_stop = threading.Event()
        self._closed = False
        self._mode_generation = 0
        # canlib raises CanNoMsg on a read timeout (the normal "no frame
        # available" signal). A missing attribute (mocked module) degrades
        # to never matching, so real errors are never misread as timeouts.
        self._CanNoMsg: type[BaseException] = getattr(
            _canlib_module, "CanNoMsg", _NoTimeoutSentinel
        )

        bitrate = to_canlib_bitrate(config.bitrate)
        self._summary_logger.info(
            f"Connecting to MyActuator on CAN channel {config.channel} "
            f"({config.bitrate.value}), motors: {self.motor_ids}"
        )
        self._bus_lock = CanBusLock(config.channel, "run")
        self._ch = self._open_locked_channel(config.channel, bitrate)
        try:
            self._summary_logger.info("MyActuator CAN channel opened.")
            self._rx_thread = threading.Thread(
                target=self._rx_loop,
                name=f"myactuator-rx-{config.name}",
                daemon=True,
            )
            self._rx_thread.start()
        except BaseException:
            self._closed = True
            self._rx_stop.set()
            self._close_scan_channel(self._ch)
            self._bus_lock.release()
            raise

    def _open_locked_channel(self, channel: int, bitrate: int) -> Any:
        """Takes the run lock, then opens the channel and goes bus-on.

        The lock comes first, so a run refused by an operator tool never
        touches the bus. If the channel will not open or go bus-on, the
        handle is closed and the lock released before the error propagates.

        Args:
            channel: The Kvaser channel index.
            bitrate: canlib's constant for the bus bitrate.

        Returns:
            The bus-on canlib channel.
        """
        self._bus_lock.acquire()
        handle = None
        try:
            handle = _canlib_module.openChannel(channel)
            handle.setBusParams(bitrate)
            handle.busOn()
        except BaseException:
            if handle is not None:
                with contextlib.suppress(Exception):
                    handle.close()
            self._bus_lock.release()
            raise
        return handle

    # ------------------------------------------------------------------ #
    # Background RX
    # ------------------------------------------------------------------ #
    def _rx_loop(self) -> None:  # noqa: PLR0912
        """Continuously drain CAN replies into timestamped feedback state.

        Runs on a dedicated daemon thread. Only ``CanNoMsg`` (the read
        timeout) is treated as "nothing to do"; any other exception is a
        real bus/hardware error -- it is logged (rate-limited) and the
        loop backs off briefly instead of busy-spinning.
        """
        rx_to_motor = {rx_id(mid): mid for mid in self.feedback_motor_ids}
        tx_to_motor = {tx_id(mid): mid for mid in self.motor_ids}
        consecutive_errors = 0

        while not self._rx_stop.is_set():
            try:
                if not self._synchronization_lock.acquire(
                    timeout=_RX_READ_TIMEOUT_MS / 1000.0
                ):
                    continue
                try:
                    if self._rx_stop.is_set():
                        return
                    frame = self._ch.read(timeout=0)
                finally:
                    self._synchronization_lock.release()
            except self._CanNoMsg:
                self._rx_stop.wait(_RX_READ_TIMEOUT_MS / 1000.0)
                continue
            except Exception as exc:  # real bus/hardware error
                consecutive_errors += 1
                if consecutive_errors <= 3 or consecutive_errors % 200 == 0:
                    self._episodic_logger.warning(
                        f"MyActuator RX error #{consecutive_errors}: {exc}"
                    )
                # Back off so a persistent error does not pin a core.
                self._rx_stop.wait(0.05)
                continue

            consecutive_errors = 0
            if frame is None:
                continue

            if frame.id in tx_to_motor or frame.id == CANID_CONFIG_ARB_ID:
                self._on_another_senders_command(
                    frame.id, tx_to_motor.get(frame.id), bytes(frame.data)
                )
                continue

            motor_id = rx_to_motor.get(frame.id)
            if (
                motor_id is None
                or frame.flags & ERROR_FRAME_FLAG
                or frame.dlc != 8
                or len(frame.data) < 8
                or frame.data[0]
                not in (*MyActuatorFeedback.REPLY_COMMAND_BYTES, 0x92)
            ):
                continue

            try:
                decoder = (
                    MyActuatorPositionFeedback
                    if frame.data[0] == 0x92
                    else MyActuatorFeedback
                )
                feedback = decoder.from_bytes(motor_id, bytes(frame.data))
            except ValueError as exc:
                self._episodic_logger.warning(
                    f"Failed to decode status reply from motor "
                    f"{motor_id}: {exc}"
                )
                continue

            received_at = frame.timestamp
            # close() joins RX while holding the shared lock. Use bounded
            # acquisition so shutdown cannot strand RX waiting for that lock.
            while not self._rx_stop.is_set():
                if not self._synchronization_lock.acquire(
                    timeout=_RX_READ_TIMEOUT_MS / 1000.0
                ):
                    continue
                try:
                    self._record_feedback(feedback, received_at)
                finally:
                    self._synchronization_lock.release()
                break

    def _record_feedback(
        self,
        feedback: MyActuatorFeedback | MyActuatorPositionFeedback,
        received_at: int,
    ) -> None:
        """Cache feedback while holding the feedback condition lock.

        Args:
            feedback: Decoded status or accurate multi-turn position sample.
            received_at: Arrival timestamp on the CANlib channel clock.
        """
        if isinstance(feedback, MyActuatorPositionFeedback):
            self._last_position[feedback.motor_id] = feedback.angle_deg
            self._last_position_ts[feedback.motor_id] = received_at
        else:
            self._last_feedback[feedback.motor_id] = feedback
            self._last_feedback_ts[feedback.motor_id] = received_at
        self._fb_condition.notify_all()

    def _on_another_senders_command(
        self, arb_id: int, motor_id: int | None, data: bytes
    ) -> None:
        """Latches a fault: another sender commanded the motors.

        Args:
            arb_id: The command's arbitration ID.
            motor_id: The motor it addresses, or None for 0x300.
            data: The command's payload.
        """
        command = f"command 0x{data[0]:02X}" if data else "an empty frame"
        where = (
            f"to motor {motor_id}"
            if motor_id is not None
            else f"on 0x{arb_id:03X}, where every motor's ID is read and set"
        )
        fault = (
            f"Another sender sent {command} {where}. Close any other tool "
            "on the bus during a run."
        )
        with self._fault_lock:
            first = self._fault is None
            if first:
                self._fault = fault
        if first:
            self._summary_logger.error(f"MyActuator fault: {fault}")

    def _raise_if_faulted(self) -> None:
        """Reject motion after another sender has interfered with the motors."""
        with self._fault_lock:
            fault = self._fault
        if fault is not None:
            raise RuntimeError(f"MyActuator fault: {fault}")

    # ------------------------------------------------------------------ #
    # Command path
    # ------------------------------------------------------------------ #
    def _remap_command(self, command: ActuationCommand) -> ActuationCommand:
        """Remap 0-based positional keys to CAN motor IDs when needed.

        Disambiguation rule (intentionally fixed, not guessed per-call):
        a command is treated as **motor-ID-keyed** iff *every* key is a
        configured motor ID; otherwise all keys must be valid **positional**
        indices and are remapped through ``self.motor_ids``. Invalid keys
        raise before any frame is sent.

        This is unambiguous for full commands. It is *inherently*
        ambiguous for a strict subset whose keys also happen to be valid
        motor IDs -- e.g. with ``motor_ids=(1, 2, 30)`` the command
        ``{1: v}`` is read as "motor ID 1", never as "positional index
        1" (which would be motor 2). Callers that need positional
        semantics for a subset must send motor-ID keys instead, or send
        every position. ``_remap_command`` does not try to guess intent.
        """
        if not command:
            return command
        if any(type(key) is not int or key < 0 for key in command):
            raise ValueError("Motor keys must be non-negative integers.")
        if all(k in self.motor_ids for k in command):
            return command
        if not all(k < len(self.motor_ids) for k in command):
            raise ValueError(
                "Command keys must all be configured CAN IDs or valid "
                "positional indices; unknown or mixed keys are invalid."
            )
        return {self.motor_ids[k]: v for k, v in command.items()}

    @synchronized
    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Send normalized speed, current or position commands.

        Converts normalized RPM/mA/turn references to CAN units and writes
        one frame per addressed motor. Replies are
        consumed asynchronously by the RX thread. The first position command
        after a mode change requests accurate feedback before choosing a target.

        Args:
            command: Motor key -> normalized reference in [-1, 1]. Accepts
                CAN motor ID keys or 0-based positional indices.
            wait: If True, poll for up to ``config.wait_timeout_s``
                until every addressed motor's measured state is within
                tolerance of its setpoint or the deadline expires. A missed
                speed raises, so the controller sends the command again; a
                missed position or current logs a warning.

        Returns:
            Empty publish data.

        Raises:
            ValueError: If an encoded target is invalid.
            RuntimeError: If the channel is closed, a bus fault is latched,
                or the mode is unsupported.
            FeedbackTimeoutError: If the initial position reference is missing.
            TimeoutError: If a blocking initial position reference times out,
                or a waited speed is not reached.
        """
        if self._closed:
            raise RuntimeError("MyActuator CAN channel is closed.")
        self._raise_if_faulted()
        command = self._remap_command(command)
        motors = [
            (mid, command[mid]) for mid in self.motor_ids if mid in command
        ]

        if (wait or self.mode == "position") and any(
            mid not in self.feedback_motor_ids for mid, _ in motors
        ):
            raise ValueError(
                "wait=True and position commands require feedback_motor_ids "
                "to include every addressed motor."
            )

        # Establish a fixed revolution from fresh feedback for each addressed
        # motor. Cached RX samples never initialize a position trajectory.
        if self.mode == "position" and any(
            mid not in self._position_revolution for mid, _ in motors
        ):
            self._last_position_ts.clear()
            try:
                self._get_feedback()
            except FeedbackTimeoutError as exc:
                if wait:
                    raise TimeoutError(
                        "MyActuator position reference timed out (wait=True)."
                    ) from exc
                raise
            self._position_revolution.update(
                {
                    mid: math.floor(self._last_position[mid] / 360.0)
                    for mid, _ in motors
                    if mid not in self._position_revolution
                }
            )

        self._raise_if_faulted()
        targets = self._send_commands(motors)

        if wait and motors:
            self._wait_until_reached(targets)

        return {}

    def _send_commands(
        self, motors: list[tuple[int, float]]
    ) -> dict[int, float]:
        """Encode and write a batch while the caller holds the command lock.

        Args:
            motors: Motor IDs and normalized mode-specific references.

        Returns:
            Targets in the public units used by the feedback wait.
        """
        # Encode the whole batch before writing so invalid limits never leave
        # a partially submitted command batch.
        messages = []
        targets: dict[int, float] = {}
        for motor_id, normalized in motors:
            targets[motor_id] = self._command_target(motor_id, normalized)
            if self.mode == "speed":
                cmd_msg = MyActuatorSpeedCommand(
                    motor_id,
                    targets[motor_id] * DEG_S_PER_RPM,
                )
            elif self.mode == "current":
                # A1 resolves 10 mA. Quantize the cap down so rounding cannot
                # exceed a configured physical current limit.
                cap = math.floor(self._max_current[motor_id] / 10.0)
                raw = max(
                    -cap,
                    min(
                        cap,
                        round(targets[motor_id] / 10.0),
                    ),
                )
                cmd_msg = MyActuatorCurrentCommand(motor_id, raw / 100.0)
            elif self.mode == "position":
                cmd_msg = self._position_command(motor_id, targets[motor_id])
                targets[motor_id] = cmd_msg.angle_deg / 360.0
            else:
                raise RuntimeError(f"Unhandled actuation mode: {self.mode}")
            messages.append((motor_id, cmd_msg.to_bytes()))

        # CAN serializes frames; an extra sleep here holds the command lock
        # that the RX worker needs to process feedback.
        for motor_id, payload in messages:
            self._ch.write(_Frame(id_=tx_id(motor_id), data=payload, dlc=8))
            self._flush_tx()

        return targets

    def _flush_tx(self, timeout_ms: int = 20) -> None:
        """Flush queued TX frames if the backend supports writeSync."""
        write_sync = getattr(self._ch, "writeSync", None)
        if callable(write_sync):
            write_sync(timeout_ms)

    def _position_command(
        self, motor_id: int, target: float
    ) -> MyActuatorPositionCommand:
        """Encode a target within the established revolution in centidegrees.

        Args:
            motor_id: Configured CAN motor ID with accurate position feedback.
            target: Target in revolutions within the reference revolution.

        Returns:
            Position command with a quantized angle and speed cap in deg/s.

        Raises:
            ValueError: If the target exceeds the signed CAN range.
        """
        revolution = self._position_revolution[motor_id]
        low = math.ceil((revolution + self._position_min[motor_id]) * 36000)
        high = math.floor((revolution + self._position_max[motor_id]) * 36000)
        raw = max(low, min(high, round((revolution + target) * 36000)))
        if not -(2**31) <= raw <= 2**31 - 1:
            raise ValueError("Position target exceeds the CAN range.")
        return MyActuatorPositionCommand(
            motor_id, raw / 100.0, self._max_speed[motor_id] * DEG_S_PER_RPM
        )

    def _command_target(self, motor_id: int, normalized: float) -> float:
        """Convert a normalized reference to public mode units.

        Args:
            motor_id: Configured CAN motor ID.
            normalized: Reference in [-1, 1].

        Returns:
            Target in RPM, mA, or revolutions from encoder zero.

        Raises:
            RuntimeError: If the active mode is unsupported.
        """
        if self.mode == "speed":
            return normalized * self._max_speed[motor_id]
        if self.mode == "current":
            return normalized * self._max_current[motor_id]
        if self.mode == "position":
            low = self._position_min[motor_id]
            return low + (normalized + 1) / 2 * (
                self._position_max[motor_id] - low
            )
        raise RuntimeError(f"Unhandled actuation mode: {self.mode}")

    def _wait_until_reached(
        self, targets: dict[int, float], tolerance: float = 0.05
    ) -> None:
        """Wait for fresh mode-specific measurements within tolerance.

        Polls until all addressed motors reach their targets or
        ``config.wait_timeout_s`` expires. Each feedback read uses its full
        ``config.read_timeout_ms`` timeout. A motor that misses a speed frame
        keeps its previous speed, so in speed mode expiry raises and the
        controller sends the command again. In position and current modes,
        expiry logs a warning.

        Args:
            targets: Motor ID -> target in RPM, mA, or turns from encoder zero.
                Position targets include CAN rounding and limit clamping.
            tolerance: Fraction of each motor's max speed used as the
                "reached" band, at least 1 RPM.

        Raises:
            RuntimeError: If the mode changes during the wait.
            TimeoutError: If a speed target is not reached in time.
        """
        deadline = time.perf_counter() + self._wait_timeout_s
        generation = self._mode_generation
        # Off-target speeds of the last complete reading, and the error of the
        # last incomplete one, to name the motor at a timeout.
        missed: dict[int, float] | None = None
        unanswered: FeedbackTimeoutError | None = None

        while True:
            self._raise_if_faulted()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            if generation != self._mode_generation:
                raise RuntimeError(
                    "Actuation mode changed while waiting for target."
                )
            try:
                feedback = self._get_feedback()
            except FeedbackTimeoutError as exc:
                # A missing reply is polled again until the deadline.
                unanswered = exc
                time.sleep(_WAIT_POLL_S)
                continue
            if generation != self._mode_generation:
                raise RuntimeError(
                    "Actuation mode changed while waiting for target."
                )
            self._raise_if_faulted()
            missed = self._off_target(feedback, targets, tolerance)
            if not missed:
                return
            time.sleep(_WAIT_POLL_S)

        if self.mode == "speed":
            reason = (
                str(unanswered or "no feedback was read")
                if missed is None
                else "; ".join(
                    f"motor {mid} at {measured:.1f} RPM, "
                    f"target {targets[mid]:.1f} RPM"
                    for mid, measured in missed.items()
                )
            )
            raise TimeoutError(
                "MyActuator speed not reached within "
                f"{self._wait_timeout_s:.2f}s: {reason}"
            )
        self._episodic_logger.warning(
            "MyActuator wait=True timed out after "
            f"{self._wait_timeout_s:.2f}s before motors reached setpoint."
        )

    def _off_target(
        self,
        feedback: np.ndarray,
        targets: dict[int, float],
        tolerance: float,
    ) -> dict[int, float]:
        """Return the measurement of every addressed motor off its target.

        Args:
            feedback: Fresh feedback in feedback_motor_ids order.
            targets: Motor ID -> target in RPM, mA, or turns from encoder zero.
            tolerance: Fraction of each motor's max speed used as the
                "reached" band, at least 1 RPM: six steps of the 1 deg/s
                speed reading.

        Returns:
            Motor ID -> measurement, in target units, outside its band.
        """
        missed: dict[int, float] = {}
        for idx, mid in enumerate(self.feedback_motor_ids):
            if mid not in targets:
                continue
            measured = feedback[idx]
            if self.mode == "position":
                measured = self._last_position[mid] / 360.0
                band = self._position_tolerance[mid]
            elif self.mode == "current":
                band = max(10.0, 0.01 * self._max_current[mid])
            else:
                band = max(tolerance * self._max_speed[mid], 1.0)
            if abs(measured - targets[mid]) > band:
                missed[mid] = float(measured)
        return missed

    # ------------------------------------------------------------------ #
    # Feedback
    # ------------------------------------------------------------------ #
    @synchronized
    def get_feedback(self, *, require_fresh: bool = False) -> np.ndarray:
        """Return feedback in the configured mode for all selected motors.

        Args:
            require_fresh: Propagate read errors. By default, a failed
                read returns the last complete sample if one exists.

        Returns:
            Feedback in feedback_motor_ids order and public mode units.

        Raises:
            FeedbackTimeoutError: If no complete sample is available.
            RuntimeError: If fresh feedback is required and CAN is closed.
        """
        feedback = super().get_feedback(require_fresh=require_fresh)
        if feedback.shape != (len(self.feedback_motor_ids),):
            raise FeedbackTimeoutError(
                "MyActuator has no complete feedback sample; "
                "all selected feedback motors must reply before startup."
            )
        return feedback

    @synchronized
    def _get_feedback(self) -> np.ndarray:
        """Read fresh RPM, mA or turns from encoder zero, according to mode.

        Condition.wait_for releases the shared RLock while waiting, including
        when called from apply(wait=True).

        Returns:
            Feedback in RPM, mA, or revolutions from encoder zero, modulo
            one turn.

        Raises:
            RuntimeError: If the CAN channel is closed.
            FeedbackTimeoutError: If any motor does not reply within
                read_timeout_ms, or the mode changes.
        """
        if self._closed:
            raise RuntimeError("MyActuator CAN channel is closed.")
        mode = self.mode
        generation = self._mode_generation
        timestamps = (
            self._last_position_ts
            if mode == "position"
            else self._last_feedback_ts
        )
        requested_at: dict[int, int] = {}
        for mid in self.feedback_motor_ids:
            try:
                request = (
                    MyActuatorReadPositionCommand(mid)
                    if mode == "position"
                    else MyActuatorReadStatusCommand(mid)
                )
                frame = _Frame(id_=tx_id(mid), data=request.to_bytes(), dlc=8)
                # Same channel clock and timer scale as Frame.timestamp.
                timestamp = self._ch.readTimer()
                self._ch.write(frame)
                requested_at[mid] = timestamp
            except Exception as exc:
                self._episodic_logger.warning(
                    f"Status request failed for motor {mid}: {exc}"
                )

        def is_fresh(mid: int) -> bool:
            """Return whether the motor replied since its request."""
            if mid not in timestamps or mid not in requested_at:
                return False
            # CANlib timestamps wrap at 32 bits; readTimer() may be signed.
            # Modular ordering assumes replies are less than half a timer
            # cycle apart. Equal ticks are indistinguishable at this scale.
            elapsed = (timestamps[mid] - requested_at[mid]) & 0xFFFFFFFF
            return elapsed < 0x80000000

        with self._fb_condition:
            complete = self._fb_condition.wait_for(
                lambda: (
                    generation != self._mode_generation
                    or all(is_fresh(mid) for mid in self.feedback_motor_ids)
                ),
                timeout=self.read_timeout_ms / 1000.0,
            )
            if not complete:
                missing = [
                    mid for mid in self.feedback_motor_ids if not is_fresh(mid)
                ]
                raise FeedbackTimeoutError(
                    "MyActuator feedback timed out after "
                    f"{self.read_timeout_ms}ms "
                    f"waiting for motors {missing}."
                )
            if generation != self._mode_generation:
                raise FeedbackTimeoutError(
                    "Actuation mode changed during feedback read."
                )
            if mode == "position":
                values = [
                    (self._last_position[mid] / 360.0) % 1.0
                    for mid in self.feedback_motor_ids
                ]
            elif mode == "current":
                values = [
                    self._last_feedback[mid].iq_a * 1000.0
                    for mid in self.feedback_motor_ids
                ]
            else:
                values = [
                    float(self._last_feedback[mid].speed_dps) / DEG_S_PER_RPM
                    for mid in self.feedback_motor_ids
                ]
        return np.array(values, dtype=float)

    # ------------------------------------------------------------------ #
    # Mode / lifecycle
    # ------------------------------------------------------------------ #
    @synchronized
    def set_mode(self, mode: str) -> None:
        """Select subsequent command/feedback units without issuing a target.

        Stop the old loop before changing units. The next apply() selects
        the physical loop through its CAN opcode.

        Args:
            mode: One of "speed", "current", or "position".

        Raises:
            ValueError: If the mode is invalid.
            RuntimeError: If the channel is closed or a motor cannot stop.
        """
        if mode not in ("speed", "current", "position"):
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for MyActuator."
            )
        if self._closed:
            raise RuntimeError("MyActuator CAN channel is closed.")
        if mode != self.mode:
            # Propagate failures: changing units is unsafe if the old command
            # could still be running. Attempt every motor before failing.
            self._send_emergency_stop(raise_errors=True)
            self.mode = mode
            self._mode_generation += 1
            self._fb_condition.notify_all()
            self._feedback = np.zeros(0)
            self._last_feedback_ts.clear()
            self._last_position_ts.clear()
            self._last_position.clear()
            self._position_revolution.clear()
        self._summary_logger.info(f"MyActuator mode: {mode}")

    @synchronized
    def stop(self) -> None:
        """Zero speed or current; halt without a target in position mode.

        This remains available after a bus fault.

        Raises:
            RuntimeError: If the channel is closed or a motor cannot stop.
        """
        self._summary_logger.info("Stopping MyActuator motors...")
        if self._closed:
            raise RuntimeError("MyActuator CAN channel is closed.")
        if self.mode in ("speed", "current"):
            self._send_commands([(mid, 0.0) for mid in self.motor_ids])
        else:
            self._send_emergency_stop(raise_errors=True)

    def _send_emergency_stop(self, *, raise_errors: bool = False) -> None:
        """Send 0x81 emergency stop to all motors.

        Attempts every motor even when a previous write or flush failed.

        Args:
            raise_errors: Raise after attempting all motors if a write fails.

        Raises:
            RuntimeError: If a stop fails and raise_errors is True.
        """
        first_error = None
        for motor_id in self.motor_ids:
            try:
                cmd = MyActuatorStopCommand(motor_id=motor_id)
                self._ch.write(
                    _Frame(id_=tx_id(motor_id), data=cmd.to_bytes(), dlc=8)
                )
                self._flush_tx()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                self._summary_logger.warning(
                    f"Emergency-stop write failed on motor {motor_id}; "
                    f"continuing with remaining motors: {exc}"
                )

        if first_error is not None and raise_errors:
            raise RuntimeError(
                "Could not stop every MyActuator motor."
            ) from first_error

    @synchronized
    def close(self) -> None:
        """Stop the RX thread, emergency-stop motors, release the channel.

        Shares the command lock with command and status-request writes so
        the channel cannot close during transmission. Feedback waiting does
        not hold that lock and remains bounded by ``read_timeout_ms``.
        Idempotent: safe to call more than once and from a context
        manager.
        The run lock is released only after the channel closes.
        """
        if self._closed:
            return
        self._closed = True

        self._rx_stop.set()
        rx_thread = getattr(self, "_rx_thread", None)
        if rx_thread is not None and rx_thread.is_alive():
            rx_thread.join(timeout=1.0)

        try:
            self._send_emergency_stop()
        except Exception:
            pass
        try:
            self._ch.busOff()
        except Exception:
            pass
        try:
            self._ch.close()
        except Exception:
            pass
        self._bus_lock.release()

    def __enter__(self) -> "ActuatorMyActuator":
        """Enter the runtime context (returns self)."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the CAN channel on context exit."""
        self.close()

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #
    @staticmethod
    def diagnose_missing_channels(
        sysfs_usb_root: str = "/sys/bus/usb/devices",
    ) -> str | None:
        """Explain why canlib sees no physical channels despite hardware.

        Inspects sysfs for Kvaser USB interfaces (vendor id 0bfd) and the
        driver each one is bound to. Returns an actionable message when an
        adapter is present but unusable by canlib -- most commonly because
        the in-kernel socketcan driver (``kvaser_usb``) claimed it before
        Kvaser's linuxcan driver (``mhydra``) could -- and ``None`` when
        there is nothing to explain (no adapter attached, in which case
        "no channels" is simply the truth). Never raises: a diagnosis
        failure must not break discovery.

        Args:
            sysfs_usb_root: USB sysfs directory (overridable for tests).

        Returns:
            Human-readable problem + fix message, or ``None``.
        """
        return diagnose_missing_channels(_canlib_module, sysfs_usb_root)

    @classmethod
    def _log_missing_channels(cls) -> None:
        """ERROR-log the no-channel diagnosis, once per process.

        Virtual channels do not prove that a physical adapter is available.
        A failure to open an existing physical channel (busy, permissions)
        is a different problem and must not imply a driver conflict.
        """
        if _no_channel_diagnosis_logged.is_set():
            return
        if _canlib_module is not None:
            try:
                if any(
                    not cls._is_virtual_channel(i)
                    for i in range(_canlib_module.getNumberOfChannels())
                ):
                    return
            except Exception:  # canlib itself broken: diagnose anyway
                pass
        msg = cls.diagnose_missing_channels()
        if msg is None:
            return
        _no_channel_diagnosis_logged.set()
        gg.get_logger(
            "flowgames.actuation.myactuator.hw",
            scope="flowgames.actuation.myactuator.hw",
        ).error(msg)

    @classmethod
    def detect_port(cls) -> list[str]:
        """Return no ports: this controller is addressed by CAN channel.

        Returns:
            Always empty; see :meth:`detect_channel`.
        """
        return []

    @staticmethod
    def _is_virtual_channel(channel: int) -> bool:
        """Return whether CANlib positively identifies a virtual channel."""
        try:
            cap = int(_canlib_module.ChannelData(channel).channel_cap)
            return bool(cap & _CHANNEL_CAP_VIRTUAL)
        except Exception:
            # Missing metadata must not falsely diagnose a driver conflict.
            return False

    @classmethod
    def detect_channel(cls) -> list[str]:
        """Detect physical Kvaser CAN channel indices.

        Virtual channels cannot reach motors and are excluded. When no
        physical channel is found but a Kvaser adapter is attached, an ERROR
        log explains why and what to run (see
        :meth:`diagnose_missing_channels`).

        Returns:
            List of channel index strings (e.g., ["0", "1"]).
        """
        try:
            n = _canlib_module.getNumberOfChannels()
        except Exception:
            cls._log_missing_channels()
            return []
        if n == 0:
            cls._log_missing_channels()
            return []

        physical: list[str] = []
        virtual: list[str] = []
        for i in range(n):
            is_virtual = cls._is_virtual_channel(i)
            (virtual if is_virtual else physical).append(str(i))
        if not physical:
            gg.get_logger(
                "flowgames.actuation.myactuator.hw",
                scope="flowgames.actuation.myactuator.hw",
            ).warning(
                "Only virtual Kvaser CAN channels detected: "
                + ", ".join(virtual)
                + "; these cannot communicate with physical motors."
            )
            cls._log_missing_channels()
        return physical

    @staticmethod
    def _drain_channel(ch: Any, duration_ms: int = 50, log: Any = None) -> None:
        """Discard frames already buffered on ``ch`` (best-effort, bounded).

        A freshly opened channel is normally empty, but draining first means
        a stale reply from a previous session can never be misattributed to
        the scan. Stops as soon as the buffer is empty (read times out) or
        the small budget elapses.

        ``CanNoMsg`` means the buffer is empty, which is the expected way to
        finish. Any other exception is a genuine read error: it also stops
        the drain, but it is reported rather than silently swallowed, since
        it means the channel is unhealthy before the scan even starts.

        Args:
            ch: Open canlib channel to drain.
            duration_ms: Upper bound on time spent draining.
            log: Optional logger used to report genuine read errors.
        """
        no_msg = _can_no_msg_type()
        deadline = time.perf_counter() + duration_ms / 1000.0
        while time.perf_counter() < deadline:
            try:
                ch.read(timeout=5)
            except no_msg:
                return  # Buffer empty -- drained.
            except Exception as exc:
                if log is not None:
                    log.warning(
                        f"scan_bus: CAN read error while draining the "
                        f"channel before scanning: {exc}"
                    )
                return

    @staticmethod
    def _log_silent_scan(
        log: Any,
        channel: int,
        bitrate: CanBitrate,
        tx_acked: bool | None,
        write_errors: int,
        error_frames: int,
        status: int | None,
    ) -> None:
        """Explain a scan that found nothing: dead bus vs merely quiet bus.

        On CAN, ANY powered, correctly wired node acknowledges every valid
        frame regardless of protocol. So probes that were never ACKed
        (``tx_acked`` False) pin the fault to the physical layer -- an
        ERROR with a wiring / termination / bitrate checklist, because
        "motors are powered" and "the scan heard nothing" can then both be
        true at once and nobody should burn an afternoon on that. Probes
        that WERE ACKed with nobody replying mean the bus is electrically
        fine and simply has no (reachable) MyActuator on it -- a WARNING.
        ``tx_acked`` None (no writeSync support, or nothing was ever
        written) stays inconclusive; only hard write failures are surfaced.
        """
        detail = f"{error_frames} bus-error frames seen"
        if status is not None:
            detail += f", controller status 0x{status:x}"
            if status & _STAT_ERROR_MASK:
                detail += " (error state)"
        if tx_acked is False:
            log.error(
                f"scan_bus: CAN bus fault on channel {channel} -- no probe "
                f"was ever acknowledged ({detail}). A powered, correctly "
                f"wired motor at {bitrate.value} would ACK every frame even "
                "without replying, so check the CAN_H/CAN_L wiring between "
                "the Kvaser and the motor chain, the 120 ohm termination "
                "at both bus ends, the shared ground, and that every node "
                f"runs at {bitrate.value}."
            )
        elif tx_acked:
            log.warning(
                f"scan_bus: the bus on channel {channel} is alive (probes "
                f"acknowledged, {detail}) but no MyActuator replied -- "
                "motor ids outside the scanned set, or a non-MyActuator "
                "device on the bus?"
            )
        if write_errors:
            log.warning(
                f"scan_bus: {write_errors} probe writes failed outright on "
                f"channel {channel} -- the channel went unusable mid-scan."
            )

    @staticmethod
    def _close_scan_channel(channel: Any) -> None:
        """Best-effort bus-off and close for a scan-owned channel.

        Args:
            channel: Open Kvaser channel handle owned by the discovery scan.
        """
        try:
            channel.busOff()
        except Exception:
            pass
        try:
            channel.close()
        except Exception:
            pass

    @classmethod
    def _open_scan_channel(
        cls,
        channel: int,
        bitrate: CanBitrate,
        log: Any,
    ) -> Any | None:
        """Open and configure a scan-owned channel, logging failures.

        Args:
            channel: Zero-based Kvaser channel index to open.
            bitrate: CAN bus bitrate to configure on the channel.
            log: Logger used to report channel setup failures.

        Returns:
            The bus-on channel handle, or ``None`` when setup fails.
        """
        if cls._is_virtual_channel(channel):
            log.warning(
                f"scan_bus: CAN channel {channel} is virtual and cannot "
                "communicate with physical motors; select a physical "
                "channel using `flowgames-myactuator channels`."
            )
            cls._log_missing_channels()
            return None
        handle = None
        try:
            handle = _canlib_module.openChannel(channel)
            handle.setBusParams(to_canlib_bitrate(bitrate))
            handle.busOn()
            return handle
        except Exception as error:
            log.warning(
                f"scan_bus could not open CAN channel {channel} "
                f"(returning no motors): {error}"
            )
            cls._log_missing_channels()
            if handle is not None:
                cls._close_scan_channel(handle)
            return None

    @staticmethod
    def _scan_error_frame_flag() -> int:
        """Return canlib's live error-frame flag or its documented fallback.

        Returns:
            The integer bit mask identifying CAN error frames.
        """
        message_flags = getattr(_canlib_module, "MessageFlag", None)
        if message_flags is None:
            return ERROR_FRAME_FLAG
        try:
            return int(message_flags.ERROR_FRAME)
        except Exception:
            return ERROR_FRAME_FLAG

    @staticmethod
    def _send_scan_probes(
        channel: Any,
        candidates: list[int],
        present: set[int],
        inter_frame_delay_s: float,
        evidence: _ScanEvidence,
    ) -> bool:
        """Send zero-speed probes for every candidate not yet discovered.

        Args:
            channel: Bus-on Kvaser channel used to transmit probes.
            candidates: Motor IDs included in this scan.
            present: Motor IDs already discovered in earlier rounds.
            inter_frame_delay_s: Delay between successful probe writes.
            evidence: Mutable scan diagnostics updated on write failures.

        Returns:
            Whether at least one probe was written successfully.
        """
        wrote_probe = False
        for motor_id in candidates:
            if motor_id in present:
                continue
            try:
                command = MyActuatorSpeedCommand(
                    motor_id=motor_id, speed_dps=0.0
                )
                channel.write(
                    _Frame(
                        id_=tx_id(motor_id),
                        data=command.to_bytes(),
                        dlc=8,
                    )
                )
                wrote_probe = True
            except Exception:
                evidence.write_errors += 1
                continue
            if inter_frame_delay_s > 0:
                time.sleep(inter_frame_delay_s)
        return wrote_probe

    @staticmethod
    def _sync_scan_writes(
        channel: Any, wrote_probe: bool, evidence: _ScanEvidence
    ) -> None:
        """Use TX completion as evidence that another CAN node acknowledged.

        Args:
            channel: Bus-on Kvaser channel whose writes may be synchronized.
            wrote_probe: Whether the current round queued a probe frame.
            evidence: Mutable scan diagnostics updated with acknowledgement
                evidence.
        """
        write_sync = getattr(channel, "writeSync", None)
        if not callable(write_sync) or not wrote_probe:
            return
        try:
            write_sync(50)
            evidence.tx_acked = True
        except Exception:
            if evidence.tx_acked is None:
                evidence.tx_acked = False

    @staticmethod
    def _collect_scan_replies(
        channel: Any,
        *,
        candidates: list[int],
        present: set[int],
        rx_to_motor: dict[int, int],
        reply_window_ms: int,
        error_frame_flag: int,
        no_message: type[BaseException],
        evidence: _ScanEvidence,
        log: Any,
        channel_index: int,
    ) -> None:
        """Collect matching status replies during one bounded scan window.

        Args:
            channel: Bus-on Kvaser channel used to receive replies.
            candidates: Motor IDs included in this scan.
            present: Mutable set populated with discovered motor IDs.
            rx_to_motor: Mapping from reply arbitration IDs to motor IDs.
            reply_window_ms: Maximum collection time for this round.
            error_frame_flag: Bit mask used to discard CAN error frames.
            no_message: Backend exception raised when no frame is available.
            evidence: Mutable scan diagnostics updated for receive failures.
            log: Logger used to report the first receive failures.
            channel_index: Kvaser channel index included in diagnostics.
        """
        deadline = time.perf_counter() + reply_window_ms / 1000.0
        while time.perf_counter() < deadline and len(present) < len(candidates):
            remaining = max(1, int((deadline - time.perf_counter()) * 1000))
            try:
                frame = channel.read(timeout=min(remaining, 20))
            except no_message:
                continue
            except Exception as error:
                evidence.read_errors += 1
                if evidence.read_errors <= 3:
                    log.warning(
                        f"scan_bus: CAN read error #{evidence.read_errors} "
                        f"while collecting replies on channel "
                        f"{channel_index}: {error}"
                    )
                continue
            if frame is None:
                continue
            if error_frame_flag and (
                getattr(frame, "flags", 0) & error_frame_flag
            ):
                evidence.error_frames += 1
                continue
            motor_id = rx_to_motor.get(frame.id)
            if (
                motor_id is not None
                and frame.dlc == 8
                and len(frame.data) >= 8
                and frame.data[0] in MyActuatorFeedback.REPLY_COMMAND_BYTES
            ):
                present.add(motor_id)

    @classmethod
    def _run_scan_rounds(
        cls,
        channel: Any,
        *,
        candidates: list[int],
        rounds: int,
        inter_frame_delay_s: float,
        reply_window_ms: int,
        error_frame_flag: int,
        log: Any,
        channel_index: int,
    ) -> tuple[set[int], _ScanEvidence]:
        """Run probe/collect rounds and return discovered IDs plus evidence.

        Args:
            channel: Bus-on Kvaser channel used for discovery.
            candidates: Motor IDs to probe.
            rounds: Maximum number of probe/collect rounds.
            inter_frame_delay_s: Delay between successful probe writes.
            reply_window_ms: Maximum reply-collection time per round.
            error_frame_flag: Bit mask used to discard CAN error frames.
            log: Logger passed to reply collection diagnostics.
            channel_index: Kvaser channel index included in diagnostics.

        Returns:
            The discovered motor IDs and accumulated bus evidence.
        """
        present: set[int] = set()
        evidence = _ScanEvidence()
        rx_to_motor = {rx_id(motor_id): motor_id for motor_id in candidates}
        no_message = _can_no_msg_type()
        for _ in range(max(1, rounds)):
            if len(present) >= len(candidates):
                break
            wrote_probe = cls._send_scan_probes(
                channel,
                candidates,
                present,
                inter_frame_delay_s,
                evidence,
            )
            cls._sync_scan_writes(channel, wrote_probe, evidence)
            cls._collect_scan_replies(
                channel,
                candidates=candidates,
                present=present,
                rx_to_motor=rx_to_motor,
                reply_window_ms=reply_window_ms,
                error_frame_flag=error_frame_flag,
                no_message=no_message,
                evidence=evidence,
                log=log,
                channel_index=channel_index,
            )
        return present, evidence

    @classmethod
    def scan_bus(
        cls,
        channel: int,
        bitrate: CanBitrate | None = None,
        ids: tuple[int, ...] | list[int] | range | None = None,
        rounds: int = 4,
        inter_frame_delay_s: float = 0.002,
        reply_window_ms: int = 120,
    ) -> list[int]:
        """Probe the CAN bus for responsive MyActuator motor IDs.

        Each round sends a zero-speed A2 command at every id not
        yet heard from, then collects matching A2 replies for a short
        window. Replies are tagged by their rx arbitration id, so the
        back-to-back probes never cross-talk. This changes motor setpoints:
        use an idle bus with no other controller commanding the motors.

        Multiple rounds are deliberate: a single command is unreliable on
        some firmware/bus combinations (the motor ignores the very first
        frame after the channel goes bus-on), which is exactly why the
        actuator's continuous stream gets replies but a one-shot probe does
        not. This is the discovery analogue of the CLI's startup burst, and
        it also recovers a motor that simply missed one round. Bus-error
        frames are filtered so they are never mistaken for a reply.

        .. warning::
            A zero-speed probe brakes a motor that a run is driving, and
            every process on the channel hears the probes and the replies.
            So the scan takes the operator lock on the channel
            (:class:`flowgames.can.CanBusLock`): it is refused during a
            FlowGames run, and keeps a run from starting while it probes.
            Use it for discovery *before* constructing the actuator.

        Args:
            channel: Kvaser CAN channel index.
            bitrate: Optional bitrate (defaults to 1 Mbit/s).
            ids: Candidate motor IDs to probe (defaults to 1..32).
            rounds: How many probe/collect passes to run (each re-probes
                only the ids not yet heard from).
            inter_frame_delay_s: Gap between probe writes in a round (helps
                some firmware/bus combinations keep up).
            reply_window_ms: How long to listen for replies after each
                round's probes.

        Returns:
            Sorted list of motor IDs that replied. An empty list means
            *either* no motor replied *or* the channel could not be opened
            (e.g. permissions / missing driver) -- the open failure is
            logged so the two cases are distinguishable in the logs.
            A silent scan is additionally classified from bus evidence
            (were probes ACKed? did error frames arrive?) and logged: a
            bus that never acknowledged a single probe is an ERROR with a
            wiring/termination/bitrate checklist, because ANY powered,
            correctly wired CAN node ACKs valid frames regardless of
            protocol -- see :meth:`_log_silent_scan`.

        Raises:
            CanBusBusyError: If a FlowGames run or another operator tool is
                using the channel; nothing is sent.
        """
        bitrate = bitrate if bitrate is not None else CanBitrate.RATE_1M
        candidates = list(ids if ids is not None else range(1, 33))
        if (
            isinstance(channel, bool)
            or not isinstance(channel, int)
            or channel < 0
        ):
            raise ValueError("channel must be a non-negative integer")
        if not candidates or any(
            isinstance(mid, bool)
            or not isinstance(mid, int)
            or not 1 <= mid <= 32
            for mid in candidates
        ):
            raise ValueError("scan IDs must be non-empty integers in 1..32")
        candidates = list(dict.fromkeys(candidates))
        if (
            isinstance(rounds, bool)
            or not isinstance(rounds, int)
            or rounds < 1
        ):
            raise ValueError("rounds must be a positive integer")
        if not math.isfinite(inter_frame_delay_s) or inter_frame_delay_s < 0:
            raise ValueError(
                "inter_frame_delay_s must be finite and non-negative"
            )
        if not math.isfinite(reply_window_ms) or reply_window_ms <= 0:
            raise ValueError("reply_window_ms must be finite and positive")
        log = gg.get_logger(
            "flowgames.actuation.myactuator.hw",
            scope="flowgames.actuation.myactuator.hw",
        )
        # A partial open (openChannel succeeds but setBusParams/busOn
        # raises) is closed by _open_scan_channel, so a failed scan never
        # leaks a handle, and the lock is released however the scan ends.
        with CanBusLock(channel, "operator"):
            scan_channel = cls._open_scan_channel(channel, bitrate, log)
            if scan_channel is None:
                return []

            present: set[int] = set()
            try:
                # Clear stale bus-error flags from a previous session, then drop
                # anything already buffered before the scan starts.
                try:
                    scan_channel.readStatus()
                except Exception:
                    pass
                cls._drain_channel(scan_channel, log=log)
                present, evidence = cls._run_scan_rounds(
                    scan_channel,
                    candidates=candidates,
                    rounds=rounds,
                    inter_frame_delay_s=inter_frame_delay_s,
                    reply_window_ms=reply_window_ms,
                    error_frame_flag=cls._scan_error_frame_flag(),
                    log=log,
                    channel_index=channel,
                )
                if not present:
                    end_status: int | None = None
                    try:
                        end_status = int(scan_channel.readStatus())
                    except Exception:
                        pass
                    cls._log_silent_scan(
                        log,
                        channel=channel,
                        bitrate=bitrate,
                        tx_acked=evidence.tx_acked,
                        write_errors=evidence.write_errors,
                        error_frames=evidence.error_frames,
                        status=end_status,
                    )
            finally:
                cls._close_scan_channel(scan_channel)
            return sorted(present)

    # ------------------------------------------------------------------ #
    # Loggers
    # ------------------------------------------------------------------ #
    def _set_loggers(self) -> None:
        """Resolve instance loggers (no module globals, no -O assert).

        Using instance attributes makes the actuator hermetic for tests
        and robust under ``python -O`` (where ``assert`` is stripped):
        there is always a real logger to write to.
        """
        general, episodic = self.get_loggers()
        if general is None or episodic is None:
            general = gg.get_logger(
                "flowgames.actuation.myactuator.hw",
                scope="flowgames.actuation.myactuator.hw",
                with_metrics=True,
            )
            episodic = general
        self._summary_logger: gg.GogglesLogger = general
        self._episodic_logger: gg.GogglesLogger = episodic
