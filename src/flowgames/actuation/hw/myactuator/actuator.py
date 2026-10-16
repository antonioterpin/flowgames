"""Actuator interface implementation for MyActuator L-series CAN motors.

Threading model
---------------
A dedicated daemon RX thread (:meth:`ActuatorMyActuator._rx_loop`)
continuously drains CAN replies and updates timestamped feedback. The
command path (:meth:`_apply_command`) only *writes* frames and never
blocks waiting for replies, so command throughput is bounded by the CAN
write time, not by motor reply latency -- this is what makes
high-frequency control possible.

Feedback freshness is tracked per motor: :meth:`_get_feedback` returns
``NaN`` for any motor that has not produced a fresh reply within
``config.feedback_stale_after_s`` so a disconnected / silent motor is
distinguishable from a genuinely stopped one.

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
from typing import Any

import goggles as gg
import numpy as np

from flowgames.actuation.actuator import ActuationCommand, Actuator
from flowgames.can import (
    ERROR_FRAME_FLAG,
    CanBitrate,
    CanBusLock,
    detect_channels,
    log_missing_channels,
    to_canlib_bitrate,
)
from flowgames.utils import synchronized

from .config import ActuatorConfigMyActuator
from .protocol import (
    CANID_CONFIG_ARB_ID,
    DEG_S_PER_RPM,
    MyActuatorFeedback,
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

# Blocking timeout (ms) for each RX-thread ``ch.read`` call. Small so the
# thread reacts quickly to shutdown without busy-spinning.
_RX_READ_TIMEOUT_MS = 5

# Poll interval while ``wait=True`` blocks until motors reach setpoint.
_WAIT_POLL_S = 0.002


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

    Supports closed-loop speed control (A2 command) for one or more motors
    on a shared CAN bus. The public interface uses RPM; the CAN wire format
    uses deg/s (0.01 deg/s per LSB). Feedback (speed, temperature, current,
    angle) is decoded by a background thread from motor replies.
    """

    hw: bool = True

    def __init__(self, config: ActuatorConfigMyActuator) -> None:
        """Initializes the MyActuator CAN actuator.

        Args:
            config: Configuration for the MyActuator actuator.

        Raises:
            ImportError: If the canlib package or Kvaser drivers are absent.
            ValueError: If the actuation mode is not 'speed'.
            CanBusBusyError: If an operator tool, such as the CLI or the
                dashboard's bus scan, holds the channel; nothing is sent.
        """
        super().__init__(config)

        if _canlib_module is None or _Frame is None:
            raise ImportError(
                "canlib (Kvaser driver) is required for ActuatorMyActuator "
                "but is not available on this machine."
            )

        if self.mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode '{self.mode}' for MyActuator. "
                "Only 'speed' mode is supported."
            )

        self.config = config
        # config.__post_init__ guarantees motor_ids is a non-None tuple and
        # max_actuation_speed a per-motor tuple, which the declared input types
        # (permissive for callers) do not capture.
        self.motor_ids: list[int] = list(
            config.motor_ids  # pyright: ignore[reportArgumentType]
        )
        self._max_speed: dict[int, float] = dict(
            zip(
                self.motor_ids,
                config.max_actuation_speed,  # pyright: ignore[reportArgumentType]
            )
        )
        self.inter_frame_delay_s = config.inter_frame_delay_s
        self.read_timeout_ms = config.read_timeout_ms
        self._feedback_stale_after_s = config.feedback_stale_after_s
        self._wait_timeout_s = config.wait_timeout_s

        self._last_feedback: dict[int, MyActuatorFeedback] = {}
        self._last_feedback_ts: dict[int, float] = {}
        self._fb_lock = threading.Lock()
        # A fault latched by the RX thread; guarded by ``_fb_lock``.
        self._fault: str | None = None
        self._rx_stop = threading.Event()
        self._closed = False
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
        self._summary_logger.info("MyActuator CAN channel opened.")

        self._rx_thread = threading.Thread(
            target=self._rx_loop,
            name=f"myactuator-rx-{config.name}",
            daemon=True,
        )
        self._rx_thread.start()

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
    def _rx_loop(self) -> None:
        """Continuously drain CAN replies into timestamped feedback state.

        Runs on a dedicated daemon thread. Only ``CanNoMsg`` (the read
        timeout) is treated as "nothing to do"; any other exception is a
        real bus/hardware error -- it is logged (rate-limited) and the
        loop backs off briefly instead of busy-spinning.
        """
        rx_to_motor = {rx_id(mid): mid for mid in self.motor_ids}
        tx_to_motor = {tx_id(mid): mid for mid in self.motor_ids}
        consecutive_errors = 0

        while not self._rx_stop.is_set():
            try:
                frame = self._ch.read(timeout=_RX_READ_TIMEOUT_MS)
            except self._CanNoMsg:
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
                or frame.dlc != 8
                or len(frame.data) < 8
                or frame.data[0] != MyActuatorFeedback.REPLY_COMMAND_BYTE
            ):
                continue

            try:
                feedback = MyActuatorFeedback.from_bytes(
                    motor_id=motor_id, data=bytes(frame.data)
                )
            except ValueError as exc:
                self._episodic_logger.warning(
                    f"Failed to decode A2 reply from motor {motor_id}: {exc}"
                )
                continue

            now = time.perf_counter()
            with self._fb_lock:
                self._last_feedback[motor_id] = feedback
                self._last_feedback_ts[motor_id] = now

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
        with self._fb_lock:
            first = self._fault is None
            if first:
                self._fault = fault
        if first:
            self._summary_logger.error(f"MyActuator fault: {fault}")

    # ------------------------------------------------------------------ #
    # Command path
    # ------------------------------------------------------------------ #
    def _remap_command(self, command: ActuationCommand) -> ActuationCommand:
        """Remap 0-based positional keys to CAN motor IDs when needed.

        Disambiguation rule (intentionally fixed, not guessed per-call):
        a command is treated as **motor-ID-keyed** iff *every* key is a
        configured motor ID; otherwise it is treated as **positional** and
        remapped through ``self.motor_ids``.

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
        if all(k in self.motor_ids for k in command):
            return command
        return {
            self.motor_ids[k]: v
            for k, v in command.items()
            if k < len(self.motor_ids)
        }

    @synchronized
    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Send A2 speed commands to motors (write-only, non-blocking).

        Converts normalized commands (RPM domain) to the wire unit
        (deg/s) and writes one frame per addressed motor. Replies are
        consumed asynchronously by the RX thread, so this method does not
        block on motor latency -- enabling high-frequency control.

        Args:
            command: Motor key -> normalized speed in [-1, 1]. Accepts
                CAN motor ID keys or 0-based positional indices.
            wait: If True, block (bounded by ``config.wait_timeout_s``)
                until every addressed motor's measured speed is within
                tolerance of its setpoint.

        Returns:
            An empty dict: hardware publishes nothing.

        Raises:
            RuntimeError: If a fault was latched; every later call raises
                too, so the controller ends the run with ``fatal()``.
        """
        with self._fb_lock:
            fault = self._fault
        if fault is not None:
            raise RuntimeError(f"MyActuator fault: {fault}")

        command = self._remap_command(command)
        motors = [
            (mid, command[mid]) for mid in self.motor_ids if mid in command
        ]
        self._send_speeds(motors)

        if wait and motors:
            self._wait_until_reached(dict(motors))

        return {}

    def _send_speeds(self, motors: list[tuple[int, float]]) -> None:
        """Writes one A2 speed frame per motor.

        Args:
            motors: (motor ID, normalized speed in [-1, 1]) pairs.
        """
        for motor_id, speed_normalized in motors:
            speed_rpm = speed_normalized * self._max_speed[motor_id]
            speed_dps = speed_rpm * DEG_S_PER_RPM
            cmd_msg = MyActuatorSpeedCommand(
                motor_id=motor_id, speed_dps=speed_dps
            )
            self._ch.write(
                _Frame(id_=tx_id(motor_id), data=cmd_msg.to_bytes(), dlc=8)
            )
            self._flush_tx()
            if self.inter_frame_delay_s > 0:
                time.sleep(self.inter_frame_delay_s)

    def _flush_tx(self, timeout_ms: int = 20) -> None:
        """Flush queued TX frames if the backend supports writeSync."""
        write_sync = getattr(self._ch, "writeSync", None)
        if callable(write_sync):
            write_sync(timeout_ms)

    def _wait_until_reached(
        self, motors: dict[int, float], tolerance: float = 0.05
    ) -> None:
        """Block until measured speed reaches setpoint, or timeout.

        Implements the base ``apply(wait=True)`` contract ("block until
        the actuator reaches the commanded state") rather than a fixed
        sleep. Bounded by ``config.wait_timeout_s``; a timeout is logged,
        not raised, so a single sluggish motor cannot wedge the control
        loop.

        Args:
            motors: Motor ID -> normalized setpoint in [-1, 1].
            tolerance: Fraction of each motor's max speed used as the
                "reached" band.
        """
        targets = {
            mid: norm * self._max_speed[mid] for mid, norm in motors.items()
        }
        deadline = time.perf_counter() + self._wait_timeout_s

        while time.perf_counter() < deadline:
            feedback = self._get_feedback()
            reached = True
            for idx, mid in enumerate(self.motor_ids):
                if mid not in targets:
                    continue
                measured = feedback[idx]
                band = tolerance * max(self._max_speed[mid], 1.0)
                if math.isnan(measured) or abs(measured - targets[mid]) > band:
                    reached = False
                    break
            if reached:
                return
            time.sleep(_WAIT_POLL_S)

        self._episodic_logger.warning(
            "MyActuator wait=True timed out after "
            f"{self._wait_timeout_s:.2f}s before motors reached setpoint."
        )

    # ------------------------------------------------------------------ #
    # Feedback
    # ------------------------------------------------------------------ #
    @synchronized
    def _get_feedback(self) -> np.ndarray:
        """Return latest per-motor speed in RPM, NaN if stale.

        A motor that has never replied, or whose last reply is older than
        ``config.feedback_stale_after_s``, is reported as ``NaN`` so a
        disconnected / silent motor is not mistaken for one that is
        commanded to (and actually at) zero speed.

        Returns:
            Speed in RPM for each configured motor, shape (n_motors,).
        """
        now = time.perf_counter()
        speeds: list[float] = []
        with self._fb_lock:
            for mid in self.motor_ids:
                ts = self._last_feedback_ts.get(mid)
                if ts is None or (now - ts) > self._feedback_stale_after_s:
                    speeds.append(float("nan"))
                else:
                    speeds.append(
                        float(self._last_feedback[mid].speed_dps)
                        / DEG_S_PER_RPM
                    )
        return np.array(speeds, dtype=float)

    # ------------------------------------------------------------------ #
    # Mode / lifecycle
    # ------------------------------------------------------------------ #
    def set_mode(self, mode: str) -> None:
        """Set the actuation mode.

        Args:
            mode: Actuation mode to set.

        Raises:
            ValueError: If mode is not 'speed'.
        """
        if mode != "speed":
            raise ValueError(
                f"Unsupported actuation mode '{mode}' for MyActuator. "
                "Only 'speed' mode is supported."
            )
        self._summary_logger.info("MyActuator mode: speed")

    @synchronized
    def stop(self) -> None:
        """Send zero-speed command to all motors, even after a fault."""
        self._summary_logger.info("Stopping MyActuator motors...")
        self._send_speeds([(mid, 0.0) for mid in self.motor_ids])

    def _send_emergency_stop(self) -> None:
        """Send 0x81 emergency stop to all motors.

        Aborts (with a single warning) on the first write failure rather
        than hammering a dead channel handle once per motor.
        """
        for motor_id in self.motor_ids:
            try:
                cmd = MyActuatorStopCommand(motor_id=motor_id)
                self._ch.write(
                    _Frame(id_=tx_id(motor_id), data=cmd.to_bytes(), dlc=8)
                )
                self._flush_tx()
                if self.inter_frame_delay_s > 0:
                    time.sleep(self.inter_frame_delay_s)
            except Exception as exc:
                self._summary_logger.warning(
                    f"Emergency-stop write failed on motor {motor_id}; "
                    f"aborting remaining stop frames: {exc}"
                )
                return

    @synchronized
    def close(self) -> None:
        """Stop the RX thread, emergency-stop motors, release the channel.

        Synchronized (shares the command lock) so it cannot run
        concurrently with ``_apply_command`` / ``_get_feedback``. The run
        lock is released last, once nothing more is sent. Idempotent: safe
        to call more than once and from a context manager.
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
    @classmethod
    def detect_port(cls) -> list[str]:
        """Return no ports: this controller is addressed by CAN channel.

        Returns:
            Always empty; see :meth:`detect_channel`.
        """
        return []

    @classmethod
    def detect_channel(cls) -> list[str]:
        """Detect Kvaser CAN channel indices, physical channels first.

        See :func:`flowgames.can.detect_channels`, run on this driver's
        canlib.

        Returns:
            List of channel index strings (e.g., ["0", "1"]).
        """
        return detect_channels(_canlib_module)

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
            log_missing_channels(_canlib_module)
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
                and frame.data[0] == MyActuatorFeedback.REPLY_COMMAND_BYTE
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

        Each round blasts a harmless zero-speed A2 command at every id not
        yet heard from, then collects matching A2 replies for a short
        window. Replies are tagged by their rx arbitration id, so the
        back-to-back probes never cross-talk.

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
        log = gg.get_logger(
            "flowgames.actuation.hw.myactuator",
            scope="flowgames.actuation.hw.myactuator",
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
                "flowgames.actuation.hw.myactuator",
                scope="flowgames.actuation.hw.myactuator",
                with_metrics=True,
            )
            episodic = general
        self._summary_logger: gg.GogglesLogger = general
        self._episodic_logger: gg.GogglesLogger = episodic
