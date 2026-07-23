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
"""

import math
import threading
import time
from typing import Any

import goggles as gg
import numpy as np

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

from flowgames.actuation.actuator import ActuationCommand, Actuator
from flowgames.utils import synchronized

from .config import ActuatorConfigMyActuator
from .protocol import (
    CanBitrate,
    MyActuatorFeedback,
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
    to_canlib_bitrate,
    tx_id,
)

# Wire unit is deg/s; public interface uses RPM.  1 RPM = 360 deg / 60 s = 6
# deg/s.
_DEG_S_PER_RPM = 6.0

# Kvaser channel-capability bit marking a virtual (non-physical) channel. It
# lives in ``ChannelData.channel_cap`` -- NOT ``.channel_flags``, which only
# carries transient state (IS_OPEN, ...) and is 0 for an unopened channel, so
# reading the wrong field silently classifies every channel as physical. Value
# equals canlib ``ChannelCap.VIRTUAL`` (0x10000).
_CHANNEL_CAP_VIRTUAL = 0x00010000

# canlib ``MessageFlag.ERROR_FRAME``: set on bus-error frames surfaced by
# ``read()``. They are not motor replies and must be skipped while scanning.
# Hard-coding the documented value keeps the scan usable without resolving the
# enum; the live value is preferred when canlib is present (see ``scan_bus``).
_ERROR_FRAME_FLAG = 0x20

# Blocking timeout (ms) for each RX-thread ``ch.read`` call. Small so the
# thread reacts quickly to shutdown without busy-spinning.
_RX_READ_TIMEOUT_MS = 5

# Poll interval while ``wait=True`` blocks until motors reach setpoint.
_WAIT_POLL_S = 0.002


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
        self._ch = _canlib_module.openChannel(config.channel)
        self._ch.setBusParams(bitrate)
        self._ch.busOn()
        self._summary_logger.info("MyActuator CAN channel opened.")

        self._rx_thread = threading.Thread(
            target=self._rx_loop,
            name=f"myactuator-rx-{config.name}",
            daemon=True,
        )
        self._rx_thread.start()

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
        """
        command = self._remap_command(command)
        motors = [
            (mid, command[mid]) for mid in self.motor_ids if mid in command
        ]

        for motor_id, speed_normalized in motors:
            speed_rpm = speed_normalized * self._max_speed[motor_id]
            speed_dps = speed_rpm * _DEG_S_PER_RPM
            cmd_msg = MyActuatorSpeedCommand(
                motor_id=motor_id, speed_dps=speed_dps
            )
            self._ch.write(
                _Frame(id_=tx_id(motor_id), data=cmd_msg.to_bytes(), dlc=8)
            )
            self._flush_tx()
            if self.inter_frame_delay_s > 0:
                time.sleep(self.inter_frame_delay_s)

        if wait and motors:
            self._wait_until_reached(dict(motors))

        return {}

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
                        / _DEG_S_PER_RPM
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
        """Send zero-speed command to all motors."""
        self._summary_logger.info("Stopping MyActuator motors...")
        self.apply({mid: 0.0 for mid in self.motor_ids})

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
        concurrently with ``_apply_command`` / ``_get_feedback``.
        Idempotent: safe to call more than once and from a context
        manager.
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
        """Detect Kvaser CAN channel indices, physical channels first.

        Virtual / simulated Kvaser channels are returned *after* physical
        ones so a caller that picks ``ports[0]`` prefers a real
        interface.

        Returns:
            List of channel index strings (e.g., ["0", "1"]).
        """
        try:
            n = _canlib_module.getNumberOfChannels()
        except Exception:
            return []

        physical: list[str] = []
        virtual: list[str] = []
        for i in range(n):
            try:
                cap = int(_canlib_module.ChannelData(i).channel_cap)
                is_virtual = bool(cap & _CHANNEL_CAP_VIRTUAL)
            except Exception:
                is_virtual = False
            (virtual if is_virtual else physical).append(str(i))
        return physical + virtual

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
        back-to-back probes never cross-talk. Safe to call on a live bus
        (commanded speed is zero for every motor).

        Multiple rounds are deliberate: a single command is unreliable on
        some firmware/bus combinations (the motor ignores the very first
        frame after the channel goes bus-on), which is exactly why the
        actuator's continuous stream gets replies but a one-shot probe does
        not. This is the discovery analogue of the CLI's startup burst, and
        it also recovers a motor that simply missed one round. Bus-error
        frames are filtered so they are never mistaken for a reply.

        .. warning::
            Opens its **own** Kvaser channel. Kvaser channels are
            typically exclusive, so this must **not** be called while an
            :class:`ActuatorMyActuator` instance holds the same channel
            (the second open will fail). Use it for discovery *before*
            constructing the actuator.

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
            (e.g. busy / permissions / missing driver) -- the open failure
            is logged so the two cases are distinguishable in the logs.
        """
        if bitrate is None:
            bitrate = CanBitrate.RATE_1M
        if ids is None:
            ids = range(1, 33)
        candidates = list(ids)
        rx_to_motor = {rx_id(mid): mid for mid in candidates}

        log = gg.get_logger(
            "flowgames.actuation.hw.myactuator",
            scope="flowgames.actuation.hw.myactuator",
        )
        # Kvaser channels are typically exclusive, so a partial open
        # (openChannel succeeds but setBusParams/busOn raises) must not leak
        # the handle -- close it before returning, or the next scan / actuator
        # construction sees "channel busy". ``ch`` stays None until openChannel
        # returns so the cleanup only fires on a handle we actually acquired.
        ch = None
        try:
            ch = _canlib_module.openChannel(channel)
            ch.setBusParams(to_canlib_bitrate(bitrate))
            ch.busOn()
        except Exception as exc:
            log.warning(
                f"scan_bus could not open CAN channel {channel} "
                f"(returning no motors): {exc}"
            )
            if ch is not None:
                try:
                    ch.busOff()
                except Exception:
                    pass
                try:
                    ch.close()
                except Exception:
                    pass
            return []

        # Prefer the live canlib value; fall back to the documented constant
        # so the scan still filters error frames if the enum is unavailable.
        error_frame_flag = _ERROR_FRAME_FLAG
        msg_flag = getattr(_canlib_module, "MessageFlag", None)
        if msg_flag is not None:
            try:
                error_frame_flag = int(msg_flag.ERROR_FRAME)
            except Exception:
                pass

        # CanNoMsg is the expected "no reply yet" signal; anything else from
        # a read is a real fault and is counted/logged rather than ignored.
        no_msg = _can_no_msg_type()
        read_errors = 0

        present: set[int] = set()
        try:
            # Clear stale bus-error flags from a previous session, then drop
            # anything already buffered before the scan starts.
            try:
                ch.readStatus()
            except Exception:
                pass
            cls._drain_channel(ch, log=log)

            for _ in range(max(1, rounds)):
                if len(present) >= len(candidates):
                    break
                for mid in candidates:
                    if mid in present:
                        continue
                    try:
                        cmd = MyActuatorSpeedCommand(
                            motor_id=mid, speed_dps=0.0
                        )
                        ch.write(
                            _Frame(id_=tx_id(mid), data=cmd.to_bytes(), dlc=8)
                        )
                    except Exception:
                        continue
                    if inter_frame_delay_s > 0:
                        time.sleep(inter_frame_delay_s)
                write_sync = getattr(ch, "writeSync", None)
                if callable(write_sync):
                    try:
                        write_sync(50)
                    except Exception:
                        pass

                deadline = time.perf_counter() + reply_window_ms / 1000.0
                while time.perf_counter() < deadline and len(present) < len(
                    candidates
                ):
                    remaining = max(
                        1, int((deadline - time.perf_counter()) * 1000)
                    )
                    try:
                        f = ch.read(timeout=min(remaining, 20))
                    except no_msg:
                        continue  # No reply yet within this window.
                    except Exception as exc:
                        # A genuine read error is not "no reply". Keep
                        # scanning so one bad read cannot abort discovery,
                        # but surface it (rate-limited) instead of hiding it.
                        read_errors += 1
                        if read_errors <= 3:
                            log.warning(
                                f"scan_bus: CAN read error #{read_errors} "
                                f"while collecting replies on channel "
                                f"{channel}: {exc}"
                            )
                        continue
                    if f is None:
                        continue
                    if error_frame_flag and (
                        getattr(f, "flags", 0) & error_frame_flag
                    ):
                        continue
                    mid = rx_to_motor.get(f.id)
                    if (
                        mid is not None
                        and f.dlc == 8
                        and len(f.data) >= 8
                        and f.data[0] == MyActuatorFeedback.REPLY_COMMAND_BYTE
                    ):
                        present.add(mid)
        finally:
            try:
                ch.busOff()
            except Exception:
                pass
            try:
                ch.close()
            except Exception:
                pass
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
