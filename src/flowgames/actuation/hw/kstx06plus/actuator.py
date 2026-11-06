"""Actuator interface implementation for the KSTX06plus joints.

Threading model
---------------
Two daemon threads share the CAN channel. The RX thread
(:meth:`ActuatorKstx06Plus._rx_loop`) turns ``_AA_`` telemetry into
timestamped joint angles, collects the replies the startup handshake waits
for, and counts ``_OC_`` trips. A trip latches a fault under the ``stop``
policy or when a joint exceeds its configured trip limit. A refused command
also latches a fault. Once the joints are active, a fault starts a separate
thread that calls ``stop()``. It attempts a bounded return to neutral before
braking the joints. The TX thread
(:meth:`ActuatorKstx06Plus._tx_loop`) sends every commanded joint's next
setpoint as an ``_SA_`` frame once per ``SETPOINT_PERIOD_S``. ``apply()``
only stores targets; each tick, the online trajectory generator
(:mod:`flowgames.actuation.shared.trajectory`) steps every joint's setpoint
toward its target within that joint's velocity and acceleration limits,
however the targets jump, the joints together, at one pace. With the soft
wall, each tick's pose is kept within it too.

Lifecycle
---------
The joints boot in DIAG mode. Construction first takes the run lock on the
channel (:class:`flowgames.can.CanBusLock`), so no operator tool can use
the bus during the run; the KSTX06plus operator tool, which moves joints
through this driver, takes the operator lock instead. It then waits for
telemetry from every joint and sends ``_DIAG_`` (resetting a joint an
aborted session left active). Each joint's ``_ACTIVE_`` is followed at
once by an ``_SA_`` at its measured angle: an activated joint servos to
the last setpoint it received since boot, not to where it stands, and the
firmware handles a joint's commands in order. Each joint's generator then
starts at rest on that angle, and the TX thread streams it as the joint's
target until the joint is first commanded. ``stop()`` moves every joint to
0 deg, ends the stream and sends ``_DIAG_``, which turns each H-bridge
off. ``close()`` sends ``_DIAG_`` straight away if ``stop()`` never ran,
and releases the lock.

Watchdog
--------
The adapter never hands this handle its own frames, so a command on one of
the joints' command IDs, or on the broadcast address's, which every joint
obeys, was sent by another process or machine, such as another CAN
tool. The RX thread latches it as a fault naming the command and where
it went, which stops the run, or fails startup.
"""

import contextlib
import functools
import math
import re
import threading
import time
from typing import Any, cast

import numpy as np

from flowgames.actuation.actuator import (
    ActuationCommand,
    ActuationMode,
    Actuator,
)
from flowgames.actuation.shared import trajectory
from flowgames.actuation.shared.kstx06plus_actions import (
    JointActionMap,
    offset_target,
)
from flowgames.actuation.shared.kstx06plus_wall import SoftWall, step_pose
from flowgames.can import (
    EXTENDED_ID_FLAG,
    CanBusLock,
    CanBusRole,
    detect_channels,
    to_canlib_bitrate,
)
from flowgames.utils import synchronized

from .config import FOIL_JOINT_NODES, ActuatorConfigKstx06Plus
from .protocol import (
    ANGLE_TAG,
    BROADCAST_ADDRESS,
    Kstx06PlusActivateCommand,
    Kstx06PlusAngleTelemetry,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusReply,
    Kstx06PlusSetAngleCommand,
    MessageType,
    arbitration_id,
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

# Period of the setpoint stream: the joints' telemetry tick, so each joint
# receives one setpoint for each angle it reports.
SETPOINT_PERIOD_S = 0.01

# Blocking timeout (ms) for each RX-thread ``read`` call. Small so the
# thread reacts quickly to shutdown without busy-spinning.
_RX_READ_TIMEOUT_MS = 5

# Back-off after a real RX error, so a persistent one does not pin a core.
_RX_ERROR_BACKOFF_S = 0.05

# Upper bound on joining a background thread during shutdown.
_THREAD_JOIN_TIMEOUT_S = 1.0

_DIAG = Kstx06PlusDiagnosticCommand().to_bytes()
_ACTIVE = Kstx06PlusActivateCommand().to_bytes()

# Replies that complete each startup step. A joint already in DIAG mode
# answers _DIAG_ with _ACK_; one that was active answers _OK_.
_DIAG_ACCEPTED = frozenset({Kstx06PlusReply.OK, Kstx06PlusReply.ACK})
_ACTIVE_ACCEPTED = frozenset({Kstx06PlusReply.OK})

# The ASCII tag a command starts with, such as ``_SA_``, to name a command
# another sender sent.
_COMMAND_TAG = re.compile(rb"^_[A-Z0-9]+_")


class ActuatorKstx06Plus(Actuator):
    """Hardware actuator for the KSTX06plus position-controlled joints.

    A normalized command ``u`` for joint ``i`` targets ``u *
    max_angle_deg[i]`` degrees; the wire angle is that times
    ``joint_signs[i]``. Feedback reverses the sign, so commands and
    feedback share one geometric frame. The setpoints sent move toward each
    target within ``max_velocity_deg_s[i]`` and
    ``max_acceleration_deg_s2[i]``, the joints together.
    """

    hw: bool = True

    def __init__(
        self,
        config: ActuatorConfigKstx06Plus,
        *,
        lock_role: CanBusRole = "run",
    ) -> None:
        """Opens the CAN channel and activates every joint.

        Args:
            config: Configuration for the KSTX06plus joints.
            lock_role: "run" for a run; "operator" when the KSTX06plus
                operator tool drives the joints.

        Raises:
            ImportError: If the canlib package or Kvaser drivers are absent.
            ValueError: If the actuation mode is not 'position'.
            CanBusBusyError: If the lock for ``lock_role`` is refused: an
                operator tool holds the channel or, for the operator role,
                a run does; nothing is sent.
            RuntimeError: If a joint is silent, does not answer, or refuses
                to activate, or another sender commands a joint meanwhile.
                The channel is closed, every joint sent ``_DIAG_`` and the
                run lock released before the error propagates.
        """
        super().__init__(config)

        if _canlib_module is None or _Frame is None:
            raise ImportError(
                "canlib (Kvaser driver) is required for ActuatorKstx06Plus "
                "but is not available on this machine."
            )
        if self.mode != "position":
            raise ValueError(
                f"Unsupported actuation mode '{self.mode}'. "
                "KSTX06plus only supports 'position' mode."
            )

        self.config = config
        # config.__post_init__ guarantees per-joint tuples, which the declared
        # (caller-permissive) field types do not capture.
        self.joint_nodes = cast("tuple[int, ...]", config.joint_nodes)
        signs = cast("tuple[int, ...]", config.joint_signs)
        limits = cast("tuple[float, ...]", config.max_angle_deg)
        velocities = cast("tuple[float, ...]", config.max_velocity_deg_s)
        accelerations = cast(
            "tuple[float, ...]", config.max_acceleration_deg_s2
        )
        self._signs = dict(zip(self.joint_nodes, signs))
        self._max_angle_deg = dict(zip(self.joint_nodes, limits))
        self._motion_limits = {
            node: trajectory.MotionLimits(
                max_velocity=velocity, max_acceleration=acceleration
            )
            for node, velocity, acceleration in zip(
                self.joint_nodes, velocities, accelerations
            )
        }
        self._feedback_stale_after_s = config.feedback_stale_after_s
        self._wait_timeout_s = config.wait_timeout_s
        self._position_tolerance_deg = config.position_tolerance_deg
        self._startup_timeout_s = config.startup_timeout_s

        # Shared with the RX and TX threads; guarded by (and notified
        # through) ``_state``.
        self._state = threading.Condition()
        self._angles: dict[int, float] = {}
        self._angle_ts: dict[int, float] = {}
        # Each joint's target, in wire degrees: its measured angle at
        # activation until it is first commanded.
        self._targets: dict[int, float] = {}
        # Each joint's generator state: its last setpoint, in wire degrees,
        # and that setpoint's velocity. Seeded once the joints are active.
        self._motion: dict[int, trajectory.MotionState] = {}
        self._replies: dict[int, Kstx06PlusReply] = {}
        self._collecting_replies = False
        self._fault: str | None = None
        # Each joint's over-current trips this run, for its cap.
        self._trips: dict[int, int] = {}
        # Set once every joint is active; a fault then stops the foil.
        self._active = False
        self._fault_stop_thread: threading.Thread | None = None

        self._tx_lock = threading.Lock()
        self._rx_stop = threading.Event()
        self._tx_stop = threading.Event()
        self._stopped = False
        self._closed = False
        self._can_no_msg: type[BaseException] = _canlib_module.CanNoMsg

        self._summary_logger.info(
            f"Connecting to KSTX06plus on CAN channel {config.channel} "
            f"({config.bitrate.value}), joints: {self.joint_nodes}"
        )
        self._bus_lock = CanBusLock(config.channel, lock_role)
        self._ch = self._open_locked_channel(config.channel)
        try:
            self._ch.setBusParams(to_canlib_bitrate(config.bitrate))
            self._ch.busOn()
            self._rx_thread = threading.Thread(
                target=self._rx_loop,
                name=f"kstx06plus-rx-{config.name}",
                daemon=True,
            )
            self._rx_thread.start()
            self._tx_thread = threading.Thread(
                target=self._tx_loop,
                name=f"kstx06plus-tx-{config.name}",
                daemon=True,
            )
            self._tx_thread.start()
            self._activate_joints()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ #
    # Startup
    # ------------------------------------------------------------------ #
    def _open_locked_channel(self, channel: int) -> Any:
        """Takes the bus lock, then opens the channel.

        The lock comes first, so a driver refused the bus never touches it;
        the lock is released again if the channel will not open.

        Args:
            channel: The Kvaser channel index.

        Returns:
            The opened canlib channel.

        Raises:
            CanBusBusyError: If an operator tool holds the channel.
        """
        self._bus_lock.acquire()
        try:
            return _canlib_module.openChannel(channel)
        except BaseException:
            self._bus_lock.release()
            raise

    def _activate_joints(self) -> None:
        """Waits for every joint's telemetry, sends _DIAG_ and _ACTIVE_.

        Enable fault-triggered shutdown after activation.

        Each _ACTIVE_ is followed at once by an _SA_ at the joint's angle,
        measured while _DIAG_ holds it braked. Each joint's generator then
        starts at rest on that angle and targets it, so the TX thread holds
        the joint there until it is first commanded.

        Raises:
            RuntimeError: If a joint is silent, does not answer, or refuses,
                or another sender commands a joint meanwhile.
        """
        self._await_telemetry()
        self._raise_if_faulted()
        self._handshake(_DIAG, _DIAG_ACCEPTED, "_DIAG_")
        with self._state:
            hold = {node: self._angles[node] for node in self.joint_nodes}
        self._handshake(
            _ACTIVE,
            _ACTIVE_ACCEPTED,
            "_ACTIVE_",
            follow_up={
                node: Kstx06PlusSetAngleCommand(angle).to_bytes()
                for node, angle in hold.items()
            },
        )
        with self._state:
            self._motion = {
                node: trajectory.MotionState(position=angle, velocity=0.0)
                for node, angle in hold.items()
            }
            self._targets = dict(hold)
        self._summary_logger.info(
            f"KSTX06plus joints {self.joint_nodes} are active."
        )
        with self._state:
            self._active = True
            faulted = self._fault is not None
        # A fault latched while the joints were activating stops them too.
        if faulted:
            self._stop_on_fault()

    def _await_telemetry(self) -> None:
        """Blocks until every joint has sent an angle.

        Raises:
            RuntimeError: If a joint stays silent for the startup timeout.
        """
        deadline = time.perf_counter() + self._startup_timeout_s
        with self._state:
            while True:
                silent = [
                    n for n in self.joint_nodes if n not in self._angle_ts
                ]
                remaining = deadline - time.perf_counter()
                if not silent:
                    return
                if remaining <= 0:
                    raise RuntimeError(
                        f"No _AA_ telemetry from joint node(s) {silent} "
                        f"within {self._startup_timeout_s} s. Check the "
                        "joint nodes, the foil's power and the bitrate."
                    )
                self._state.wait(remaining)

    def _handshake(
        self,
        payload: bytes,
        accepted: frozenset[Kstx06PlusReply],
        name: str,
        follow_up: dict[int, bytes] | None = None,
    ) -> None:
        """Sends ``payload`` to every joint and checks each one's reply.

        Args:
            payload: Command frame payload to send.
            accepted: Replies that count as success.
            name: Command name, for error messages.
            follow_up: Node -> payload written to that joint straight after
                ``payload``, before the next joint's. A joint answers its
                commands in order, so any reply to it comes after the one
                checked here.

        Raises:
            RuntimeError: If a joint does not answer in time, or answers
                with a reply outside ``accepted``, or another sender
                commanded a joint (its reply could be mistaken for ours).
        """
        with self._state:
            self._replies.clear()
            self._collecting_replies = True
        try:
            for node in self.joint_nodes:
                self._write(node, payload)
                if follow_up is not None:
                    self._write(node, follow_up[node])
            replies = self._await_replies()
        finally:
            with self._state:
                self._collecting_replies = False

        self._raise_if_faulted()
        missing = [n for n in self.joint_nodes if n not in replies]
        if missing:
            raise RuntimeError(
                f"Joint node(s) {missing} did not answer {name} within "
                f"{self._startup_timeout_s} s."
            )
        for node in self.joint_nodes:
            if replies[node] not in accepted:
                raise RuntimeError(
                    f"Joint node {node} refused {name} with "
                    f"{replies[node].value.decode()} (already active, or in "
                    "assembly mode)."
                )

    def _await_replies(self) -> dict[int, Kstx06PlusReply]:
        """Waits until every joint replied, or the startup timeout passed.

        Returns:
            The first reply from each joint that answered.
        """
        deadline = time.perf_counter() + self._startup_timeout_s
        with self._state:
            while len(self._replies) < len(self.joint_nodes):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._state.wait(remaining)
            return dict(self._replies)

    # ------------------------------------------------------------------ #
    # Background RX
    # ------------------------------------------------------------------ #
    def _rx_loop(self) -> None:
        """Drains the bus into joint angles, handshake replies and faults.

        Frames from other nodes (the load cell, other drivers) and telemetry
        other than ``_AA_`` are ignored. A command to one of the joints, or
        to the broadcast address, was sent by another sender, since the
        adapter never hands this handle its own frames, and is latched as a
        fault. Only canlib's read timeout counts as "nothing to do"; any
        other exception is logged (rate-limited) and backed off from.
        """
        telemetry_ids = {
            arbitration_id(MessageType.TELEMETRY, n): n
            for n in self.joint_nodes
        }
        reply_ids = {
            arbitration_id(MessageType.REPLY, n): n for n in self.joint_nodes
        }
        command_ids = {
            arbitration_id(MessageType.COMMAND, n): f"joint node {n}"
            for n in self.joint_nodes
        }
        command_ids[arbitration_id(MessageType.COMMAND, BROADCAST_ADDRESS)] = (
            f"the broadcast address {BROADCAST_ADDRESS}, which every joint "
            "obeys"
        )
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
                        f"KSTX06plus RX error #{consecutive_errors}: {exc}"
                    )
                self._rx_stop.wait(_RX_ERROR_BACKOFF_S)
                continue

            consecutive_errors = 0
            data = bytes(frame.data)
            if frame.id in telemetry_ids:
                self._on_telemetry(telemetry_ids[frame.id], data)
            elif frame.id in reply_ids:
                self._on_reply(reply_ids[frame.id], data)
            elif frame.id in command_ids:
                self._on_another_senders_command(command_ids[frame.id], data)

    def _on_telemetry(self, node: int, data: bytes) -> None:
        """Records an ``_AA_`` angle; other telemetry tags are not used."""
        if not data.startswith(ANGLE_TAG):
            return
        try:
            telemetry = Kstx06PlusAngleTelemetry.from_bytes(data)
        except ValueError as exc:
            self._episodic_logger.warning(
                f"Malformed _AA_ from joint node {node}: {exc}"
            )
            return
        now = time.perf_counter()
        with self._state:
            self._angles[node] = telemetry.angle_deg
            self._angle_ts[node] = now
            self._state.notify_all()

    def _on_reply(self, node: int, data: bytes) -> None:
        """Routes a joint's reply to the handshake or the fault latch.

        ``_OC_`` is counted at any time, and is a fault unless the config
        carries on through it, up to each joint's cap. During a handshake
        every other reply is collected; outside one, ``_E1_`` means the
        joint is ignoring its setpoints, and ``_E0_`` only that a sensor is
        missing.
        """
        try:
            reply = decode_reply(data)
        except ValueError:
            self._episodic_logger.warning(
                f"Unknown reply {data!r} from joint node {node}."
            )
            return

        fault = None
        carried_on: int | None = None
        max_trips = self.config.max_overcurrent_trips
        with self._state:
            if reply is Kstx06PlusReply.OC:
                count = self._trips.get(node, 0) + 1
                self._trips[node] = count
                if self.config.on_overcurrent != "continue":
                    fault = (
                        f"Joint node {node} reported an over-current trip "
                        "(_OC_)."
                    )
                elif count > max_trips:
                    fault = (
                        f"Joint node {node} tripped over current {count} "
                        f"times, more than the {max_trips} allowed."
                    )
                else:
                    carried_on = count
            elif self._collecting_replies:
                self._replies.setdefault(node, reply)
            elif reply is Kstx06PlusReply.E1:
                fault = (
                    f"Joint node {node} refused a command (_E1_): it is "
                    "ignoring its setpoints."
                )
            if fault is not None and self._fault is None:
                self._fault = fault
            else:
                fault = None
            self._state.notify_all()

        if fault is not None:
            self._summary_logger.error(f"KSTX06plus fault: {fault}")
            self._stop_on_fault()
        elif carried_on is not None:
            self._summary_logger.warning(
                f"Over-current trip on joint node {node} ({carried_on} of "
                f"{max_trips} allowed): carrying on while its firmware brakes "
                "it until it cools."
            )
        elif reply is Kstx06PlusReply.E0:
            self._episodic_logger.warning(
                f"Joint node {node} reports a missing sensor (_E0_)."
            )

    def _on_another_senders_command(self, recipient: str, data: bytes) -> None:
        """Latches a fault: another sender commanded the joints.

        Args:
            recipient: Where the command went: one joint, or every joint
                through the broadcast address.
            data: The command's payload.
        """
        match = _COMMAND_TAG.match(data)
        command = match.group().decode() if match else repr(data)
        fault = (
            f"Another sender sent {command} to {recipient}. Close any other "
            "tool on the bus during a run."
        )
        with self._state:
            first = self._fault is None
            if first:
                self._fault = fault
            self._state.notify_all()
        if first:
            self._summary_logger.error(f"KSTX06plus fault: {fault}")
            self._stop_on_fault()

    def _stop_on_fault(self) -> None:
        """Schedule fault shutdown once, after joint activation.

        The RX thread must remain available while ``stop()`` waits for
        telemetry, so shutdown runs on a separate thread.
        """
        with self._state:
            if not self._active or self._fault_stop_thread is not None:
                return
            thread = threading.Thread(
                target=self._fault_stop,
                name=f"kstx06plus-fault-stop-{self.config.name}",
                daemon=True,
            )
            self._fault_stop_thread = thread
        thread.start()

    def _fault_stop(self) -> None:
        """Attempt a bounded return to neutral, then brake the joints."""
        self._summary_logger.warning(
            "Starting KSTX06plus fault shutdown: return to neutral, then brake."
        )
        try:
            self.stop()
        except Exception as error:
            self._summary_logger.error(
                f"KSTX06plus could not stop after the fault: {error}"
            )

    def _raise_if_faulted(self) -> None:
        """Raises the latched fault, if there is one.

        Raises:
            RuntimeError: If a fault was latched.
        """
        with self._state:
            fault = self._fault
        if fault is not None:
            raise RuntimeError(f"KSTX06plus fault: {fault}")

    # ------------------------------------------------------------------ #
    # Background TX
    # ------------------------------------------------------------------ #
    def _tx_loop(self) -> None:
        """Sends every active joint's next setpoint once per period.

        Ticks are scheduled against a running deadline rather than a sleep
        after each send, so the stream does not drift; after a stall it
        resumes on time instead of sending the missed ticks in a burst.
        Each tick is one generator step, so a stall delays the motion
        rather than speeding it up.
        """
        consecutive_errors = 0
        next_tick = time.perf_counter()
        while True:
            next_tick += SETPOINT_PERIOD_S
            now = time.perf_counter()
            next_tick = max(next_tick, now)
            if self._tx_stop.wait(next_tick - now):
                return
            with self._state:
                setpoints = self._next_setpoints()
            try:
                for node, angle in setpoints:
                    self._write(
                        node, Kstx06PlusSetAngleCommand(angle).to_bytes()
                    )
                consecutive_errors = 0
            except Exception as exc:  # real bus/hardware error
                consecutive_errors += 1
                if consecutive_errors <= 3 or consecutive_errors % 200 == 0:
                    self._episodic_logger.warning(
                        f"KSTX06plus TX error #{consecutive_errors}: {exc}"
                    )

    def _next_setpoints(self) -> list[tuple[int, float]]:
        """Advance active joints and return guarded wire setpoints.

        Called with ``_state`` held. Mounting signs convert wire angles to
        geometric angles for the shared clearance check.
        """
        nodes = sorted(self._targets)
        trajectory_states, guarded_setpoints = step_pose(
            [self._motion[node] for node in nodes],
            [self._targets[node] for node in nodes],
            [self._motion_limits[node] for node in nodes],
            SETPOINT_PERIOD_S,
            wall=self._soft_wall,
            joint_signs=[self._signs[node] for node in nodes],
        )
        self._motion.update(zip(nodes, trajectory_states, strict=True))
        self._state.notify_all()
        return list(zip(nodes, guarded_setpoints, strict=True))

    def _write(self, node: int, payload: bytes) -> None:
        """Writes one unpadded command frame to ``node``."""
        frame = _Frame(
            id_=arbitration_id(MessageType.COMMAND, node),
            data=payload,
            dlc=len(payload),
            flags=EXTENDED_ID_FLAG,
        )
        with self._tx_lock:
            self._ch.write(frame)

    # ------------------------------------------------------------------ #
    # Command path
    # ------------------------------------------------------------------ #
    def _to_targets(self, command: ActuationCommand) -> dict[int, float]:
        """Converts a normalized command to wire angles, keyed by node.

        A command is node-keyed iff every key is a joint node; otherwise
        each key is a position in ``joint_nodes`` (the controller sends
        actions as positions 0..n-1). Every key is checked before any is
        used, so a bad command changes nothing.

        Args:
            command: Joint key -> normalized angle in [-1, 1].

        Returns:
            Node -> wire angle in degrees, direction sign applied.

        Raises:
            ValueError: If a key names no joint.
        """
        nodes = self.joint_nodes
        if all(key in nodes for key in command):
            by_node = dict(command)
        else:
            by_node = {}
            for key, value in command.items():
                if not 0 <= key < len(nodes):
                    raise ValueError(
                        f"Command key {key} names no joint: use positions "
                        f"0..{len(nodes) - 1} or the joint nodes {nodes}."
                    )
                by_node[nodes[key]] = value
        if self.config.action_mapping == "sequential" and by_node:
            if set(by_node) != set(FOIL_JOINT_NODES):
                raise ValueError(
                    "Sequential actions must command every foil joint"
                )
            angles = self._action_map.decode(
                [by_node[node] for node in FOIL_JOINT_NODES]
            )
            return {
                node: float(angle) * self._signs[node]
                for node, angle in zip(FOIL_JOINT_NODES, angles, strict=True)
            }
        return {
            node: value * self._max_angle_deg[node] * self._signs[node]
            for node, value in by_node.items()
        }

    @synchronized
    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Stores new joint targets for the TX thread to stream.

        Args:
            command: Joint key -> normalized angle in [-1, 1]. Keys are
                positions 0..n-1 or joint nodes. Unlisted joints keep their
                targets unless the complete pose needs clearance correction.
            wait: If True, block (bounded by ``wait_timeout_s``) until every
                updated joint's setpoint has landed on its target and its
                measured angle is within ``position_tolerance_deg`` of it.

        Returns:
            An empty dict: hardware publishes nothing.

        Raises:
            RuntimeError: If a fault was latched; every later call raises
                too, so the controller ends the run with ``fatal()``.
            ValueError: If a key names no joint.
        """
        self._raise_if_faulted()

        targets = self._to_targets(command)
        offsets = cast("tuple[float, ...]", self.config.offset_deg)
        displacements = cast(
            "tuple[float, ...]", self.config.max_displacement_deg
        )
        for i, node in enumerate(self.joint_nodes):
            if node in targets:
                sign = self._signs[node]
                targets[node] = sign * offset_target(
                    sign * targets[node], offsets[i], displacements[i]
                )
        with self._state:
            if self._soft_wall is not None and targets:
                targets = self._fit_wall(self._soft_wall, targets)
            self._targets.update(targets)
        if wait and targets:
            self._wait_until_reached(targets)
        return {}

    @functools.cached_property
    def _action_map(self) -> JointActionMap:
        """Use geometric joint order regardless of configured command order."""
        return JointActionMap(
            [self._max_angle_deg[node] for node in FOIL_JOINT_NODES],
            action_mapping=self.config.action_mapping,
            wall_limit_mm=self.config.wall_limit_mm,
        )

    @functools.cached_property
    def _soft_wall(self) -> SoftWall | None:
        """The configured target-pose limit, if enabled."""
        if self.config.wall_limit_mm is None:
            return None
        return SoftWall(
            self.config.name,
            self.config.wall_limit_mm,
            self._summary_logger,
            wall_violation=self.config.wall_violation,
            max_angle_deg=[
                self._max_angle_deg[node] for node in FOIL_JOINT_NODES
            ],
        )

    def _fit_wall(
        self, wall: SoftWall, targets: dict[int, float]
    ) -> dict[int, float]:
        """Correct the complete target pose while holding the state lock.

        Called while holding ``_state`` so fitting and target updates
        are atomic. Complete the partial command with existing targets,
        then convert wire angles to geometric degrees before correction.

        Args:
            wall: The driver's soft wall.
            targets: Node -> wire angle, for the joints the command names.

        Returns:
            Node -> wire angle: the command's own targets when the pose
            fits, else every joint's corrected target.
        """
        wire = {**self._targets, **targets}
        pose = [wire[node] * self._signs[node] for node in FOIL_JOINT_NODES]
        fitted, factor = wall.fit(pose)
        if factor == 1.0:
            return targets
        return {
            node: float(angle) * self._signs[node]
            for node, angle in zip(FOIL_JOINT_NODES, fitted, strict=True)
        }

    def _wait_until_reached(self, targets: dict[int, float]) -> None:
        """Blocks until each joint is near its target, or the wait times out.

        A timeout is logged, not raised, so one sluggish joint cannot wedge
        the control loop. A joint with stale telemetry has not reached its
        target.

        Args:
            targets: Node -> wire angle in degrees.
        """
        deadline = time.perf_counter() + self._wait_timeout_s
        with self._state:
            while True:
                now = time.perf_counter()
                late = [
                    node
                    for node, angle in targets.items()
                    if not self._is_near(node, angle, now)
                ]
                remaining = deadline - now
                if not late:
                    return
                if remaining <= 0:
                    break
                self._state.wait(remaining)
        self._episodic_logger.warning(
            "KSTX06plus wait=True timed out after "
            f"{self._wait_timeout_s:.2f} s before joint node(s) {late} "
            "reached their targets."
        )

    def _is_near(self, node: int, angle: float, now: float) -> bool:
        """Whether ``node`` has settled on ``angle``.

        Its generator must have landed on the angle and stopped, so the
        setpoint is no longer moving, and its fresh measured angle must be
        within tolerance. Must be called with ``_state`` held.
        """
        landed = trajectory.MotionState(position=angle, velocity=0.0)
        if self._motion.get(node) != landed:
            return False
        ts = self._angle_ts.get(node)
        if ts is None or now - ts > self._feedback_stale_after_s:
            return False
        return abs(self._angles[node] - angle) <= self._position_tolerance_deg

    # ------------------------------------------------------------------ #
    # Feedback
    # ------------------------------------------------------------------ #
    def _get_feedback(self) -> np.ndarray:
        """Returns each joint's latest angle in degrees, NaN if stale.

        Not synchronized with the command path, so feedback keeps flowing
        while ``apply(wait=True)`` blocks.

        Returns:
            Geometric angle per joint (direction sign applied), shape
            (n_joints,).
        """
        now = time.perf_counter()
        angles: list[float] = []
        with self._state:
            for node in self.joint_nodes:
                ts = self._angle_ts.get(node)
                if ts is None or now - ts > self._feedback_stale_after_s:
                    angles.append(math.nan)
                else:
                    angles.append(self._angles[node] * self._signs[node])
        return np.array(angles, dtype=float)

    # ------------------------------------------------------------------ #
    # Mode / lifecycle
    # ------------------------------------------------------------------ #
    def set_mode(self, mode: ActuationMode) -> None:
        """Sets the actuation mode.

        Args:
            mode: Actuation mode to set.

        Raises:
            ValueError: If mode is not 'position'.
        """
        if mode != "position":
            raise ValueError(
                f"Unsupported actuation mode '{mode}'. "
                "KSTX06plus only supports 'position' mode."
            )
        self.mode = mode
        self._summary_logger.info("KSTX06plus mode: position")

    @synchronized
    def stop(self) -> None:
        """Moves every joint to 0 deg, ends the stream, then sends _DIAG_.

        Runs even with a latched fault. The neutral move is bounded by
        ``wait_timeout_s``; a joint that never gets there is still
        deactivated.
        """
        if self._stopped or self._closed:
            return
        self._summary_logger.info("Stopping KSTX06plus joints...")
        neutral = {node: 0.0 for node in self.joint_nodes}
        with self._state:
            self._targets.update(neutral)
        self._wait_until_reached(neutral)
        self._end_thread(self._tx_stop, self._tx_thread)
        self._deactivate_joints()
        self._stopped = True

    def _deactivate_joints(self) -> None:
        """Sends _DIAG_ to every joint, turning its H-bridge off.

        Every joint is tried even when a write fails, since each one left
        active keeps driving its motor; the failures are logged once.
        """
        failed: list[int] = []
        for node in self.joint_nodes:
            try:
                self._write(node, _DIAG)
            except Exception:
                failed.append(node)
        if failed:
            self._summary_logger.warning(
                f"_DIAG_ could not be sent to joint node(s) {failed}; they "
                "may still be active."
            )

    @staticmethod
    def _end_thread(
        stop_event: threading.Event, thread: threading.Thread | None
    ) -> None:
        """Signals a background thread to stop and joins it (bounded)."""
        stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)

    @synchronized
    def close(self) -> None:
        """Ends both threads, deactivates the joints, releases the channel.

        Sends _DIAG_ to every joint unless ``stop()`` already did: without
        the neutral move, this is the emergency stop. The run lock is
        released last, once nothing more is sent. Idempotent.
        """
        if self._closed:
            return
        self._closed = True

        self._end_thread(self._tx_stop, getattr(self, "_tx_thread", None))
        if not self._stopped:
            self._deactivate_joints()
        self._end_thread(self._rx_stop, getattr(self, "_rx_thread", None))
        with contextlib.suppress(Exception):
            self._ch.busOff()
        with contextlib.suppress(Exception):
            self._ch.close()
        self._bus_lock.release()

    def __enter__(self) -> "ActuatorKstx06Plus":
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
        """Return no ports: the joints are addressed by CAN channel.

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

    # ------------------------------------------------------------------ #
    # Loggers
    # ------------------------------------------------------------------ #
    def _set_loggers(self) -> None:
        """The base ``set_loggers`` already binds the instance loggers."""
