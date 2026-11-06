"""The simulated KSTX06plus: a twin of the joints that pushes the foil's shape.

In simulation the KSTX06plus is replaced by this twin. It takes the same
config and commands as the hardware driver and moves the same way: each
command sets a target, and every ``SETPOINT_PERIOD_S`` a tick thread steps
the joints' online trajectory generator toward their targets, together,
within each joint's velocity and acceleration limits; with the soft wall,
each tick's pose is kept within it. Its feedback is the angles sent, a
servo that tracks its setpoint perfectly.

The twin works in geometric degrees throughout, the kinematics' frame, so
it never applies the joints' direction signs; its config, shared with the
hardware, refuses any signs unlike the foil's mounting. It needs the
foil's 7 joints, 101 to 107 in order, since the geometry takes the angles
in joint order.

When the water channel is coupled, the twin tells it what shape the foil is:
the neutral foil as soon as it is built, then the foil at the new angles on
every tick that moves a joint. A still foil pushes nothing. What it pushes
for a pose is :func:`shape_payload`, which an offline search over poses
can call without a twin.
"""

import functools
import threading
import time
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from flowgames import settings
from flowgames.actuation.actuator import (
    ActuationCommand,
    Actuator,
)
from flowgames.actuation.hw.kstx06plus.actuator import SETPOINT_PERIOD_S
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    ActuatorConfigKstx06Plus,
)
from flowgames.actuation.shared import trajectory
from flowgames.actuation.shared.kstx06plus_actions import (
    JointActionMap,
    offset_target,
)
from flowgames.actuation.shared.kstx06plus_wall import SoftWall, step_pose
from flowgames.actuation.sim.ideal import ActuatorSim
from flowgames.sim_water_channel.rpc import ChannelStateClient

from .foil import N_JOINTS, foil_shape

# Upper bound on joining the tick thread when the twin stops.
_THREAD_JOIN_TIMEOUT_S = 1.0


class ActuatorSimKstx06Plus(ActuatorSim):
    """Simulated KSTX06plus joints, and the foil they shape.

    A normalized command ``u`` for joint ``i`` targets ``u *
    max_angle_deg[i]`` geometric degrees, as on the hardware.
    """

    def __init__(self, config: ActuatorConfigKstx06Plus) -> None:
        """Checks the joints against the foil, then starts at rest on neutral.

        Args:
            config: The KSTX06plus config, shared with the hardware driver.

        Raises:
            ValueError: If the config does not name the foil's 7 joints, in
                order.
        """
        super().__init__(config)
        self.config = config
        # config.__post_init__ guarantees per-joint tuples, which the declared
        # (caller-permissive) field types do not capture.
        self.joint_nodes = cast("tuple[int, ...]", config.joint_nodes)
        _check_joints(self.joint_nodes)
        self._max_angle_deg = cast("tuple[float, ...]", config.max_angle_deg)
        self._limits = [
            trajectory.MotionLimits(max_velocity=v, max_acceleration=a)
            for v, a in zip(
                cast("tuple[float, ...]", config.max_velocity_deg_s),
                cast("tuple[float, ...]", config.max_acceleration_deg_s2),
            )
        ]
        self._wait_timeout_s = config.wait_timeout_s

        # Shared with the tick thread; guarded by (and notified through)
        # ``_state``.
        self._state = threading.Condition()
        self._targets = [0.0] * N_JOINTS
        self._motion = [
            trajectory.MotionState(position=0.0, velocity=0.0)
        ] * N_JOINTS
        self._guarded_setpoints = (0.0,) * N_JOINTS
        self._stopped = False

        # The neutral foil, pushed before the tick starts so that no
        # command can overtake it.
        self._pushed_setpoints = (0.0,) * N_JOINTS
        self._push(self._pushed_setpoints)
        self._tick_stop = threading.Event()
        self._tick_thread = threading.Thread(
            target=self._tick_loop,
            name=f"kstx06plus-sim-{config.name}",
            daemon=True,
        )
        self._tick_thread.start()

    # ------------------------------------------------------------------ #
    # Command path
    # ------------------------------------------------------------------ #
    def apply(self, command: ActuationCommand, wait: bool = False) -> dict:
        """Sets new targets; the tick moves the joints and pushes the shape.

        Unlike ``ActuatorSim``, nothing is pushed per command: the foil's
        shape changes on the ticks that move it, not when a target is set.

        Args:
            command: Joint key -> normalized angle in [-1, 1].
            wait: If True, block (bounded by ``wait_timeout_s``) until every
                addressed joint has come to rest on its target.

        Returns:
            An empty dict, as the hardware driver returns.
        """
        return Actuator.apply(self, command, wait=wait)

    def _apply_command(
        self, command: ActuationCommand, wait: bool = False
    ) -> dict:
        """Stores new targets, in geometric degrees.

        Args:
            command: Joint key -> normalized angle in [-1, 1]. Keys are
                positions 0..6 or, when every key is a joint node, nodes;
                unlisted joints keep their targets unless the complete pose
                needs correction to satisfy the tip limit.
            wait: See :meth:`apply`.

        Returns:
            An empty dict.

        Raises:
            ValueError: If a key names no joint; then nothing is changed.
        """
        targets = self._to_targets(command)
        offsets = cast("tuple[float, ...]", self.config.offset_deg)
        displacements = cast(
            "tuple[float, ...]", self.config.max_displacement_deg
        )
        targets = {
            joint: offset_target(target, offsets[joint], displacements[joint])
            for joint, target in targets.items()
        }
        with self._state:
            if self._soft_wall is not None and targets:
                targets = self._fit_wall(self._soft_wall, targets)
            for joint, target in targets.items():
                self._targets[joint] = target
        if wait and targets:
            self._wait_until_landed(targets)
        return {}

    @functools.cached_property
    def _action_map(self) -> JointActionMap:
        """Use geometric joint order regardless of configured command order."""
        return JointActionMap(
            [
                self._max_angle_deg[self.joint_nodes.index(node)]
                for node in FOIL_JOINT_NODES
            ],
            action_mapping=self.config.action_mapping,
            wall_limit_mm=self.config.wall_limit_mm,
        )

    @functools.cached_property
    def _soft_wall(self) -> SoftWall | None:
        """The configured target-pose limit, shared with hardware."""
        config = cast(ActuatorConfigKstx06Plus, self.config)
        if config.wall_limit_mm is None:
            return None
        return SoftWall(
            config.name,
            config.wall_limit_mm,
            self._summary_logger,
            wall_violation=config.wall_violation,
            max_angle_deg=self._max_angle_deg,
        )

    def _fit_wall(
        self, wall: SoftWall, targets: dict[int, float]
    ) -> dict[int, float]:
        """Correct the complete target pose while holding the state lock.

        Called while holding ``_state`` so fitting and target updates
        are atomic. Complete the partial command with existing targets
        before correction.

        Args:
            wall: The twin's soft wall.
            targets: Joint position -> target, geometric degrees, for the
                joints the command names.

        Returns:
            Joint position -> target: the command's own when the pose fits,
            else every joint's corrected target.
        """
        nodes = self.joint_nodes
        completed = list(self._targets)
        for joint, target in targets.items():
            completed[joint] = target
        pose = [completed[nodes.index(node)] for node in FOIL_JOINT_NODES]
        fitted, factor = wall.fit(pose)
        if factor == 1.0:
            return targets
        return {
            nodes.index(node): float(angle)
            for node, angle in zip(FOIL_JOINT_NODES, fitted, strict=True)
        }

    def _to_targets(self, command: ActuationCommand) -> dict[int, float]:
        """Converts a normalized command to targets, keyed by joint position.

        A command is node-keyed iff every key is a joint node; otherwise
        each key is a position in ``joint_nodes``, as the hardware driver
        reads it. Every key is checked before any is used.

        Args:
            command: Joint key -> normalized angle in [-1, 1].

        Returns:
            Joint position -> target, geometric degrees.

        Raises:
            ValueError: If a key names no joint.
        """
        nodes = self.joint_nodes
        if all(key in nodes for key in command):
            by_joint = {
                nodes.index(key): value for key, value in command.items()
            }
        else:
            by_joint = {}
            for key, value in command.items():
                if not 0 <= key < len(nodes):
                    raise ValueError(
                        f"Command key {key} names no joint: use positions "
                        f"0..{len(nodes) - 1} or the joint nodes {nodes}."
                    )
                by_joint[key] = value
        if self.config.action_mapping == "sequential" and by_joint:
            if len(by_joint) != len(FOIL_JOINT_NODES):
                raise ValueError(
                    "Sequential actions must command every foil joint"
                )
            angles = self._action_map.decode(
                [by_joint[nodes.index(node)] for node in FOIL_JOINT_NODES]
            )
            return {
                nodes.index(node): float(angle)
                for node, angle in zip(FOIL_JOINT_NODES, angles, strict=True)
            }
        return {
            joint: value * self._max_angle_deg[joint]
            for joint, value in by_joint.items()
        }

    def _wait_until_landed(self, targets: dict[int, float]) -> None:
        """Blocks until each joint rests on its target, or the wait times out.

        A timeout is logged, not raised, as on the hardware.

        Args:
            targets: Joint position -> target, geometric degrees.
        """
        deadline = time.perf_counter() + self._wait_timeout_s
        with self._state:
            while not all(
                self._motion[joint]
                == trajectory.MotionState(position=target, velocity=0.0)
                for joint, target in targets.items()
            ):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    self._episodic_logger.warning(
                        "Simulated KSTX06plus wait=True timed out after "
                        f"{self._wait_timeout_s:.2f} s."
                    )
                    return
                self._state.wait(remaining)

    # ------------------------------------------------------------------ #
    # The tick
    # ------------------------------------------------------------------ #
    def _tick_loop(self) -> None:
        """Steps the joints once per setpoint period; pushes when one moved.

        Ticks are scheduled against a running deadline, as the hardware's
        TX thread is, so the motion does not drift; each tick is one
        generator step, the joints together, and its pose is kept within
        the soft wall, as on the hardware.
        """
        consecutive_errors = 0
        next_tick = time.perf_counter()
        while True:
            next_tick += SETPOINT_PERIOD_S
            now = time.perf_counter()
            next_tick = max(next_tick, now)
            if self._tick_stop.wait(next_tick - now):
                return
            with self._state:
                trajectory_states, guarded_setpoints = step_pose(
                    self._motion,
                    self._targets,
                    self._limits,
                    SETPOINT_PERIOD_S,
                    wall=self._soft_wall,
                )
                self._motion = list(trajectory_states)
                self._guarded_setpoints = guarded_setpoints
                self._state.notify_all()
            if guarded_setpoints == self._pushed_setpoints:
                continue
            try:
                self._push(guarded_setpoints)
                self._pushed_setpoints = guarded_setpoints
                consecutive_errors = 0
            except Exception as exc:  # the channel went away or failed
                consecutive_errors += 1
                if consecutive_errors <= 3 or consecutive_errors % 200 == 0:
                    self._episodic_logger.warning(
                        "Simulated KSTX06plus push error "
                        f"#{consecutive_errors}: {exc}"
                    )

    def _push(self, guarded_setpoints: tuple[float, ...]) -> None:
        """Pushes the guarded joint setpoints and foil shape to the channel.

        Does nothing when no channel is configured.

        Args:
            guarded_setpoints: The joint setpoints, in geometric degrees.
        """
        if settings.CHANNEL_RPC is None:
            return
        if self._channel_client is None:
            self._channel_client = ChannelStateClient(
                settings.CHANNEL_RPC, name=f"{self.config.name}_channel"
            )
        self._channel_client.set_actuators(
            {self.config.name: shape_payload(guarded_setpoints)}
        )

    # ------------------------------------------------------------------ #
    # Feedback, mode, lifecycle
    # ------------------------------------------------------------------ #
    def _get_feedback(self) -> np.ndarray:
        """Latest guarded joint setpoints, in geometric degrees, shape (7,)."""
        with self._state:
            return np.array(self._guarded_setpoints)

    def set_mode(self, mode: str) -> None:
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

    def stop(self) -> None:
        """Ramps every joint to 0 deg, then ends the tick. Idempotent.

        The neutral move is bounded by ``wait_timeout_s``, and pushed like
        any other, so the channel's last shape is the neutral foil.
        """
        if self._stopped:
            return
        self._stopped = True
        neutral = dict.fromkeys(range(N_JOINTS), 0.0)
        with self._state:
            self._targets = [0.0] * N_JOINTS
        self._wait_until_landed(neutral)
        self._tick_stop.set()
        self._tick_thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
        if self._channel_client is not None:
            self._channel_client.close()
            self._channel_client = None


def shape_payload(joint_angles_deg: Sequence[float]) -> dict[str, Any]:
    """What the twin pushes to the water channel for one pose.

    The shape is the foil geometry's at those angles, in plain lists the
    channel's RPC can carry.

    Args:
        joint_angles_deg: The seven joint angles, joint 1 first, in
            geometric degrees.

    Returns:
        ``{joint_angles_deg, chord_m, span_m, coordinates}``: the angles
        as given, the chord and span in m, the profile at unit chord.

    Raises:
        ValueError: If the angles are not 7 finite numbers.
    """
    shape = foil_shape(joint_angles_deg)
    return {
        "joint_angles_deg": list(joint_angles_deg),
        "chord_m": shape.chord_m,
        "span_m": shape.span_m,
        "coordinates": shape.coordinates.tolist(),
    }


def _check_joints(nodes: tuple[int, ...]) -> None:
    """Refuses joints that are not the foil's 7, in joint order.

    Args:
        nodes: The config's joint nodes.

    Raises:
        ValueError: If they are not nodes 101 to 107, in order.
    """
    if nodes != FOIL_JOINT_NODES:
        raise ValueError(
            f"The simulated foil has {N_JOINTS} joints, nodes "
            f"{FOIL_JOINT_NODES} in joint order, but the config names "
            f"{len(nodes)}: {nodes}."
        )
