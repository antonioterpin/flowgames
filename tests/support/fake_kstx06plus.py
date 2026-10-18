"""A fake KSTX06plus joint bus for the KSTX06plus driver tests.

``FakeKstx06PlusBus`` is a ``FakeChannel`` that answers like the joint
firmware: ``_DIAG_`` and ``_ACTIVE_`` switch a joint's mode and reply on its
type-3 ID, ``_SA_`` moves an active joint and is refused with ``_E1_`` by an
inactive one, and padded or unknown frames are refused too. Joints boot in
DIAG mode, as the real ones do.

Telemetry is pushed on events (bus-on, an accepted move, ``tick()``) rather
than on a clock, so a test can wait until the driver has handled every
frame sent so far. Each joint can be made silent, deaf, stuck or unable to
activate, to drive the driver's failure paths, and another sender can
command a joint, to drive the driver's watchdog. A command to the broadcast
address reaches every joint, each answering on its own reply ID, as the
firmware's second acceptance filter makes it.
"""

from __future__ import annotations

import struct
import threading
from collections.abc import Iterable
from dataclasses import dataclass

from flowgames.actuation.hw.kstx06plus.protocol import (
    ANGLE_TAG,
    SET_ANGLE_TAG,
    Kstx06PlusActivateCommand,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusReply,
    MessageType,
    arbitration_id,
    parse_arbitration_id,
)
from tests.support.fake_canlib import EXT, FakeChannel, FakeFrame

# The address every joint obeys besides its own (the firmware's
# kBroadcastAddr).
BROADCAST_NODE = 255


@dataclass
class FakeJoint:
    """One joint's firmware state.

    Attributes:
        active: Whether the joint is in ACTIVE mode; it boots in DIAG.
        angle_deg: Measured angle in the firmware's frame, before any
            direction sign.
        streams: Whether the joint sends ``_AA_`` telemetry.
        answers: Whether the joint replies to commands.
        follows: Whether an accepted ``_SA_`` moves the joint.
        refuses_activation: Whether ``_ACTIVE_`` is refused with ``_E1_``,
            as in assembly mode.
    """

    active: bool = False
    angle_deg: float = 0.0
    streams: bool = True
    answers: bool = True
    follows: bool = True
    refuses_activation: bool = False


class FakeKstx06PlusBus(FakeChannel):
    """A fake channel whose joints answer like the KSTX06plus firmware."""

    def __init__(self, nodes: Iterable[int]) -> None:
        """Boot one DIAG-mode joint per node.

        Args:
            nodes: Joint node addresses on the bus.
        """
        super().__init__()
        self.joints = {node: FakeJoint() for node in nodes}
        self.setpoints: dict[int, list[float]] = {node: [] for node in nodes}
        self.replies: list[tuple[int, Kstx06PlusReply]] = []
        self._pushed = 0
        self._push_lock = threading.Lock()

    def push(self, frame: FakeFrame) -> None:
        """Enqueue a frame for the driver, counting it for ``wait_all_handled``.

        Args:
            frame: Frame the driver's RX thread will read.
        """
        with self._push_lock:
            self._pushed += 1
            super().push(frame)

    def wait_all_handled(self, timeout: float = 2.0) -> None:
        """Block until the driver has handled every frame pushed so far.

        Args:
            timeout: Upper bound on the wait, in seconds.
        """
        with self._push_lock:
            pushed = self._pushed
        if pushed:
            self.wait_frames_handled(pushed, timeout)

    def busOn(self) -> None:
        """Go bus-on; streaming joints are heard straight away."""
        super().busOn()
        self.tick()

    def tick(self) -> None:
        """Send one ``_AA_`` frame from every streaming joint."""
        for node in self.joints:
            self._send_angle(node)

    def reply(self, node: int, reply: Kstx06PlusReply) -> None:
        """Send a type-3 reply or unprompted notice, such as ``_OC_``.

        Args:
            node: Node the reply comes from; it need not be a joint.
            reply: Reply code to send.
        """
        self.replies.append((node, reply))
        self.push(
            FakeFrame(
                id_=arbitration_id(MessageType.REPLY, node),
                data=reply.value,
                dlc=len(reply.value),
                flags=EXT,
            )
        )

    def command_from_another_sender(self, node: int, payload: bytes) -> None:
        """Another sender, such as a CAN tool, commands ``node`` on the bus.

        Every handle on a channel hears the others' frames, so the driver
        reads the command itself; then the joint acts on it and answers, as
        it does the driver's own commands. Nothing is added to ``writes``,
        which holds the driver's frames only.

        Args:
            node: Node the command is addressed to; it need not be a joint.
                ``BROADCAST_NODE`` reaches every joint.
            payload: The command's exact payload.
        """
        self.push(
            FakeFrame(
                id_=arbitration_id(MessageType.COMMAND, node),
                data=payload,
                dlc=len(payload),
                flags=EXT,
            )
        )
        self._deliver(node, payload)

    def write(self, frame: FakeFrame) -> None:
        """Record a written frame, then answer it as the firmware would.

        Args:
            frame: Frame the driver wrote.
        """
        super().write(frame)
        message_type, node = parse_arbitration_id(frame.id)
        if message_type == MessageType.COMMAND:
            self._deliver(node, bytes(frame.data))

    def _deliver(self, node: int, payload: bytes) -> None:
        """Hand a command to every joint it reaches; each one answers."""
        if node == BROADCAST_NODE:
            reached = list(self.joints)
        else:
            reached = [node] if node in self.joints else []
        for target in reached:
            joint = self.joints[target]
            response = self._handle(target, joint, payload)
            if response is not None and joint.answers:
                self.reply(target, response)

    def _handle(
        self, node: int, joint: FakeJoint, data: bytes
    ) -> Kstx06PlusReply | None:
        """Apply one command to a joint and return the firmware's reply."""
        if data == Kstx06PlusDiagnosticCommand().to_bytes():
            if not joint.active:
                return Kstx06PlusReply.ACK
            joint.active = False
            return Kstx06PlusReply.OK
        if data == Kstx06PlusActivateCommand().to_bytes():
            if joint.active or joint.refuses_activation:
                return Kstx06PlusReply.E1
            joint.active = True
            return Kstx06PlusReply.OK
        if joint.active and len(data) == 8 and data.startswith(SET_ANGLE_TAG):
            # Active-mode _SA_ is fire-and-forget: no reply, only telemetry.
            angle = struct.unpack("<f", data[4:])[0]
            self.setpoints[node].append(angle)
            if joint.follows:
                joint.angle_deg = angle
                self._send_angle(node)
            return None
        return Kstx06PlusReply.E1

    def _send_angle(self, node: int) -> None:
        """Push one ``_AA_`` frame for ``node`` if it is streaming."""
        joint = self.joints[node]
        if not joint.streams:
            return
        self.push(
            FakeFrame(
                id_=arbitration_id(MessageType.TELEMETRY, node),
                data=ANGLE_TAG + struct.pack("<f", joint.angle_deg),
                dlc=8,
                flags=EXT,
            )
        )
