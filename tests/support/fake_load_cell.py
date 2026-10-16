"""A fake load cell (CAN node 108) for the load cell driver tests.

``FakeLoadCellBus`` is a ``FakeChannel`` that answers like the load cell
firmware: telemetry is lift then drag, two little-endian float32 in mN,
on the node's telemetry ID; ``_T_`` is answered with a bare ``Ack`` (or
``Nack``) on its reply ID. Every command the driver sends is recorded.

Telemetry is pushed on events (bus-on, ``send_reading()``, ``tick()``)
rather than on a clock, so a test can wait until the driver has handled
every frame sent so far. The node can be made silent, can refuse or ignore
a tare, can hold its tare reply until a test releases it, and another
sender can command it, to drive the driver's failure paths and watchdog.
"""

from __future__ import annotations

import struct
import threading

from flowgames.loadcell.hw.protocol import (
    LoadCellReply,
    LoadCellTareCommand,
    MessageType,
    arbitration_id,
)
from tests.support.fake_canlib import EXT, FakeChannel, FakeFrame

LOAD_CELL_NODE = 108


class FakeLoadCellBus(FakeChannel):
    """A fake channel whose node 108 answers like the load cell firmware."""

    def __init__(self, node: int = LOAD_CELL_NODE) -> None:
        """Boot a streaming node reading zero on both channels.

        Args:
            node: The load cell's node address.
        """
        super().__init__()
        self.node = node
        self.lift_mn = 0.0
        self.drag_mn = 0.0
        self.streams = True
        # The tare's answer: Ack, Nack, or None for no answer at all.
        self.tare_reply: LoadCellReply | None = LoadCellReply.ACK
        # Reply-ID frames sent just before the tare's answer.
        self.before_tare_reply: list[bytes] = []
        self.commands: list[bytes] = []
        self.tare_received = threading.Event()
        self._holding_replies = False
        self._held: list[FakeFrame] = []
        self._pushed = 0
        self._push_lock = threading.Lock()

    # --- driving the node from a test ---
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
        """Go bus-on; a streaming node is heard straight away."""
        super().busOn()
        self.tick()

    def tick(self) -> None:
        """Send one telemetry frame with the current lift and drag."""
        if not self.streams:
            return
        self.push(
            FakeFrame(
                id_=arbitration_id(MessageType.TELEMETRY, self.node),
                data=struct.pack("<ff", self.lift_mn, self.drag_mn),
                dlc=8,
                flags=EXT,
            )
        )

    def send_reading(self, lift_mn: float, drag_mn: float) -> None:
        """Set lift and drag, in mN, and send them (NaN for a stale channel).

        Args:
            lift_mn: Lift to report.
            drag_mn: Drag to report.
        """
        self.lift_mn = lift_mn
        self.drag_mn = drag_mn
        self.tick()

    def reply(self, data: bytes) -> None:
        """Send one frame on the node's reply ID.

        Args:
            data: The reply's exact payload, such as ``b"Ack"`` or a
                ``_CAL_`` push.
        """
        frame = FakeFrame(
            id_=arbitration_id(MessageType.REPLY, self.node),
            data=data,
            dlc=len(data),
            flags=EXT,
        )
        if self._holding_replies:
            self._held.append(frame)
        else:
            self.push(frame)

    def hold_replies(self) -> None:
        """Keep replies back, as a node busy taring would, until released."""
        self._holding_replies = True

    def release_replies(self) -> None:
        """Send every held reply, then reply straight away again."""
        self._holding_replies = False
        held, self._held = self._held, []
        for frame in held:
            self.push(frame)

    def command_from_another_sender(self, payload: bytes) -> None:
        """Another sender on the bus commands the node, as ``can_ui`` might.

        Every handle on a channel hears the others' frames, so the driver
        reads the command itself; a tare is then answered as the driver's
        own would be. Nothing is added to ``writes`` or ``commands``, which
        hold the driver's frames only.

        Args:
            payload: The command's exact payload.
        """
        self.push(
            FakeFrame(
                id_=arbitration_id(MessageType.COMMAND, self.node),
                data=payload,
                dlc=len(payload),
                flags=EXT,
            )
        )
        if payload == LoadCellTareCommand().to_bytes():
            self.reply(LoadCellReply.ACK.value)

    # --- the driver's side ---
    def write(self, frame: FakeFrame) -> None:
        """Record a written frame, then answer it as the firmware would.

        Args:
            frame: Frame the driver wrote.
        """
        super().write(frame)
        if frame.id != arbitration_id(MessageType.COMMAND, self.node):
            return
        data = bytes(frame.data)
        self.commands.append(data)
        if data != LoadCellTareCommand().to_bytes():
            return
        self.tare_received.set()
        for extra in self.before_tare_reply:
            self.reply(extra)
        if self.tare_reply is not None:
            self.reply(self.tare_reply.value)
