"""A fake KSTX06plus joint bus for the KSTX06plus driver and tool tests.

``FakeKstx06PlusBus`` is a ``FakeChannel`` that answers like the joint
firmware: ``_DIAG_`` and ``_ACTIVE_`` switch a joint's mode and reply on its
type-3 ID, ``_SA_`` moves an active joint and is refused with ``_E1_`` by an
inactive one, and padded or unknown frames are refused too. Joints boot in
DIAG mode, as the real ones do.

In DIAG mode a joint also takes the operator tool's settings commands:
``_PARAM_`` sends its parameter dump as 8-byte frames; ``_CANID_`` and
``_CAN_`` answer ``_OK_`` (``_E2_`` for broadcast or an unknown bitrate
code), then the joint reboots at its new address, or onto a bitrate this
bus no longer hears. A joint in assembly mode streams ``_ADC_`` and takes
only ``_DIAG_``; an uncalibrated one streams ``_TP_`` instead of ``_AA_``.

Telemetry is pushed on events (bus-on, an accepted move, ``tick()``) rather
than on a clock, so a test can wait until the driver has handled every
frame sent so far. Each joint can be made silent, deaf, stuck, unable to
activate, unable to save, or made to lose frames of its dumps, to drive the
failure paths, and another sender can command a joint, to drive the
watchdogs. A command to the broadcast address reaches every joint, each
answering on its own reply ID, as the firmware's second acceptance filter
makes it.
"""

from __future__ import annotations

import struct
import threading
from collections.abc import Iterable
from dataclasses import dataclass

from flowgames.actuation.hw.kstx06plus.protocol import (
    ANGLE_TAG,
    ASSEMBLY_TAG,
    SET_ANGLE_TAG,
    UNCALIBRATED_TAG,
    Kstx06PlusActivateCommand,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusParametersCommand,
    Kstx06PlusReply,
    MessageType,
    arbitration_id,
    parse_arbitration_id,
)
from flowgames.can import CanBitrate
from tests.support.fake_canlib import EXT, FakeChannel, FakeFrame

# The address every joint obeys besides its own (the firmware's
# kBroadcastAddr).
BROADCAST_NODE = 255

# The firmware's bitrate codes, for _CAN_ and the dump's can_bitrate.
BITRATE_CODES = {
    CanBitrate.RATE_125K: 0,
    CanBitrate.RATE_250K: 1,
    CanBitrate.RATE_500K: 2,
    CanBitrate.RATE_1M: 3,
}

# A dump's settings in the firmware's order and units: a new joint's
# address and bitrate, which each joint's dump replaces with its own, and
# example values for the rest.
DUMP_VALUES = {
    "addr": "0x01",
    "ina219": "0x40",
    "dac_pivot": "2048",
    "rf_over_rin_milli": "4700",
    "iir_fc_milli_hz": "20000",
    "iir_enabled": "0",
    "pid_p_micro": "1000",
    "pid_i_micro": "0",
    "pid_d_micro": "0",
    "jiggle_band_milli_a": "150",
    "stall_milli_a": "900",
    "feedback_period_ms": "10",
    "can_addr": "0x01",
    "can_bitrate": "3",
    "adc_per_angle_milli": "91022",
    "angle_span_deg_milli": "12000",
    "deadband_deg_milli": "0",
    "deadband_hold_i": "0",
}

# The frames a dump loses on the way, as the load cell's did on the setup.
_LOST_DUMP_FRAMES = slice(14, 17)


@dataclass
class FakeJoint:
    """One joint's firmware state.

    Attributes:
        active: Whether the joint is in ACTIVE mode; it boots in DIAG.
        assembly: Whether the joint is in assembly mode: it streams
            ``_ADC_`` and takes only ``_DIAG_``.
        calibrated: Whether the joint has a calibration; without one it
            streams ``_TP_`` instead of ``_AA_``.
        angle_deg: Measured angle in the firmware's frame, before any
            direction sign.
        adc_count: Raw ADC count, streamed in ``_TP_`` and ``_ADC_``.
        bitrate: The joint's bitrate; it is heard, and hears, only when the
            bus runs at the same one.
        streams: Whether the joint sends telemetry.
        answers: Whether the joint replies to commands.
        follows: Whether an accepted ``_SA_`` moves the joint; a joint
            that does not still reports its angle, as a stuck one does.
        refuses_activation: Whether ``_ACTIVE_`` is refused with ``_E1_``,
            as in assembly mode.
        save_fails: Whether saving a setting fails: ``_CANID_`` and
            ``_CAN_`` answer ``_E1_`` and change nothing.
        garbled_dumps: How many of the next dumps lose frames on the way.
    """

    active: bool = False
    assembly: bool = False
    calibrated: bool = True
    angle_deg: float = 0.0
    adc_count: int = 2048
    bitrate: CanBitrate = CanBitrate.RATE_1M
    streams: bool = True
    answers: bool = True
    follows: bool = True
    refuses_activation: bool = False
    save_fails: bool = False
    garbled_dumps: int = 0


class FakeKstx06PlusBus(FakeChannel):
    """A fake channel whose joints answer like the KSTX06plus firmware."""

    def __init__(self, nodes: Iterable[int]) -> None:
        """Boot one DIAG-mode joint per node, on a 1 Mbit/s bus.

        Args:
            nodes: Joint node addresses on the bus.
        """
        super().__init__()
        self.bitrate = CanBitrate.RATE_1M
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
        """Send one telemetry frame from every streaming joint."""
        for node in list(self.joints):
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

    def dump_text(self, node: int) -> bytes:
        """The parameter dump ``node`` sends, as its firmware prints it.

        Args:
            node: A joint's node address.

        Returns:
            ``_P_BEG_``, one ``key=value`` line per setting, then ``_P_END``.
        """
        # Replacing a key keeps its place, so the firmware's order stays.
        values = DUMP_VALUES | {
            "addr": f"0x{node:02X}",
            "can_addr": f"0x{node:02X}",
            "can_bitrate": str(BITRATE_CODES[self.joints[node].bitrate]),
        }
        lines = "".join(f"{key}={value}\r\n" for key, value in values.items())
        return b"_P_BEG_" + lines.encode("ascii") + b"_P_END"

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
        """Hand a command to every joint it reaches; each one answers.

        A joint at another bitrate than the bus hears nothing.
        """
        if node == BROADCAST_NODE:
            reached = list(self.joints)
        else:
            reached = [node] if node in self.joints else []
        for target in reached:
            joint = self.joints[target]
            if joint.bitrate != self.bitrate:
                continue
            response = self._handle(target, joint, payload)
            if response is not None and joint.answers:
                self.reply(target, response)

    def _handle(
        self, node: int, joint: FakeJoint, data: bytes
    ) -> Kstx06PlusReply | None:
        """Apply one command to a joint and return the firmware's reply."""
        if joint.assembly:
            return self._handle_assembly(joint, data)
        if data == Kstx06PlusDiagnosticCommand().to_bytes():
            return self._enter_diagnostic(joint)
        if data == Kstx06PlusActivateCommand().to_bytes():
            return self._activate(joint)
        if joint.active:
            return self._handle_active(node, joint, data)
        return self._handle_diagnostic(node, joint, data)

    @staticmethod
    def _handle_assembly(joint: FakeJoint, data: bytes) -> Kstx06PlusReply:
        """Assembly mode takes only _DIAG_, its way out."""
        if data != Kstx06PlusDiagnosticCommand().to_bytes():
            return Kstx06PlusReply.E1
        joint.assembly = False
        return Kstx06PlusReply.OK

    @staticmethod
    def _enter_diagnostic(joint: FakeJoint) -> Kstx06PlusReply:
        """_DIAG_: _OK_ if the joint was active, _ACK_ if already braked."""
        if not joint.active:
            return Kstx06PlusReply.ACK
        joint.active = False
        return Kstx06PlusReply.OK

    @staticmethod
    def _activate(joint: FakeJoint) -> Kstx06PlusReply:
        """_ACTIVE_: refused while active, or by a joint that cannot."""
        if joint.active or joint.refuses_activation:
            return Kstx06PlusReply.E1
        joint.active = True
        return Kstx06PlusReply.OK

    def _handle_active(
        self, node: int, joint: FakeJoint, data: bytes
    ) -> Kstx06PlusReply | None:
        """Active mode takes _SA_, fire-and-forget: no reply, only telemetry."""
        if len(data) != 8 or not data.startswith(SET_ANGLE_TAG):
            return Kstx06PlusReply.E1
        angle = struct.unpack("<f", data[4:])[0]
        self.setpoints[node].append(angle)
        if joint.follows:
            joint.angle_deg = angle
        # A stuck joint still reports its angle; it just does not move.
        self._send_angle(node)
        return None

    def _handle_diagnostic(
        self, node: int, joint: FakeJoint, data: bytes
    ) -> Kstx06PlusReply | None:
        """Apply a DIAG-mode-only command: the dump and the settings."""
        if data == Kstx06PlusParametersCommand().to_bytes():
            self._send_dump(node, joint)
            return None
        if data.startswith(b"_CANID_"):
            return self._save_address(node, joint, data)
        if data.startswith(b"_CAN_"):
            return self._save_bitrate(joint, data)
        return Kstx06PlusReply.E1

    def _save_address(
        self, node: int, joint: FakeJoint, data: bytes
    ) -> Kstx06PlusReply:
        """_CANID_: the address is byte 7; broadcast is refused with _E2_."""
        if len(data) < 8:
            return Kstx06PlusReply.E1
        if data[7] == BROADCAST_NODE:
            return Kstx06PlusReply.E2
        if joint.save_fails:
            return Kstx06PlusReply.E1
        self._reboot_at(node, data[7])
        return Kstx06PlusReply.OK

    @staticmethod
    def _save_bitrate(joint: FakeJoint, data: bytes) -> Kstx06PlusReply:
        """_CAN_: the code is byte 5; an unknown code is refused with _E2_."""
        rates = {code: rate for rate, code in BITRATE_CODES.items()}
        if len(data) < 6:
            return Kstx06PlusReply.E1
        if data[5] not in rates:
            return Kstx06PlusReply.E2
        if joint.save_fails:
            return Kstx06PlusReply.E1
        joint.bitrate = rates[data[5]]
        return Kstx06PlusReply.OK

    def _reboot_at(self, node: int, address: int) -> None:
        """Move a joint to its new address, in DIAG mode, as a reboot does.

        Its ``_OK_`` still goes out from the old address: the firmware
        answers before it resets.
        """
        joint = self.joints.pop(node)
        joint.active = False
        self.joints[address] = joint
        self.setpoints[address] = self.setpoints.pop(node)

    def _send_dump(self, node: int, joint: FakeJoint) -> None:
        """Push a joint's parameter dump on its reply ID, 8 bytes a frame."""
        if not joint.answers:
            return
        text = self.dump_text(node)
        frames = [text[i : i + 8] for i in range(0, len(text), 8)]
        if joint.garbled_dumps > 0:
            joint.garbled_dumps -= 1
            del frames[_LOST_DUMP_FRAMES]
        for data in frames:
            self.push(
                FakeFrame(
                    id_=arbitration_id(MessageType.REPLY, node),
                    data=data,
                    dlc=len(data),
                    flags=EXT,
                )
            )

    def _send_angle(self, node: int) -> None:
        """Push one telemetry frame for ``node`` if it is heard streaming.

        ``_AA_`` from a calibrated joint, ``_TP_`` from an uncalibrated one,
        ``_ADC_`` in assembly mode.
        """
        joint = self.joints[node]
        if not joint.streams or joint.bitrate != self.bitrate:
            return
        if joint.assembly:
            data = ASSEMBLY_TAG + struct.pack("<H", joint.adc_count)
        elif not joint.calibrated:
            data = UNCALIBRATED_TAG + struct.pack("<H", joint.adc_count)
        else:
            data = ANGLE_TAG + struct.pack("<f", joint.angle_deg)
        self.push(
            FakeFrame(
                id_=arbitration_id(MessageType.TELEMETRY, node),
                data=data,
                dlc=len(data),
                flags=EXT,
            )
        )
