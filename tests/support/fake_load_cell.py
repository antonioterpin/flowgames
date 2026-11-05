"""A fake load cell (CAN node 108) for the load cell driver tests.

``FakeLoadCellBus`` is a ``FakeChannel`` that answers like the load cell
firmware: telemetry is lift then drag, two little-endian float32 in mN,
on the node's telemetry ID; ``_T_`` is answered with a bare ``Ack`` (or
``Nack``) on its reply ID, and every other command FlowGames sends with
``_OK_``, ``_E1_`` or ``_E2_``, as ``main.cpp`` does: the guided
calibration and its ``_CAL_`` pushes, the sign flips, the parameter dump,
a new address (taking effect at once, as after the node's reboot) and a
new bitrate. Every command the driver sends is recorded.

The node can also lose frames the way the setup's does, since its firmware
never resends a frame that lost arbitration: a tare's ``Ack``, or frames of
the parameter dump.

Telemetry is pushed on events (bus-on, ``send_reading()``, ``tick()``)
rather than on a clock, so a test can wait until the driver has handled
every frame sent so far. The node can be made silent, can refuse or ignore
a tare, can hold its tare reply until a test releases it, and another
sender can command it, to drive the driver's failure paths and watchdog.
"""

from __future__ import annotations

import math
import struct
import threading

from flowgames.loadcell.can.protocol import (
    CalibrationError,
    CalibrationStage,
    LoadCellReply,
    LoadCellTareCommand,
    MessageType,
    arbitration_id,
)
from tests.support.fake_canlib import EXT, FakeChannel, FakeFrame

LOAD_CELL_NODE = 108

_TARE = LoadCellTareCommand().to_bytes()
_OK = LoadCellReply.OK.value
_E1 = LoadCellReply.E1.value
_E2 = LoadCellReply.E2.value

# The firmware's MIN_CAL_MASS_GRAMS.
_MIN_PROOF_MASS_G = 0.1

# The stage each stage runs into without the operator (RunCalSequence), and
# the stage _LDA_ moves each prompt to (NextCalStageAfterAck).
_RUNS_INTO = {
    CalibrationStage.TARE_LIFT: CalibrationStage.PROMPT_LIFT,
    CalibrationStage.SAMPLE_LIFT: CalibrationStage.PROMPT_UNLOAD_DRAG,
    CalibrationStage.TARE_DRAG: CalibrationStage.PROMPT_DRAG,
    CalibrationStage.SAMPLE_DRAG: CalibrationStage.COMPUTE,
    CalibrationStage.COMPUTE: CalibrationStage.SAVE,
    CalibrationStage.SAVE: CalibrationStage.DONE,
}
_AFTER_PROMPT = {
    CalibrationStage.PROMPT_LIFT: CalibrationStage.SAMPLE_LIFT,
    CalibrationStage.PROMPT_UNLOAD_DRAG: CalibrationStage.TARE_DRAG,
    CalibrationStage.PROMPT_DRAG: CalibrationStage.SAMPLE_DRAG,
}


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
        # Whether commands other than _T_ are answered at all.
        self.answers = True
        # Reply-ID frames sent just before another command's answer.
        self.before_command_reply: list[bytes] = []
        # The prompt a calibration waits at, or None when none is running.
        self.calibration_stage: CalibrationStage | None = None
        # A calibration fails with this reason once it reaches this stage.
        self.calibration_failure: (
            tuple[CalibrationStage, CalibrationError] | None
        ) = None
        # A calibration goes quiet once it reaches this stage, as a node
        # that hung or lost power would.
        self.calibration_stalls_at: CalibrationStage | None = None
        # Saved settings, as the parameter dump reports them.
        self.negate_lift = False
        self.negate_drag = False
        self.bitrate_code = 3
        # The inverse matrix in grams per ADC count x1000, truncated to
        # whole numbers as the firmware's dump does: on the setup, all 0.
        self.inverse_milli: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.cal_mass_milli = 0
        # Whether the parameter dump ends with _P_END.
        self.dump_ends = True
        # How many of the next dumps lose frames 14 to 16, as on the setup.
        self.garbled_dumps = 0
        # A dump text to send instead of the settings, such as a broken one.
        self.dump_text: bytes | None = None
        # How many of the next tare answers are lost on the bus.
        self.lost_tare_answers = 0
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
        """Another sender, such as a CAN tool, commands the node on the bus.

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
        if payload == _TARE:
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
        if data == _TARE:
            self._answer_tare()
            return
        if not self.answers:
            return
        for extra in self.before_command_reply:
            self.reply(extra)
        self._answer(data)

    def _answer_tare(self) -> None:
        """Answer _T_: Nack during a calibration, else ``tare_reply``."""
        self.tare_received.set()
        for extra in self.before_tare_reply:
            self.reply(extra)
        if self.lost_tare_answers > 0:
            self.lost_tare_answers -= 1
            return
        if self.calibration_stage is not None:
            self.reply(LoadCellReply.NACK.value)
        elif self.tare_reply is not None:
            self.reply(self.tare_reply.value)

    # One branch per firmware command, as HandleCmdFrame has.
    def _answer(self, data: bytes) -> None:  # noqa: PLR0911, PLR0912
        """Answer any other command as HandleCmdFrame does."""
        running = self.calibration_stage is not None
        if data.startswith(b"_LD_") and len(data) == 8:
            (mass,) = struct.unpack("<f", data[4:])
            if running:
                self.reply(_E1)
            elif not math.isfinite(mass) or mass < _MIN_PROOF_MASS_G:
                self.reply(_E2)
            else:
                self.reply(_OK)
                self.cal_mass_milli = round(mass * 1000)
                self._run_calibration(CalibrationStage.TARE_LIFT)
            return
        if data == b"_LDA_":
            stage = self.calibration_stage
            if stage is None:
                self.reply(_E1)
                return
            self.reply(_OK)
            self._run_calibration(_AFTER_PROMPT[stage])
            return
        if data == b"_LDX_":
            if not running:
                self.reply(_E1)
                return
            self.calibration_stage = None
            self.reply(_OK)
            self.reply(b"_CAL_\xfe" + bytes([CalibrationError.ABORTED_BY_HOST]))
            return
        if data == b"_PARAM_":
            self._send_dump()
            return
        if running:
            self.reply(_E1)  # everything else is locked out meanwhile
            return
        if data[:4] in (b"_LN_", b"_DN_") and len(data) == 5:
            if data[4] > 1:
                self.reply(_E2)
                return
            if data[:4] == b"_LN_":
                self.negate_lift = bool(data[4])
            else:
                self.negate_drag = bool(data[4])
            self.reply(_OK)
            return
        if data.startswith(b"_CANID_") and len(data) == 8:
            if data[7] == 0xFF:
                self.reply(_E2)
                return
            self.reply(_OK)
            self.node = data[7]  # the node reboots at its new address
            return
        if data.startswith(b"_CAN_") and len(data) == 6:
            if data[5] > 3:
                self.reply(_E2)
                return
            self.reply(_OK)
            self.bitrate_code = data[5]
            return
        self.reply(_E1)

    def _run_calibration(self, stage: CalibrationStage) -> None:
        """Push each stage until a prompt, the end, or the planned failure."""
        while True:
            self.reply(b"_CAL_" + bytes([stage]))
            failure = self.calibration_failure
            if failure is not None and failure[0] is stage:
                self.calibration_stage = None
                self.reply(b"_CAL_\xfe" + bytes([failure[1]]))
                return
            if stage is self.calibration_stalls_at:
                self.calibration_stage = stage  # still running, but quiet
                return
            if stage.waits_for_operator:
                self.calibration_stage = stage
                return
            if stage is CalibrationStage.DONE:
                self.calibration_stage = None
                return
            stage = _RUNS_INTO[stage]

    def _send_dump(self) -> None:
        """Answer _PARAM_: the settings as text, in 8-byte frames."""
        ll, ld, dl, dd = self.inverse_milli
        negate_rows = int(self.negate_lift) | (int(self.negate_drag) << 1)
        text = (
            "_P_BEG_"
            f"can_addr=0x{self.node:02X}\r\n"
            f"can_bitrate={self.bitrate_code}\r\n"
            "gain_idx=5\r\n"
            "rate_idx=4\r\n"
            f"inv_ll_milli={ll}\r\n"
            f"inv_ld_milli={ld}\r\n"
            f"inv_dl_milli={dl}\r\n"
            f"inv_dd_milli={dd}\r\n"
            f"negate_rows={negate_rows}\r\n"
            f"cal_mass_milli={self.cal_mass_milli}\r\n"
            "raw_mode=0\r\n"
        ).encode() + (b"_P_END" if self.dump_ends else b"")
        if self.dump_text is not None:
            text = self.dump_text
        frames = [text[start : start + 8] for start in range(0, len(text), 8)]
        if self.garbled_dumps > 0:
            self.garbled_dumps -= 1
            frames = frames[:14] + frames[17:]  # lost on the setup, 2026-10-18
        for frame in frames:
            self.reply(frame)
