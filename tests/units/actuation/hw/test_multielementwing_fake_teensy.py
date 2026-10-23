"""The fake Teensy speaks the multielementwing protocol like the firmware.

The driver tests trust ``tests/support/fake_teensy.py`` to answer like
the Teensy firmware. These tests pin that down with raw frames from
``protocol.py``, no driver involved: replies and status codes, the
test-driven control tick, blocking ``MOVE_TO`` / ``TARE``, and the
injected faults (refused targets, dropped frames, blocked steps).
"""

import math
import struct

import pytest
import serial

from flowgames.actuation.hw.multielementwing.protocol import (
    DETAIL_NONE,
    N_COORDS,
    PROTOCOL_VERSION,
    Ack,
    Flag,
    Frame,
    FrameParser,
    HelloAck,
    MsgType,
    Status,
    Telemetry,
    encode_frame,
    move_to,
    set_target,
    start_stream,
    tare,
)
from tests.support.fake_teensy import FakeTeensy

PERIOD_US = 20_000
MAX_STEP_DEG = 3.0
WATCHDOG_MS = 500


class _Host:
    """Raw-frame host: sends commands and collects every reply."""

    def __init__(self, fake: FakeTeensy) -> None:
        self.fake = fake
        self.parser = FrameParser()
        self.seq = 0

    def send(self, msg_type: int, payload: bytes = b"") -> int:
        self.seq += 1
        self.fake.write(encode_frame(msg_type, self.seq, payload))
        return self.seq

    def frames(self) -> list[Frame]:
        waiting = self.fake.in_waiting
        return self.parser.feed(self.fake.read(waiting)) if waiting else []

    def acks(self) -> list[Ack]:
        return [
            Ack.from_payload(f.payload)
            for f in self.frames()
            if f.msg_type == MsgType.ACK
        ]

    def ack(self, msg_type: int, payload: bytes = b"") -> Ack:
        seq = self.send(msg_type, payload)
        acks = self.acks()
        assert len(acks) == 1, "Every command must be answered by one ACK"
        assert acks[0].cmd_seq == seq, "The ACK must echo the command's seq"
        return acks[0]

    def telemetry(self) -> list[Telemetry]:
        return [
            Telemetry.from_payload(f.payload)
            for f in self.frames()
            if f.msg_type == MsgType.TELEMETRY
        ]

    def start(self) -> None:
        status = self.ack(
            MsgType.START_STREAM,
            start_stream(PERIOD_US, MAX_STEP_DEG, WATCHDOG_MS),
        ).status
        assert status == Status.OK, "START_STREAM with defaults must succeed"


def _pose(value: float = 0.5) -> list[float]:
    return [value] * N_COORDS


@pytest.fixture
def host() -> _Host:
    """A raw host on a fake Teensy that stands at 0.5 everywhere."""
    return _Host(FakeTeensy(initial_pose=_pose()))


def test_hello_reports_version_and_counts(host: _Host) -> None:
    """HELLO is answered by a HELLO_ACK with v1, 12 coords, 8 forces."""
    seq = host.send(MsgType.HELLO)
    (frame,) = host.frames()
    assert (
        frame.msg_type == MsgType.HELLO_ACK
    ), "HELLO must be answered by a HELLO_ACK"
    assert frame.seq == seq, "The HELLO_ACK must echo the HELLO's seq"
    reply = HelloAck.from_payload(frame.payload)
    assert (reply.version, reply.n_coords, reply.n_forces) == (
        PROTOCOL_VERSION,
        12,
        8,
    ), "The fake must report what the real firmware reports"


def test_hello_reply_is_configurable() -> None:
    """A test can make the fake report another version (driver must refuse)."""
    host = _Host(FakeTeensy(version=PROTOCOL_VERSION + 1))
    host.send(MsgType.HELLO)
    (frame,) = host.frames()
    assert (
        HelloAck.from_payload(frame.payload).version == PROTOCOL_VERSION + 1
    ), "The configured version must be reported"


def test_telemetry_only_while_streaming(host: _Host) -> None:
    """A tick sends one telemetry frame only after START_STREAM."""
    host.fake.tick()
    assert not host.telemetry(), "No telemetry may be sent before streaming"
    host.start()
    host.fake.tick(3)
    samples = host.telemetry()
    assert [s.tick for s in samples] == [0, 1, 2], "One frame per tick"
    assert all(
        Flag.STREAMING in s.flags for s in samples
    ), "Streaming telemetry must carry the STREAMING flag"
    assert (
        host.ack(MsgType.STOP_STREAM).status == Status.OK
    ), "STOP_STREAM must succeed"
    host.fake.tick()
    assert not host.telemetry(), "No telemetry may be sent after STOP_STREAM"


def test_set_target_needs_streaming(host: _Host) -> None:
    """SET_TARGET is refused with WRONG_STATE until the stream runs."""
    payload = set_target(_pose(0.6))
    assert (
        host.ack(MsgType.SET_TARGET, payload).status == Status.WRONG_STATE
    ), "SET_TARGET before START_STREAM must be WRONG_STATE"
    host.start()
    assert (
        host.ack(MsgType.SET_TARGET, payload).status == Status.OK
    ), "A feasible SET_TARGET while streaming must be OK"
    assert host.fake.target == pytest.approx(
        _pose(0.6)
    ), "An OK target must be stored"


def test_tick_is_rate_limited(host: _Host) -> None:
    """Each tick moves the pose at most max_step_deg toward the target."""
    host.start()
    host.ack(MsgType.SET_TARGET, set_target([0.5] * 11 + [1.0]))
    host.fake.tick()
    (sample,) = host.telemetry()
    step = MAX_STEP_DEG / host.fake.deg_per_coord
    assert sample.applied[11] == pytest.approx(
        0.5 + step, rel=1e-6
    ), "One tick must move exactly max_step_deg along the coordinate"
    assert Flag.MOVING in sample.flags, "Not there yet: MOVING must be set"
    host.fake.tick(100)
    last = host.telemetry()[-1]
    assert last.applied[11] == pytest.approx(
        1.0
    ), "The pose must reach the target"
    assert Flag.MOVING not in last.flags, "MOVING must clear at the target"


@pytest.mark.parametrize(
    ("value", "status"),
    [(float("nan"), Status.NOT_FINITE), (1.5, Status.OUT_OF_RANGE)],
)
def test_bad_coordinate_is_refused(
    host: _Host, value: float, status: Status
) -> None:
    """A NaN or out-of-range coordinate is refused with its index."""
    host.start()
    coords = _pose()
    coords[4] = value
    ack = host.ack(MsgType.SET_TARGET, struct.pack("<12f", *coords))
    assert (ack.status, ack.detail) == (
        status,
        4,
    ), "The status must name the problem and the detail its coordinate"
    assert host.fake.target == _pose(), "A refused target must not be stored"


def test_infeasible_target_is_refused_and_reported() -> None:
    """A target the predicate marks infeasible is refused and counted."""
    host = _Host(
        FakeTeensy(initial_pose=_pose(), infeasible=lambda c: c[0] > 0.9)
    )
    host.start()
    ack = host.ack(MsgType.SET_TARGET, set_target([1.0, *_pose()[1:]]))
    assert (
        ack.status == Status.INFEASIBLE_TARGET
    ), "The predicate must make the target infeasible"
    host.fake.tick()
    (sample,) = host.telemetry()
    assert (
        sample.last_status == Status.INFEASIBLE_TARGET
    ), "Telemetry must report the refused command's status"
    assert sample.rejected == 1, "Telemetry must count the refused command"
    assert sample.target == pytest.approx(
        _pose()
    ), "The setup must keep the previous target"


def test_check_target_and_ping_leave_last_status(host: _Host) -> None:
    """CHECK_TARGET and PING never overwrite last_status (fixed firmware)."""
    host.fake.infeasible = lambda c: c[0] > 0.9
    host.start()
    seq = host.send(MsgType.SET_TARGET, set_target([1.0, *_pose()[1:]]))
    host.frames()
    check = host.ack(MsgType.CHECK_TARGET, set_target(_pose(0.6)))
    assert check.status == Status.OK, "CHECK_TARGET must answer the question"
    host.ack(MsgType.PING)
    host.fake.tick()
    (sample,) = host.telemetry()
    assert (sample.last_cmd_seq, sample.last_status) == (
        seq,
        Status.INFEASIBLE_TARGET,
    ), "The refused SET_TARGET must still be visible in the telemetry"
    assert host.fake.target == _pose(), "CHECK_TARGET must not move anything"


def test_move_to_blocks_for_configured_ticks() -> None:
    """MOVE_TO answers after its ticks; no telemetry while it blocks."""
    fake = FakeTeensy(initial_pose=_pose(), move_to_ticks=2, move_to_detail=1)
    host = _Host(fake)
    host.start()
    seq = host.send(MsgType.MOVE_TO, move_to(_pose(0.3), 1.0, 20))
    fake.tick()
    assert not host.frames(), "Blocked: neither ACK nor telemetry yet"
    host.send(MsgType.PING)
    fake.tick()
    acks = host.acks()
    assert [(a.cmd_seq, a.status, a.detail) for a in acks] == [
        (seq, Status.OK, 1),
        (seq + 1, Status.OK, DETAIL_NONE),
    ], "MOVE_TO is answered after its ticks, then the queued PING"
    assert fake.applied == pytest.approx(_pose(0.3)), "MOVE_TO must arrive"
    assert fake.target == pytest.approx(
        _pose(0.3)
    ), "After MOVE_TO the target is the reached pose"
    fake.tick()
    assert host.telemetry(), "Telemetry must resume after MOVE_TO"


def test_move_to_can_hang(host: _Host) -> None:
    """With move_to_ticks=None, MOVE_TO is never answered (timeout tests)."""
    host.fake.move_to_ticks = None
    host.start()
    host.send(MsgType.MOVE_TO, move_to(_pose(0.3), 1.0, 20))
    host.fake.tick(50)
    assert not host.frames(), "A hanging MOVE_TO must send nothing"


def test_tare_checks_samples_and_sets_flag(host: _Host) -> None:
    """TARE refuses 0 samples and sets TARED after a good run."""
    assert (
        host.ack(MsgType.TARE, struct.pack("<H", 0)).status
        == Status.BAD_ARGUMENT
    ), "TARE with 0 samples must be BAD_ARGUMENT"
    host.start()
    assert (
        host.ack(MsgType.TARE, tare(500)).status == Status.OK
    ), "A valid TARE must succeed"
    host.fake.tick()
    (sample,) = host.telemetry()
    assert Flag.TARED in sample.flags, "Telemetry must show the setup is tared"


def test_drop_loses_frames_but_keeps_state(host: _Host) -> None:
    """A dropped ACK still applies the command; a dropped frame skips a tick."""
    host.start()
    host.fake.drop(MsgType.ACK, cmd_type=MsgType.SET_TARGET)
    host.send(MsgType.SET_TARGET, set_target(_pose(0.6)))
    assert not host.acks(), "The chosen ACK must be lost"
    assert host.fake.target == pytest.approx(
        _pose(0.6)
    ), "The command itself was executed"
    assert (
        host.ack(MsgType.SET_TARGET, set_target(_pose(0.6))).status == Status.OK
    ), "Only one ACK is dropped; the resend is answered"
    host.fake.drop(MsgType.TELEMETRY)
    host.fake.tick(2)
    assert [s.tick for s in host.telemetry()] == [
        1
    ], "The dropped telemetry frame is missing, the tick counter is not"


def test_blocked_step_drops_target(host: _Host) -> None:
    """A blocked step sets PATH_BLOCKED and drops the target to the pose."""
    host.start()
    host.ack(MsgType.SET_TARGET, set_target(_pose(0.6)))
    host.fake.block_next_step()
    host.fake.tick(2)
    blocked, after = host.telemetry()
    assert Flag.PATH_BLOCKED in blocked.flags, "A blocked step is flagged"
    assert (
        blocked.last_status == Status.INFEASIBLE_PATH
    ), "A blocked step is reported as INFEASIBLE_PATH"
    assert blocked.target == pytest.approx(
        _pose()
    ), "The target must drop to the applied pose"
    assert Flag.PATH_BLOCKED not in after.flags, "The block is one-shot"


def test_adc_error_gives_nan_forces(host: _Host) -> None:
    """With an ADC error, the tick sets ADC_ERROR and NaN forces."""
    host.start()
    host.fake.forces = [1.0] * 8
    host.fake.tick()
    host.fake.adc_error = True
    host.fake.tick()
    good, bad = host.telemetry()
    assert good.forces == pytest.approx([1.0] * 8), "Forces are sent as set"
    assert Flag.ADC_ERROR in bad.flags, "An ADC error must flag the tick"
    assert all(
        math.isnan(f) for f in bad.forces
    ), "An ADC error must send NaN forces"


def test_watchdog_freezes_target_until_host_returns(host: _Host) -> None:
    """A silent host trips the watchdog; the next command clears it."""
    host.start()
    host.ack(MsgType.SET_TARGET, set_target([0.5] * 11 + [1.0]))
    host.fake.tick(WATCHDOG_MS * 1000 // PERIOD_US + 2)
    last = host.telemetry()[-1]
    assert Flag.WATCHDOG in last.flags, "A silent host must trip the watchdog"
    assert last.target == pytest.approx(
        last.applied
    ), "The watchdog must freeze the target at the applied pose"
    host.ack(MsgType.PING)
    host.fake.tick()
    (sample,) = host.telemetry()
    assert Flag.WATCHDOG not in sample.flags, "A command clears the watchdog"


def test_unknown_command_and_bad_length(host: _Host) -> None:
    """Unknown types and wrong payload lengths get their status codes."""
    assert (
        host.ack(0x42).status == Status.UNKNOWN_COMMAND
    ), "An unknown type must be UNKNOWN_COMMAND"
    assert (
        host.ack(MsgType.SET_TARGET, b"\x00").status == Status.BAD_LENGTH
    ), "A short SET_TARGET payload must be BAD_LENGTH"


def test_read_waits_briefly_and_closed_port_raises() -> None:
    """An idle read returns no bytes; a closed port raises like pyserial."""
    fake = FakeTeensy(read_timeout_s=0.001)
    assert fake.read(4096) == b"", "An idle read must time out empty"
    fake.close()
    assert not fake.is_open, "close() must close the port"
    with pytest.raises(serial.SerialException, match="not open"):
        fake.read(1)
    with pytest.raises(serial.SerialException, match="not open"):
        fake.write(b"\x00")


def test_reopened_port_keeps_the_pose_and_drops_unread_replies() -> None:
    """After reopen the setup stands where it was; old replies are gone."""
    fake = FakeTeensy(initial_pose=[0.3] * N_COORDS)
    host = _Host(fake)
    host.send(MsgType.PING)
    fake.close()
    fake.reopen()
    assert fake.in_waiting == 0, "Replies nobody read must not survive"
    assert (
        host.ack(MsgType.PING).status == Status.OK
    ), "The reopened port must answer commands"
    assert fake.applied == pytest.approx(
        [0.3] * N_COORDS
    ), "Reopening the port must not move the setup"
