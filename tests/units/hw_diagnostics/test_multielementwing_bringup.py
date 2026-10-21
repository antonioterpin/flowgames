"""Tests for the multielementwing protocol bring-up diagnostic, no hardware.

``Link`` runs against a fake data port that answers each command frame and
a fake clock, so the reply matching, the timeout and the keepalive pings are
tested without a Teensy. ``stream_stats`` and ``candidate_poses`` need
neither. Every value the checks use comes from the committed
``configs/multielementwing_bench.yaml``.
"""

import io
import os
import struct
import sys
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import serial

from flowgames.actuation.hw.multielementwing.protocol import (
    DETAIL_NONE,
    Ack,
    Flag,
    Frame,
    FrameParser,
    HelloAck,
    MsgType,
    Status,
    Telemetry,
    check_target,
    encode_frame,
)
from tests.hw_diagnostics._harness import load_local_config
from tests.hw_diagnostics.multielementwing.protocol_bringup import (
    Link,
    ask_yes_no,
    bringup_settings,
    candidate_poses,
    check_stream,
    pings_in_gaps,
    run_checks,
    stream_stats,
)

SETTINGS = bringup_settings(load_local_config("multielementwing_bench"))


def _link(port: Any, **kwargs: Any) -> Link:
    """A link with the reply timeout and empty-read grace from the YAML."""
    return Link(
        port,
        reply_timeout_s=SETTINGS.reply_timeout_s,
        empty_read_grace_s=SETTINGS.empty_read_grace_s,
        **kwargs,
    )


def test_settings_come_from_the_committed_yaml() -> None:
    """The bring-up streams with the actuator's arguments from the YAML."""
    actuator = load_local_config("multielementwing_bench")["actuator"]
    assert (
        SETTINGS.period_us,
        SETTINGS.max_step_deg,
        SETTINGS.watchdog_ms,
    ) == (
        actuator["period_us"],
        actuator["max_step_deg"],
        actuator["watchdog_ms"],
    ), "START_STREAM must use the actuator section's stream arguments"
    assert SETTINGS.stream_s > 0, "The stream check needs a duration"


class FakeClock:
    """Monotonic clock the tests advance by hand."""

    def __init__(self) -> None:
        """Start at t = 0."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current time in seconds."""
        return self.now


def ack_bytes(frame: Frame, status: Status = Status.OK) -> bytes:
    """Encode the firmware's ACK for ``frame``."""
    payload = bytes([frame.msg_type, status]) + struct.pack("<H", frame.seq)
    return encode_frame(
        MsgType.ACK, frame.seq, payload + bytes([DETAIL_NONE, 0])
    )


def telemetry_bytes(tick: int) -> bytes:
    """Encode one telemetry frame with the given tick."""
    payload = struct.pack(
        "<IIHHBBH32f",
        tick * 20_000,
        tick,
        Flag.STREAMING,
        0,
        0,
        0,
        0,
        *([0.0] * 32),
    )
    return encode_frame(MsgType.TELEMETRY, tick, payload)


def answer_ok(frame: Frame) -> bytes:
    """Reply like the firmware: HELLO_ACK to HELLO, ACK OK to the rest."""
    if frame.msg_type == MsgType.HELLO:
        return encode_frame(
            MsgType.HELLO_ACK, frame.seq, struct.pack("<HBBI", 1, 12, 8, 20_000)
        )
    return ack_bytes(frame)


class FakePort:
    """Fake data port: answers every written frame through ``reply``.

    ``read`` hands out queued bytes. When nothing is queued it takes the
    next item of ``script``: bytes are queued as if the setup sent them, an
    exception is raised. With the script used up, a read lets 10 ms pass on
    the fake clock, like a serial read timing out.
    """

    def __init__(
        self,
        clock: FakeClock,
        reply: Callable[[Frame], bytes] = answer_ok,
        script: list[bytes | Exception] | None = None,
    ) -> None:
        """Create an empty port that answers with ``reply``."""
        self.written: list[Frame] = []
        self.script = script if script is not None else []
        self._clock = clock
        self._reply = reply
        self._rx = bytearray()
        self._parser = FrameParser()

    def push(self, data: bytes) -> None:
        """Queue bytes as if the setup had sent them unprompted."""
        self._rx += data

    @property
    def in_waiting(self) -> int:
        """Number of bytes ready to read."""
        return len(self._rx)

    def read(self, size: int = 1) -> bytes:
        """Return up to ``size`` queued bytes."""
        if not self._rx:
            if not self.script:
                self._clock.now += 0.01
                return b""
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            self._rx += item
        data = bytes(self._rx[:size])
        del self._rx[:size]
        return data

    def write(self, data: bytes) -> int:
        """Record the frames in ``data`` and queue their replies."""
        for frame in self._parser.feed(data):
            self.written.append(frame)
            self._rx += self._reply(frame)
        return len(data)


@pytest.fixture
def clock() -> FakeClock:
    """A fake clock at t = 0."""
    return FakeClock()


# ─── Link ───────────────────────────────────────────────────────────────────


def test_send_writes_frames_with_increasing_seq(clock: FakeClock) -> None:
    """Each send writes one frame of the given type with the next seq."""
    port = FakePort(clock)
    link = _link(port, watchdog_ms=500, clock=clock)
    seqs = [link.send(MsgType.HOLD), link.send(MsgType.PING)]
    assert [(f.msg_type, f.seq) for f in port.written] == [
        (MsgType.HOLD, seqs[0]),
        (MsgType.PING, seqs[1]),
    ], "send must write exactly the frame it was asked for"
    assert seqs[1] == seqs[0] + 1, "Every command must get a new seq"


def test_wait_ack_returns_the_reply_with_the_matching_seq(
    clock: FakeClock,
) -> None:
    """A reply to some other seq is not taken for the awaited one."""

    def stale_then_ok(frame: Frame) -> bytes:
        stale = Frame(frame.msg_type, frame.seq + 100, b"")
        return ack_bytes(stale, Status.WRONG_STATE) + ack_bytes(frame)

    link = _link(FakePort(clock, stale_then_ok), watchdog_ms=500, clock=clock)
    seq = link.send(MsgType.HOLD)
    ack = link.wait_ack(seq, timeout_s=1.0)
    assert ack == Ack(
        MsgType.HOLD, Status.OK, seq, DETAIL_NONE
    ), "wait_ack must return the reply to its own seq"


def test_wait_ack_collects_telemetry_while_waiting(clock: FakeClock) -> None:
    """Telemetry that arrives before the ACK is decoded and kept."""

    def telemetry_then_ok(frame: Frame) -> bytes:
        return telemetry_bytes(7) + telemetry_bytes(8) + ack_bytes(frame)

    link = _link(
        FakePort(clock, telemetry_then_ok), watchdog_ms=500, clock=clock
    )
    link.wait_ack(link.send(MsgType.HOLD), timeout_s=1.0)
    assert [t.tick for t in link.telemetry] == [
        7,
        8,
    ], "Waiting for an ACK must not drop the telemetry around it"


def test_request_decodes_hello_ack(clock: FakeClock) -> None:
    """The reply to HELLO is decoded as a HelloAck."""
    link = _link(FakePort(clock), watchdog_ms=500, clock=clock)
    reply = link.request(MsgType.HELLO)
    assert reply == HelloAck(1, 12, 8, 20_000), "HELLO must give a HelloAck"


def test_wait_ack_times_out_without_a_reply(clock: FakeClock) -> None:
    """No reply within the timeout raises TimeoutError naming the seq."""
    link = _link(FakePort(clock, lambda f: b""), watchdog_ms=500, clock=clock)
    seq = link.send(MsgType.HOLD)
    with pytest.raises(TimeoutError, match=f"seq {seq}"):
        link.wait_ack(seq, timeout_s=0.2, keepalive=False)
    assert clock.now >= 0.2, "wait_ack must wait the whole timeout"


def test_poll_pings_after_a_quarter_of_the_watchdog(clock: FakeClock) -> None:
    """After watchdog/4 without a command, poll sends one PING."""
    port = FakePort(clock, lambda f: b"")
    link = _link(port, watchdog_ms=400, clock=clock)
    link.send(MsgType.HOLD)
    clock.now = 0.09
    link.poll()
    assert [f.msg_type for f in port.written] == [
        MsgType.HOLD
    ], "No PING may be sent before watchdog/4 (100 ms) has passed"
    clock.now = 0.11
    link.poll()
    assert [f.msg_type for f in port.written] == [
        MsgType.HOLD,
        MsgType.PING,
    ], "A PING must be sent once watchdog/4 has passed"


def test_poll_does_not_ping_with_keepalive_off(clock: FakeClock) -> None:
    """With keepalive off the host stays silent, however long it waits."""
    port = FakePort(clock, lambda f: b"")
    link = _link(port, watchdog_ms=400, clock=clock)
    clock.now = 10.0
    link.poll(keepalive=False)
    assert port.written == [], "keepalive=False must never send a PING"


def test_ping_replies_do_not_satisfy_another_wait(clock: FakeClock) -> None:
    """The ACK to a keepalive PING is consumed, not handed to wait_ack."""
    answers: list[Frame] = []

    def only_pings(frame: Frame) -> bytes:
        answers.append(frame)
        return ack_bytes(frame) if frame.msg_type == MsgType.PING else b""

    link = _link(FakePort(clock, only_pings), watchdog_ms=40, clock=clock)
    seq = link.send(MsgType.HOLD)
    with pytest.raises(TimeoutError, match=f"seq {seq}"):
        link.wait_ack(seq, timeout_s=0.1)
    assert any(
        f.msg_type == MsgType.PING for f in answers
    ), "The test needs at least one keepalive PING to be meaningful"


# ─── Link diagnostics ───────────────────────────────────────────────────────


def test_link_records_arrival_time_of_each_telemetry_frame(
    clock: FakeClock,
) -> None:
    """Each telemetry sample gets the host time it was decoded at."""

    def telemetry_then_ok(frame: Frame) -> bytes:
        return telemetry_bytes(1) + ack_bytes(frame)

    link = _link(
        FakePort(clock, telemetry_then_ok), watchdog_ms=500, clock=clock
    )
    clock.now = 2.5
    link.wait_ack(link.send(MsgType.HOLD), timeout_s=1.0)
    assert link.arrivals == [
        2.5
    ], "arrivals must hold one host timestamp per telemetry sample"


def test_link_records_when_it_pinged(clock: FakeClock) -> None:
    """Keepalive PINGs are logged with their send time."""
    link = _link(FakePort(clock, lambda f: b""), watchdog_ms=400, clock=clock)
    clock.now = 0.2
    link.poll()  # the fake read lets 10 ms pass before the PING goes out
    assert link.ping_times == [
        clock.now
    ], "Every keepalive PING must be logged with its send time"


def test_run_checks_reports_a_silent_setup_as_a_failure(
    clock: FakeClock,
) -> None:
    """No reply to HELLO is a FAIL result, not an uncaught TimeoutError."""
    link = _link(FakePort(clock, lambda f: b""), watchdog_ms=500, clock=clock)
    results = run_checks(
        link, replace(SETTINGS, stream_s=1.0), allow_motion=False, tare=False
    )
    assert [(r.name, r.status) for r in results] == [
        ("hello", "FAIL")
    ], "A setup that never answers must fail the first check and stop"
    assert "no reply" in results[0].detail, "The failure must say why"


# ─── Link failures ──────────────────────────────────────────────────────────

EMPTY_READ = "device reports readiness to read but returned no data"


def test_poll_survives_a_zero_byte_read(clock: FakeClock) -> None:
    """Pyserial's 'returned no data' error is logged, not fatal."""
    port = FakePort(clock, script=[serial.SerialException(EMPTY_READ)])
    link = _link(port, watchdog_ms=500, clock=clock)
    clock.now = 1.5
    link.poll(keepalive=False)
    port.push(telemetry_bytes(4))
    link.poll(keepalive=False)
    assert link.empty_reads == [
        1.5
    ], "The empty read must be logged with its time"
    assert [t.tick for t in link.telemetry] == [
        4
    ], "Reading must go on normally after an empty read"


def test_poll_gives_up_after_a_second_of_empty_reads(clock: FakeClock) -> None:
    """Empty reads that go on for over a second mean the device is gone."""
    script: list[bytes | Exception] = [
        serial.SerialException(EMPTY_READ) for _ in range(3)
    ]
    link = _link(FakePort(clock, script=script), watchdog_ms=500, clock=clock)
    link.poll(keepalive=False)
    clock.now = 0.9
    link.poll(keepalive=False)  # still within the grace period
    clock.now = 1.1
    with pytest.raises(serial.SerialException, match="returned no data"):
        link.poll(keepalive=False)


def test_poll_reraises_other_serial_errors(clock: FakeClock) -> None:
    """Any other serial error still propagates."""
    script: list[bytes | Exception] = [serial.SerialException("port unplugged")]
    link = _link(FakePort(clock, script=script), watchdog_ms=500, clock=clock)
    with pytest.raises(serial.SerialException, match="unplugged"):
        link.poll(keepalive=False)


def test_wait_ack_timeout_tells_a_lost_reply_from_a_silent_link(
    clock: FakeClock,
) -> None:
    """The timeout says how much telemetry still arrived during the wait."""

    def telemetry_but_no_ack(frame: Frame) -> bytes:
        return telemetry_bytes(frame.seq)

    link = _link(
        FakePort(clock, telemetry_but_no_ack), watchdog_ms=40, clock=clock
    )
    seq = link.send(MsgType.HOLD)
    with pytest.raises(TimeoutError, match=r"[1-9]\d* telemetry frames"):
        link.wait_ack(seq, timeout_s=0.2)


def test_run_checks_reports_a_serial_error_as_a_failure(
    clock: FakeClock,
) -> None:
    """A serial error fails the check it hit, and the run still returns."""
    script: list[bytes | Exception] = [serial.SerialException("port unplugged")]
    port = FakePort(clock, lambda f: b"", script=script)
    link = _link(port, watchdog_ms=500, clock=clock)
    results = run_checks(
        link, replace(SETTINGS, stream_s=1.0), allow_motion=False, tare=False
    )
    assert [(r.name, r.status) for r in results] == [
        ("hello", "FAIL")
    ], "A serial error must fail the running check, not crash the run"
    assert "unplugged" in results[0].detail, "The failure must name the error"


def test_check_stream_keeps_its_diagnostics_when_the_link_fails(
    clock: FakeClock,
) -> None:
    """Frames received before a link failure are still analysed."""
    script: list[bytes | Exception] = [telemetry_bytes(i) for i in range(10)]
    script.append(serial.SerialException("port unplugged"))
    link = _link(FakePort(clock, script=script), watchdog_ms=500, clock=clock)
    result = check_stream(link, replace(SETTINGS, stream_s=5.0))
    assert result.status == "FAIL", "A link failure must fail the stream check"
    assert "unplugged" in result.detail, "The failure must name the error"
    assert (
        "10 of 10" in result.detail
    ), "The frames received before the failure must still be counted"


def test_poll_drains_a_whole_frame_in_one_read(clock: FakeClock) -> None:
    """A frame arriving while nothing waits is read whole in one read.

    On macOS, bytes left waiting in the driver after a short read are lost
    when the host writes, so each read takes everything that is there.
    """
    port = FakePort(clock, script=[telemetry_bytes(5)])
    link = _link(port, watchdog_ms=500, clock=clock)
    link.poll(keepalive=False)
    assert [t.tick for t in link.telemetry] == [
        5
    ], "One poll must read the whole frame that arrived during the read"


# ─── Link: keepalive A/B and raw log ────────────────────────────────────────


def test_link_without_a_watchdog_never_pings(clock: FakeClock) -> None:
    """watchdog_ms = 0 turns the keepalive off: the host never writes."""
    port = FakePort(clock, lambda f: b"")
    link = _link(port, watchdog_ms=0, clock=clock)
    clock.now = 10.0
    link.poll()
    assert port.written == [], "Without a watchdog there is nothing to feed"


def test_link_counts_the_ping_acks_it_receives(clock: FakeClock) -> None:
    """Replies to keepalive PINGs are counted, so lost ones show up."""
    link = _link(FakePort(clock), watchdog_ms=40, clock=clock)
    for _ in range(30):
        link.poll()
    assert len(link.ping_times) > 1, "The test needs several PINGs"
    assert link.ping_acks == len(
        link.ping_times
    ), "Every answered PING must be counted"


def test_link_raw_log_records_both_directions(clock: FakeClock) -> None:
    """The raw log holds every sent frame and every received chunk."""
    raw: list[tuple[float, str, bytes]] = []
    link = _link(FakePort(clock), watchdog_ms=500, clock=clock, raw_log=raw)
    seq = link.send(MsgType.HOLD)
    link.poll(keepalive=False)
    hold = encode_frame(MsgType.HOLD, seq, b"")
    ack = ack_bytes(Frame(MsgType.HOLD, seq, b""))
    assert [(d, data) for _, d, data in raw] == [
        ("tx", hold),
        ("rx", ack),
    ], "The raw log must hold the exact bytes, in order, tagged tx or rx"


# ─── Operator prompt ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answer", "expected"), [("y\n", True), ("n\n", False), ("\n", False)]
)
def test_ask_yes_no_reads_the_answer_even_with_sys_stdin_closed(
    monkeypatch: pytest.MonkeyPatch, answer: str, expected: bool
) -> None:
    """The prompt still works after an import closed sys.stdin.

    Importing flowgames.actuation without the Kvaser driver runs canlib's
    exit(1), and Python's exit() closes sys.stdin; the descriptor stays open.
    """
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stdin", closed)
    read_fd, write_fd = os.pipe()
    os.write(write_fd, answer.encode())
    os.close(write_fd)
    try:
        assert (
            ask_yes_no("Go?", fd=read_fd) is expected
        ), "Only 'y' may count as yes, read from the descriptor itself"
    finally:
        os.close(read_fd)


# ─── Stream statistics ──────────────────────────────────────────────────────


def sample(tick: int, t_us: int) -> Telemetry:
    """A telemetry sample with only tick and time set."""
    zeros = (0.0,) * 12
    return Telemetry(
        t_us, tick, Flag.STREAMING, 0, Status.OK, 0, 0, zeros, zeros, (0.0,) * 8
    )


def test_stream_stats_of_a_clean_50_hz_stream() -> None:
    """Evenly spaced ticks give 50 Hz, no loss and a 20 ms tick interval."""
    stats = stream_stats([sample(i, i * 20_000) for i in range(11)])
    assert stats.tick_rate_hz == pytest.approx(50.0), "20 ms ticks are 50 Hz"
    assert (stats.lost_frames, stats.gaps) == (0, []), "Nothing is missing"
    assert (stats.tick_min_ms, stats.tick_max_ms) == (
        20.0,
        20.0,
    ), "A perfect stream has no jitter"


def test_stream_stats_separates_lost_frames_from_the_tick_rate() -> None:
    """Missing ticks are frame loss; they do not lower the tick rate."""
    times = {0: 0, 1: 20_000, 4: 80_000, 5: 100_000, 7: 140_000}
    stats = stream_stats([sample(k, t) for k, t in times.items()])
    assert stats.tick_rate_hz == pytest.approx(
        50.0
    ), "Lost frames must not show up as a slower tick"
    assert stats.lost_frames == 3, "Ticks 2, 3 and 6 are missing"
    assert stats.gaps == [
        (2, 2),
        (6, 1),
    ], "Each gap must name its first missing tick and its length"
    assert stats.tick_max_ms == pytest.approx(
        20.0
    ), "The interval per tick must stay 20 ms across a gap"


def test_stream_stats_sees_slow_ticks_as_a_lower_rate() -> None:
    """Ticks that run late lower the tick rate and are not frame loss."""
    stats = stream_stats([sample(i, i * 25_000) for i in range(5)])
    assert stats.tick_rate_hz == pytest.approx(40.0), "25 ms ticks are 40 Hz"
    assert stats.lost_frames == 0, "Late ticks are not lost frames"


def test_stream_stats_handles_the_t_us_wraparound() -> None:
    """The u32 microsecond clock wraps; the interval across it stays 20 ms."""
    start = 2**32 - 10_000
    stats = stream_stats([sample(0, start), sample(1, 10_000)])
    assert stats.tick_max_ms == pytest.approx(
        20.0
    ), "t_us wraps every ~71 min; the interval must be taken modulo 2^32"


def test_stream_stats_needs_two_samples() -> None:
    """With fewer than two samples there is no interval to measure."""
    with pytest.raises(ValueError, match="two"):
        stream_stats([sample(0, 0)])


def test_pings_in_gaps_compares_gaps_with_all_intervals() -> None:
    """A PING sent inside a gap is counted, next to the overall base rate."""
    samples = [sample(0, 0), sample(1, 20_000), sample(3, 60_000), sample(4, 0)]
    arrivals = [0.00, 0.02, 0.06, 0.08]
    in_gaps, n_gaps, base = pings_in_gaps(samples, arrivals, [0.04])
    assert (in_gaps, n_gaps) == (1, 1), "The PING at 40 ms falls in the gap"
    assert base == pytest.approx(
        1 / 3
    ), "One of the three intervals holds a PING: the base rate is 1/3"


# ─── Candidate poses ────────────────────────────────────────────────────────


def test_candidate_poses_are_valid_and_distinct() -> None:
    """Every candidate is a valid target; all 0 and all 1 come first."""
    poses = candidate_poses()
    for pose in poses:
        check_target(pose)  # raises if a pose is not a valid target
    assert poses[:2] == [
        [0.0] * 12,
        [1.0] * 12,
    ], "The search must start with the all-0 and all-1 corners"
    assert len({tuple(p) for p in poses}) == len(
        poses
    ), "Each candidate must be tried only once"
