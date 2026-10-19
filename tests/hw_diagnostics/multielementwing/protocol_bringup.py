r"""Bench bring-up of the multielementwing serial protocol.

Talks to the setup's Teensy over its data port (the second USB CDC port) with
the raw protocol from ``flowgames.actuation.hw.multielementwing.protocol``
and checks every point of the issue's "Done when": HELLO_ACK, 50 Hz
telemetry, one infeasible and one feasible SET_TARGET, and a TARE. Each
check prints PASS, FAIL or SKIP with what it measured.

Usage:

.. code-block:: console

    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.protocol_bringup --list-ports
    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.protocol_bringup --port PORT
    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.protocol_bringup --port PORT \
       --allow-motion
    $ uv run --frozen python -m \
       tests.hw_diagnostics.multielementwing.protocol_bringup --port PORT \
       --tare

Without ``--allow-motion`` the setup never moves: the infeasible target is
refused by the firmware before anything happens.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

import goggles as gg
import serial
import serial.tools.list_ports

from flowgames.actuation.hw.multielementwing.protocol import (
    N_COORDS,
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
    hold,
    ping,
    set_target,
    start_stream,
    stop_stream,
    tare,
)
from flowgames.logging import attach_console
from tests.hw_diagnostics._harness import PACING_SLEEP_S

logger = gg.get_logger(
    "flowgames.hw_diagnostics.multielementwing",
    scope="flowgames.hw_diagnostics",
)

# START_STREAM arguments: the firmware defaults (rl_server.cpp).
PERIOD_US = 20_000
MAX_STEP_DEG = 3.0
WATCHDOG_MS = 500

RATE_TOLERANCE = 0.05  # telemetry rate must be within 5 % of 1 / period
REPLY_TIMEOUT_S = 1.0  # non-blocking commands answer within one tick
MOVE_TIMEOUT_S = 5.0  # time for a small SET_TARGET to be reached
POSE_TOLERANCE = 1e-3  # applied vs. commanded coordinate when reached
FEASIBLE_STEP = 0.05  # change of one coordinate in the feasible check
SETTLE_S = 0.5  # telemetry watched after a refused target
TARE_SAMPLES = 500  # ~1 s at 500 SPS: longer than the watchdog
TARE_TIMEOUT_S = 15.0
# pyserial raises a bare SerialException with this text when select()
# reports the port readable but read() returns no bytes. On macOS it happens
# on a live Teensy link (bench run 2026-10-16), so it is logged and
# tolerated; only empty reads going on this long mean the device is gone.
EMPTY_READ_MESSAGE = "returned no data"
EMPTY_READ_GRACE_S = 1.0
# Bytes asked for per read. On macOS (IOSerialFamily, macOS 26) received
# bytes left waiting in the driver after a short read were discarded when
# the host wrote to the port, and now and then without a write (bench raw
# logs, 2026-10-16). Asking for far more than a frame makes pyserial drain
# every packet the moment it arrives, until the port timeout.
READ_CHUNK = 4096

INFEASIBLE = (Status.INFEASIBLE_TARGET, Status.INFEASIBLE_PATH)


class SerialPort(Protocol):
    """The part of ``serial.Serial`` the link uses."""

    @property
    def in_waiting(self) -> int:
        """Number of bytes ready to read."""
        ...

    def read(self, size: int = 1) -> bytes:
        """Read up to ``size`` bytes, waiting at most the port timeout."""
        ...

    def write(self, data: bytes, /) -> int | None:
        """Write ``data`` to the port."""
        ...


class Link:
    """Command/reply link to the Teensy on top of a serial port.

    Keeps every telemetry frame it sees, matches replies to commands by
    seq, and keeps the firmware watchdog fed: whenever no command was sent
    for a quarter of the watchdog time, ``poll`` sends a PING (unless
    called with ``keepalive=False``, or the watchdog is off).

    Attributes:
        telemetry: Every decoded telemetry sample, oldest first.
        arrivals: Host clock time each telemetry sample was decoded at.
        ping_times: Host clock time of every keepalive PING.
        empty_reads: Host clock time of every zero-byte read.
        ping_acks: Number of keepalive PINGs that were answered.
    """

    def __init__(
        self,
        port: SerialPort,
        watchdog_ms: int,
        clock: Callable[[], float] = time.monotonic,
        raw_log: list[tuple[float, str, bytes]] | None = None,
    ) -> None:
        """Wrap an open port.

        Args:
            port: Open data port; its read timeout paces ``poll``.
            watchdog_ms: Firmware watchdog the keepalive is timed against;
                0 means no watchdog, so the link never pings.
            clock: Monotonic clock in seconds (injectable for tests).
            raw_log: If given, every sent frame and every received chunk is
                appended as ``(time, "tx" or "rx", bytes)``.
        """
        self.telemetry: list[Telemetry] = []
        self.arrivals: list[float] = []
        self.ping_times: list[float] = []
        self.empty_reads: list[float] = []
        self._empty_since: float | None = None
        self._port = port
        self._clock = clock
        self.ping_acks = 0
        self._keepalive_s = watchdog_ms / 4000.0 if watchdog_ms > 0 else None
        self._raw_log = raw_log
        self._parser = FrameParser()
        self._seq = 0
        self._last_send = clock()
        self._replies: dict[int, Frame] = {}
        self._pings: set[int] = set()

    @property
    def parser(self) -> FrameParser:
        """The frame parser, for its drop counters."""
        return self._parser

    def send(self, msg_type: MsgType, payload: bytes = b"") -> int:
        """Send one command with the next sequence number.

        Args:
            msg_type: Command type.
            payload: Command payload.

        Returns:
            The seq the reply will echo.
        """
        # 1..65535: seq 0 is what the firmware reports before any command.
        self._seq = self._seq % 0xFFFF + 1
        frame = encode_frame(msg_type, self._seq, payload)
        self._port.write(frame)
        self._last_send = self._clock()
        if self._raw_log is not None:
            self._raw_log.append((self._last_send, "tx", frame))
        return self._seq

    def poll(self, *, keepalive: bool = True) -> None:
        """Read everything that arrives within the port timeout, then ping.

        Each read asks for ``READ_CHUNK`` bytes, so no received byte is left
        waiting in the driver when the PING is written.

        Args:
            keepalive: Send a PING when no command was sent for a quarter
                of the watchdog time.

        Raises:
            serial.SerialException: On any serial error other than a
                zero-byte read, or when zero-byte reads go on for longer
                than ``EMPTY_READ_GRACE_S``.
        """
        try:
            data = self._port.read(max(self._port.in_waiting, READ_CHUNK))
        except serial.SerialException as e:
            if EMPTY_READ_MESSAGE not in str(e):
                raise
            now = self._clock()
            self.empty_reads.append(now)
            if self._empty_since is None:
                self._empty_since = now
            elif now - self._empty_since > EMPTY_READ_GRACE_S:
                raise
            logger.warning(f"Zero-byte read at t={now:.3f} s; reading on")
            # The read returned at once: pace the retry instead of spinning.
            time.sleep(PACING_SLEEP_S)
            data = b""
        else:
            self._empty_since = None
        if data and self._raw_log is not None:
            self._raw_log.append((self._clock(), "rx", data))
        for frame in self._parser.feed(data):
            self._dispatch(frame)
        if (
            keepalive
            and self._keepalive_s is not None
            and self._clock() - self._last_send >= self._keepalive_s
        ):
            self._pings.add(self.send(MsgType.PING, ping()))
            self.ping_times.append(self._last_send)

    def wait_ack(
        self, seq: int, timeout_s: float, *, keepalive: bool = True
    ) -> Ack | HelloAck:
        """Wait for the reply to ``seq``, collecting telemetry meanwhile.

        Args:
            seq: Seq returned by ``send``.
            timeout_s: Longest time to wait.
            keepalive: Passed to ``poll``. Off, the host stays silent for the
                whole wait, which is what a blocked firmware sees anyway.

        Returns:
            The decoded reply: a HelloAck for HELLO, an Ack otherwise.

        Raises:
            TimeoutError: If no reply to ``seq`` arrives in time.
        """
        deadline = self._clock() + timeout_s
        telemetry_before = len(self.telemetry)
        while True:
            frame = self._replies.pop(seq, None)
            if frame is not None:
                if frame.msg_type == MsgType.HELLO_ACK:
                    return HelloAck.from_payload(frame.payload)
                return Ack.from_payload(frame.payload)
            if self._clock() >= deadline:
                # Telemetry still arriving means this one reply was lost; none
                # means the whole link went silent.
                arrived = len(self.telemetry) - telemetry_before
                raise TimeoutError(
                    f"no reply to seq {seq} within {timeout_s} s"
                    f" ({arrived} telemetry frames arrived meanwhile)"
                )
            self.poll(keepalive=keepalive)

    def request(
        self,
        msg_type: MsgType,
        payload: bytes = b"",
        timeout_s: float = REPLY_TIMEOUT_S,
        *,
        keepalive: bool = True,
    ) -> Ack | HelloAck:
        """Send one command and wait for its reply.

        Args:
            msg_type: Command type.
            payload: Command payload.
            timeout_s: Longest time to wait for the reply.
            keepalive: Passed to ``wait_ack``.

        Returns:
            The decoded reply.
        """
        seq = self.send(msg_type, payload)
        return self.wait_ack(seq, timeout_s, keepalive=keepalive)

    def collect(self, duration_s: float) -> list[Telemetry]:
        """Keep polling for ``duration_s`` and return the telemetry received.

        Args:
            duration_s: How long to listen.

        Returns:
            The samples that arrived during the window, oldest first.
        """
        start = len(self.telemetry)
        end = self._clock() + duration_s
        while self._clock() < end:
            self.poll()
        return self.telemetry[start:]

    def next_telemetry(
        self, timeout_s: float, *, keepalive: bool = True
    ) -> Telemetry:
        """Wait for the next telemetry sample.

        Args:
            timeout_s: Longest time to wait.
            keepalive: Passed to ``poll``.

        Returns:
            The first sample that arrives after the call.

        Raises:
            TimeoutError: If no sample arrives in time.
        """
        start = len(self.telemetry)
        deadline = self._clock() + timeout_s
        while len(self.telemetry) == start:
            if self._clock() >= deadline:
                raise TimeoutError(f"no telemetry within {timeout_s} s")
            self.poll(keepalive=keepalive)
        return self.telemetry[start]

    def latest(self) -> Telemetry:
        """Return the newest telemetry sample, waiting for one if needed.

        Returns:
            The newest sample.
        """
        if not self.telemetry:
            return self.next_telemetry(REPLY_TIMEOUT_S)
        return self.telemetry[-1]

    def _dispatch(self, frame: Frame) -> None:
        if frame.msg_type == MsgType.TELEMETRY:
            self.telemetry.append(Telemetry.from_payload(frame.payload))
            self.arrivals.append(self._clock())
        elif frame.msg_type in (MsgType.ACK, MsgType.HELLO_ACK):
            if frame.seq in self._pings:
                # Our own keepalive: nobody waits for it.
                self._pings.discard(frame.seq)
                self.ping_acks += 1
            else:
                self._replies[frame.seq] = frame
        else:
            logger.warning(
                f"Ignoring unexpected frame type {frame.msg_type:#04x}"
            )


# ─── Pure helpers ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StreamStats:
    """Timing and completeness of a telemetry stream.

    Rates and intervals come from ``t_us``, the Teensy's ``micros()`` at the
    start of each tick, so they measure the firmware's timing, not USB
    batching. Completeness comes from ``tick``, which the firmware increases
    by exactly 1 per tick whether or not its frame reaches the host.

    Attributes:
        n_frames: Samples received.
        expected_frames: Ticks from the first to the last sample.
        lost_frames: Ticks in that span whose frame never arrived.
        gaps: ``(first missing tick, number missing)`` per gap.
        tick_rate_hz: Ticks per second of Teensy time; lost frames do not
            lower it.
        tick_min_ms: Shortest interval per tick.
        tick_mean_ms: Mean interval per tick.
        tick_max_ms: Longest interval per tick.
    """

    n_frames: int
    expected_frames: int
    lost_frames: int
    gaps: list[tuple[int, int]]
    tick_rate_hz: float
    tick_min_ms: float
    tick_mean_ms: float
    tick_max_ms: float


def stream_stats(samples: Sequence[Telemetry]) -> StreamStats:
    """Separate the Teensy's tick rate from frames lost on the way.

    Across a gap of ``k`` missing ticks the interval is divided by ``k + 1``,
    so the per-tick jitter is not inflated by lost frames.

    Args:
        samples: Telemetry samples in arrival order.

    Returns:
        The stream's timing and completeness.

    Raises:
        ValueError: If there are fewer than two samples.
    """
    if len(samples) < 2:
        raise ValueError(f"need at least two samples, got {len(samples)}")
    # t_us and tick are u32 counters: differences are taken modulo 2^32.
    per_tick_ms = []
    gaps = []
    for a, b in pairwise(samples):
        ticks = (b.tick - a.tick) % 2**32
        if ticks == 0:
            continue
        if ticks > 1:
            gaps.append(((a.tick + 1) % 2**32, ticks - 1))
        per_tick_ms.append((b.t_us - a.t_us) % 2**32 / 1000.0 / ticks)
    span_ticks = (samples[-1].tick - samples[0].tick) % 2**32
    span_us = (samples[-1].t_us - samples[0].t_us) % 2**32
    expected = span_ticks + 1
    return StreamStats(
        n_frames=len(samples),
        expected_frames=expected,
        lost_frames=expected - len(samples),
        gaps=gaps,
        tick_rate_hz=span_ticks * 1e6 / span_us,
        tick_min_ms=min(per_tick_ms),
        tick_mean_ms=span_us / span_ticks / 1000.0,
        tick_max_ms=max(per_tick_ms),
    )


def pings_in_gaps(
    samples: Sequence[Telemetry],
    arrivals: Sequence[float],
    ping_times: Sequence[float],
) -> tuple[int, int, float]:
    """Count the gaps during which the host sent a keepalive PING.

    A gap "holds" a PING when one was sent between the host arrival times of
    the frames around it. The base rate is the same share over all
    intervals: a correlation means something only when gaps are clearly
    above it.

    Args:
        samples: Telemetry samples in arrival order.
        arrivals: Host arrival time of each sample.
        ping_times: Host send times of the keepalive PINGs.

    Returns:
        Gaps holding a PING, number of gaps, and the share of all intervals
        holding a PING.
    """

    def holds_ping(start: float, end: float) -> bool:
        return any(start < t < end for t in ping_times)

    intervals = list(zip(pairwise(samples), pairwise(arrivals), strict=True))
    in_gaps = [
        holds_ping(t0, t1)
        for (a, b), (t0, t1) in intervals
        if (b.tick - a.tick) % 2**32 > 1
    ]
    base = sum(holds_ping(t0, t1) for _, (t0, t1) in intervals)
    return (
        sum(in_gaps),
        len(in_gaps),
        base / len(intervals) if intervals else 0.0,
    )


def candidate_poses() -> list[list[float]]:
    """List corner poses to search for an infeasible target.

    Returns:
        All 0, all 1, each axis (x, y or t) at 1 for every element, each
        element at all 1, and the two alternating 0/1 patterns.
    """
    poses = [[0.0] * N_COORDS, [1.0] * N_COORDS]
    for axis in range(3):
        poses.append([float(i % 3 == axis) for i in range(N_COORDS)])
    for element in range(4):
        poses.append([float(i // 3 == element) for i in range(N_COORDS)])
    poses.append([float(i % 2) for i in range(N_COORDS)])
    poses.append([float(1 - i % 2) for i in range(N_COORDS)])
    return poses


def _max_diff(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _fmt(pose: Sequence[float]) -> str:
    return "[" + ", ".join(f"{v:.3f}" for v in pose) + "]"


def ask_yes_no(question: str, fd: int = 0) -> bool:
    """Ask the operator a yes/no question on the terminal.

    Reads the answer from file descriptor ``fd`` itself, not ``sys.stdin``:
    importing ``flowgames.actuation`` on a machine without the Kvaser driver
    runs canlib's ``exit(1)``, and Python's ``exit()`` closes ``sys.stdin``
    before the import guard catches the ``SystemExit``. The descriptor
    itself stays open.

    Args:
        question: The question, without the ``[y/N]`` suffix.
        fd: Descriptor to read the answer from (standard input by default).

    Returns:
        True only if the answer is ``y``.
    """
    sys.stdout.write(f"{question} [y/N] ")
    sys.stdout.flush()
    with open(fd, encoding="utf-8", closefd=False) as terminal:
        return terminal.readline().strip().lower() == "y"


# ─── Checks ─────────────────────────────────────────────────────────────────


@dataclass
class CheckResult:
    """Outcome of one bench check.

    Attributes:
        name: Short check name.
        done_when: The issue's "Done when" item the check covers.
        status: ``PASS``, ``FAIL`` or ``SKIP``.
        detail: What was measured, or why it failed or was skipped.
    """

    name: str
    done_when: str
    status: str
    detail: str


# The issue's "Done when" item each check covers.
DONE_WHEN = {
    "hello": "connect, receive HELLO_ACK (v1, 12, 8)",
    "stream": "stream telemetry at 50 Hz",
    "infeasible": "infeasible SET_TARGET answered with INFEASIBLE_*",
    "feasible": "feasible SET_TARGET answered with OK",
    "tare": "complete a TARE",
}


def _result(name: str, ok: bool, detail: str) -> CheckResult:
    result = CheckResult(
        name, DONE_WHEN[name], "PASS" if ok else "FAIL", detail
    )
    log = logger.info if ok else logger.error
    log(f"{result.status} {name}: {detail}")
    return result


def check_hello(link: Link) -> CheckResult:
    """HELLO must be answered with version 1, 12 coordinates, 8 forces.

    Args:
        link: Link to the setup.

    Returns:
        The check result.
    """
    reply = link.request(MsgType.HELLO)
    ok = isinstance(reply, HelloAck) and (
        reply.version,
        reply.n_coords,
        reply.n_forces,
    ) == (1, 12, 8)
    return _result("hello", ok, f"{reply}")


def check_stream(
    link: Link, duration_s: float, watchdog_ms: int = WATCHDOG_MS
) -> CheckResult:
    """START_STREAM must be accepted and every 20 ms tick must arrive.

    Passes when the Teensy ticks at 50 Hz within 5 %, no frame is lost and
    the parser dropped nothing. The diagnostics around it locate a loss:
    which ticks are missing, the parser's silent drops, whether gaps line up
    with keepalive PINGs, and the longest wait between frames on the host.

    Args:
        link: Link to the setup.
        duration_s: How long to record telemetry.
        watchdog_ms: Watchdog for START_STREAM; 0 turns it and the keepalive
            PINGs off.

    Returns:
        The check result.
    """
    ack = link.request(
        MsgType.START_STREAM, start_stream(PERIOD_US, MAX_STEP_DEG, watchdog_ms)
    )
    if not isinstance(ack, Ack) or ack.status != Status.OK:
        return _result("stream", False, f"START_STREAM -> {ack}")
    parser = link.parser
    drops_before = (
        parser.crc_errors,
        parser.skipped_bytes,
        parser.length_errors,
    )
    start = len(link.telemetry)
    empty_before = len(link.empty_reads)
    pings_before, acks_before = len(link.ping_times), link.ping_acks
    link_error = None
    try:
        link.collect(duration_s)
    except (TimeoutError, serial.SerialException) as e:
        link_error = e
    samples = link.telemetry[start:]
    arrivals = link.arrivals[start:]
    empty_reads = link.empty_reads[empty_before:]
    crc, skipped, oversized = (
        now - before
        for now, before in zip(
            (parser.crc_errors, parser.skipped_bytes, parser.length_errors),
            drops_before,
            strict=True,
        )
    )
    failure = f"link failed: {link_error}; " if link_error else ""
    if len(samples) < 2:
        return _result(
            "stream", False, f"{failure}only {len(samples)} frames received"
        )

    stats = stream_stats(samples)
    in_gaps, n_gaps, base = pings_in_gaps(samples, arrivals, link.ping_times)
    host_wait_ms = max(b - a for a, b in pairwise(arrivals)) * 1000
    gap_list = ", ".join(f"{t} (+{n})" for t, n in stats.gaps[:20])
    more = f" ... ({len(stats.gaps) - 20} more)" if len(stats.gaps) > 20 else ""
    logger.info(
        f"Teensy tick rate {stats.tick_rate_hz:.2f} Hz; interval per tick"
        f" min/mean/max {stats.tick_min_ms:.3f}/{stats.tick_mean_ms:.3f}/"
        f"{stats.tick_max_ms:.3f} ms"
    )
    logger.info(
        f"Frames: {stats.n_frames} of {stats.expected_frames} received,"
        f" {stats.lost_frames} lost in {len(stats.gaps)} gaps"
        + (
            f": first missing tick (+count) {gap_list}{more}"
            if gap_list
            else ""
        )
    )
    logger.info(
        f"Parser drops: CRC {crc}, skipped bytes {skipped}, oversized length"
        f" {oversized}"
    )
    t0 = arrivals[0]
    gap_times = [
        f"{arrivals[i + 1] - t0:.2f}"
        for i, (a, b) in enumerate(pairwise(samples))
        if (b.tick - a.tick) % 2**32 > 1
    ]
    logger.info(
        f"Zero-byte reads: {len(empty_reads)}"
        + (
            " at t = " + ", ".join(f"{t - t0:.2f}" for t in empty_reads[:20])
            if empty_reads
            else ""
        )
        + " s; gaps end at t = "
        + (", ".join(gap_times[:20]) or "-")
        + " s (t = 0 at the first frame)"
    )
    pings = len(link.ping_times) - pings_before
    logger.info(
        f"Keepalive PINGs: {pings} sent, {link.ping_acks - acks_before}"
        " answered" + ("" if watchdog_ms else " (keepalive off)")
    )
    logger.info(
        f"Gaps holding a keepalive PING: {in_gaps}/{n_gaps} (base rate over"
        f" all intervals {base:.0%}); longest host wait between frames"
        f" {host_wait_ms:.1f} ms"
    )
    target_hz = 1e6 / PERIOD_US
    rate_ok = abs(stats.tick_rate_hz - target_hz) <= RATE_TOLERANCE * target_hz
    ok = (
        link_error is None
        and rate_ok
        and stats.lost_frames == 0
        and crc == skipped == oversized == 0
    )
    return _result(
        "stream",
        ok,
        f"{failure}tick rate {stats.tick_rate_hz:.2f} Hz,"
        f" {stats.n_frames} of {stats.expected_frames} frames received"
        f" ({stats.lost_frames} lost), parser drops"
        f" {crc + skipped + oversized}, zero-byte reads {len(empty_reads)}",
    )


def check_infeasible(link: Link) -> CheckResult:
    """An infeasible SET_TARGET must be refused without moving the setup.

    Searches ``candidate_poses`` with CHECK_TARGET (no motion) for one the
    firmware calls infeasible, then sends it as SET_TARGET.

    Args:
        link: Link to the setup.

    Returns:
        The check result.
    """
    found = None
    for pose in candidate_poses():
        ack = link.request(MsgType.CHECK_TARGET, check_target(pose))
        if isinstance(ack, Ack) and ack.status in INFEASIBLE:
            found = pose
            break
    if found is None:
        return _result("infeasible", False, "no candidate pose was infeasible")
    before = link.latest()
    ack = link.request(MsgType.SET_TARGET, set_target(found))
    after = link.collect(SETTLE_S)
    refused = isinstance(ack, Ack) and ack.status in INFEASIBLE
    moved = max(
        (_max_diff(t.applied, before.applied) for t in after), default=0.0
    )
    rejected = after[-1].rejected - before.rejected if after else None
    ok = refused and moved <= 1e-6 and rejected == 1
    return _result(
        "infeasible",
        ok,
        f"pose {_fmt(found)} -> {ack}; applied pose moved by {moved:.2e},"
        f" rejected counter +{rejected}",
    )


def check_feasible(
    link: Link, *, allowed: bool, confirm: Callable[[str], bool] = ask_yes_no
) -> CheckResult:
    """A small feasible SET_TARGET must be accepted and reached.

    Args:
        link: Link to the setup.
        allowed: Whether ``--allow-motion`` was given.
        confirm: Asks the operator a yes/no question.

    Returns:
        The check result.
    """
    name = "feasible"
    if not allowed:
        return CheckResult(
            name, DONE_WHEN[name], "SKIP", "needs --allow-motion"
        )
    if not confirm(
        f"The setup will move one coordinate by +{FEASIBLE_STEP}. Go?"
    ):
        return CheckResult(name, DONE_WHEN[name], "SKIP", "not confirmed")
    start = list(link.latest().applied)
    target = None
    for i in range(N_COORDS):
        if start[i] + FEASIBLE_STEP > 1.0:
            continue
        candidate = list(start)
        candidate[i] += FEASIBLE_STEP
        ack = link.request(MsgType.CHECK_TARGET, check_target(candidate))
        if isinstance(ack, Ack) and ack.status == Status.OK:
            target = candidate
            break
    if target is None:
        return _result(name, False, "no +0.05 step was feasible")

    ack = link.request(MsgType.SET_TARGET, set_target(target))
    if not isinstance(ack, Ack) or ack.status != Status.OK:
        return _result(name, False, f"SET_TARGET -> {ack}")
    reached, moving_seen, error = _track(link, target)
    # Put the setup back so the next run starts from the same pose.
    back = link.request(MsgType.SET_TARGET, set_target(start))
    returned = _track(link, start)[0]
    logger.info(f"Moved back to the start pose: {back}, reached={returned}")
    return _result(
        name,
        reached,
        f"target {_fmt(target)} -> {ack}; reached={reached} (max error"
        f" {error:.2e}), MOVING seen={moving_seen}",
    )


def _track(link: Link, target: Sequence[float]) -> tuple[bool, bool, float]:
    """Follow telemetry until the applied pose reaches ``target``."""
    moving_seen = False
    error = float("inf")
    start = len(link.telemetry)
    deadline = time.monotonic() + MOVE_TIMEOUT_S
    while time.monotonic() < deadline:
        link.poll()
        for t in link.telemetry[start:]:
            moving_seen |= Flag.MOVING in t.flags
            error = _max_diff(t.applied, target)
            if error <= POSE_TOLERANCE:
                return True, moving_seen, error
        start = len(link.telemetry)
    return False, moving_seen, error


def check_tare(
    link: Link, *, allowed: bool, confirm: Callable[[str], bool] = ask_yes_no
) -> CheckResult:
    """TARE must succeed and must not trip the watchdog afterwards.

    The host sends nothing while the firmware tares (keepalive off), like a
    host that simply waits for the ACK. Without the firmware fix that
    restarts the watchdog timer before the ACK, the next telemetry frame
    would carry ``Flag.WATCHDOG``.

    Args:
        link: Link to the setup.
        allowed: Whether ``--tare`` was given.
        confirm: Asks the operator a yes/no question.

    Returns:
        The check result.
    """
    name = "tare"
    if not allowed:
        return CheckResult(name, DONE_WHEN[name], "SKIP", "needs --tare")
    if not confirm("Is the flow off and is nothing touching the elements?"):
        return CheckResult(name, DONE_WHEN[name], "SKIP", "not confirmed")
    started = time.monotonic()
    ack = link.request(
        MsgType.TARE, tare(TARE_SAMPLES), TARE_TIMEOUT_S, keepalive=False
    )
    took_ms = (time.monotonic() - started) * 1000
    after = link.next_telemetry(REPLY_TIMEOUT_S, keepalive=False)
    acked = isinstance(ack, Ack) and ack.status == Status.OK
    tared = Flag.TARED in after.flags
    watchdog = Flag.WATCHDOG in after.flags
    if took_ms <= WATCHDOG_MS:
        logger.warning(
            f"TARE took only {took_ms:.0f} ms <= watchdog {WATCHDOG_MS} ms:"
            " this run cannot tell whether the watchdog fix works."
        )
    return _result(
        name,
        acked and tared and not watchdog,
        f"{ack} after {took_ms:.0f} ms; next frame TARED={tared},"
        f" WATCHDOG={watchdog}",
    )


# ─── Main ───────────────────────────────────────────────────────────────────


def list_ports() -> None:
    """Log every serial port with the fields that identify it."""
    for p in sorted(serial.tools.list_ports.comports()):
        vid = f"{p.vid:04x}" if p.vid is not None else "----"
        pid = f"{p.pid:04x}" if p.pid is not None else "----"
        logger.info(
            f"{p.device} | VID:PID {vid}:{pid} | serial {p.serial_number} |"
            f" location {p.location} | interface {p.interface} |"
            f" {p.description}"
        )


def _shutdown(link: Link) -> None:
    """Leave the setup holding still with streaming stopped (best effort)."""
    for msg_type, payload in (
        (MsgType.HOLD, hold()),
        (MsgType.STOP_STREAM, stop_stream()),
    ):
        try:
            logger.info(f"{msg_type.name} -> {link.request(msg_type, payload)}")
        except (TimeoutError, serial.SerialException) as e:
            logger.error(f"{msg_type.name} failed during shutdown: {e}")


def run_checks(
    link: Link,
    *,
    duration_s: float,
    allow_motion: bool,
    tare: bool,
    watchdog_ms: int = WATCHDOG_MS,
) -> list[CheckResult]:
    """Run the checks in order, stopping when the setup stops answering.

    A ``TimeoutError`` (no reply) or a ``serial.SerialException`` fails the
    check it happened in and ends the run, so the summary is still printed.

    Args:
        link: Link to the setup.
        duration_s: Seconds of telemetry for the stream check.
        allow_motion: Run the feasible check (moves the setup).
        tare: Run the tare check.
        watchdog_ms: Watchdog for START_STREAM; 0 turns it off.

    Returns:
        One result per check that ran.
    """
    checks: list[tuple[str, Callable[[], CheckResult]]] = [
        ("hello", lambda: check_hello(link)),
        ("stream", lambda: check_stream(link, duration_s, watchdog_ms)),
        ("infeasible", lambda: check_infeasible(link)),
        ("feasible", lambda: check_feasible(link, allowed=allow_motion)),
        ("tare", lambda: check_tare(link, allowed=tare)),
    ]
    results: list[CheckResult] = []
    for name, check in checks:
        try:
            results.append(check())
        except TimeoutError as e:
            results.append(
                _result(
                    name,
                    False,
                    f"{e}; is this the data port (2nd CDC port) and is the"
                    " firmware running in Mode::RL_SERVER?",
                )
            )
            break
        except serial.SerialException as e:
            results.append(_result(name, False, f"serial error: {e}"))
            break
        if name == "hello" and results[-1].status != "PASS":
            break
        if name == "stream" and not link.telemetry:
            break
    return results


def run(port_name: str, args: argparse.Namespace) -> list[CheckResult]:
    """Open the data port, run the checks and leave the setup safe.

    Args:
        port_name: Serial device of the Teensy's data port.
        args: Parsed command line.

    Returns:
        One result per check that ran.
    """
    watchdog_ms = 0 if args.no_keepalive else WATCHDOG_MS
    raw: list[tuple[float, str, bytes]] | None = [] if args.raw_log else None
    with serial.Serial(port_name, timeout=0.01) as port:
        port.reset_input_buffer()
        link = Link(port, watchdog_ms, raw_log=raw)
        try:
            return run_checks(
                link,
                duration_s=args.duration,
                allow_motion=args.allow_motion,
                tare=args.tare,
                watchdog_ms=watchdog_ms,
            )
        finally:
            _shutdown(link)
            if raw is not None:
                _write_raw_log(args.raw_log, raw)


def _write_raw_log(path: str, raw: list[tuple[float, str, bytes]]) -> None:
    """Write one line per chunk: seconds since the first, tx/rx, hex bytes."""
    t0 = raw[0][0] if raw else 0.0
    with open(path, "w", encoding="utf-8") as f:
        for t, direction, data in raw:
            f.write(f"{t - t0:.6f} {direction} {data.hex()}\n")
    logger.info(f"Raw log ({len(raw)} chunks) written to {path}")


def main() -> None:
    """Parse arguments, run the bring-up checks and print the summary."""
    parser = argparse.ArgumentParser(
        description="Bench bring-up of the multielementwing serial protocol."
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List serial ports with VID/PID, serial and interface, then exit.",
    )
    parser.add_argument("--port", help="The Teensy's data port (2nd CDC port).")
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Seconds of telemetry to record (default: 5).",
    )
    parser.add_argument(
        "--allow-motion",
        action="store_true",
        help="Run the feasible SET_TARGET check, which moves the setup.",
    )
    parser.add_argument(
        "--tare",
        action="store_true",
        help="Run the TARE check (the flow must be off).",
    )
    parser.add_argument(
        "--no-keepalive",
        action="store_true",
        help="Stream with the watchdog off and send no PINGs (A/B test of"
        " host writes; not allowed with --allow-motion or --tare).",
    )
    parser.add_argument(
        "--raw-log",
        metavar="FILE",
        help="Write every sent frame and received chunk, timestamped, to FILE.",
    )
    args = parser.parse_args()
    if args.no_keepalive and (args.allow_motion or args.tare):
        parser.error(
            "--no-keepalive turns the watchdog off: only for the no-motion run"
        )

    attach_console()
    try:
        if args.list_ports:
            list_ports()
            return
        if not args.port:
            parser.error("--port is required (find it with --list-ports)")
        results = run(args.port, args)
        logger.info("=== Summary (issue 'Done when') ===")
        for r in results:
            logger.info(f"{r.status:4} {r.name:10} {r.done_when}")
        if any(r.status == "FAIL" for r in results):
            raise SystemExit(1)
    except serial.SerialException as e:
        logger.error(f"Serial port problem: {e}")
        raise SystemExit(1) from e
    finally:
        gg.finish()


if __name__ == "__main__":
    main()
