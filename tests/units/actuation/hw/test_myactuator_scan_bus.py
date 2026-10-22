"""Tests for the MyActuator bus scan (motor auto-detection).

``scan_bus`` probes a range of CAN ids and reports which motors answer,
so the dashboard can drop configured ids that are not on the bus. It has
to be robust to firmware that ignores the first probe after bus-on, to
error frames shaped like replies, and to read faults at either read site
-- and when it finds nothing it must say whether the bus was dead or
merely quiet, since "motors powered" and "scan heard nothing" can both be
true when the wiring is broken. Its zero-speed probes would brake motors a
run is driving, so it takes the operator lock: refused during a run, and
keeping a run off the channel while it probes.
"""

from typing import Any
from unittest.mock import MagicMock

import pytest

from flowgames.actuation.hw.myactuator.protocol import rx_id
from flowgames.can import CanBusBusyError, CanBusLock
from tests.support.fake_canlib import (
    ERROR_FRAME,
    FakeCanlib,
    FakeChannel,
    FakeFrame,
    a2_reply,
    patch_canlib,
)


class FakeScanChannel(FakeChannel):
    """Fake channel that answers scan probes the way real motors do.

    ``write`` decodes the probe's tx id and, for a *present* motor, enqueues
    an A2 reply once that motor has been probed ``reply_after`` times -- a
    model of firmware that ignores the first frame(s) after bus-on, which is
    the exact failure mode the old single-shot scan tripped over. Ids in
    ``error_ids`` instead emit a reply-shaped frame carrying the ERROR_FRAME
    flag, so the scan's error-frame filtering is exercised.
    """

    def __init__(
        self,
        present_ids: set[int],
        reply_after: int = 1,
        error_ids: tuple[int, ...] = (),
    ) -> None:
        """Configure which ids reply, after how many probes, and which error."""
        super().__init__()
        self._present = set(present_ids)
        self._reply_after = reply_after
        self._error_ids = set(error_ids)
        self._probe_counts: dict[int, int] = {}

    def write(self, frame: FakeFrame) -> None:
        """Log the probe and enqueue a (real or error) reply when due."""
        super().write(frame)
        mid = frame.id - 0x140  # tx_id(mid) == 0x140 + mid
        if mid in self._error_ids:
            self.push(
                FakeFrame(
                    id_=rx_id(mid), data=a2_reply(0), dlc=8, flags=ERROR_FRAME
                )
            )
        if mid in self._present:
            self._probe_counts[mid] = self._probe_counts.get(mid, 0) + 1
            if self._probe_counts[mid] >= self._reply_after:
                self.push(FakeFrame(id_=rx_id(mid), data=a2_reply(0), dlc=8))


def _scan(channel: FakeChannel, monkeypatch: pytest.MonkeyPatch, **kw: Any):
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    patch_canlib(monkeypatch, FakeCanlib(channel))
    kw.setdefault("inter_frame_delay_s", 0.0)
    kw.setdefault("reply_window_ms", 20)
    return ActuatorMyActuator.scan_bus(channel=0, **kw)


def test_scan_bus_detects_only_responding_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Probing 1..32 returns exactly the powered motors, sorted.

    Mirrors the tabletop water channel, where 5, 30, 31, 32 are wired:
    the scan must surface those (incl. the unlisted 5) so the dashboard
    can drop the configured ids that never reply.
    """
    ch = FakeScanChannel(present_ids={5, 30, 31, 32})
    found = _scan(ch, monkeypatch, ids=range(1, 33), rounds=2)
    assert found == [
        5,
        30,
        31,
        32,
    ], f"The scan must return exactly the powered motors, sorted, got {found}"


def test_scan_bus_recovers_motor_that_ignores_first_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A motor that answers only the second probe is still detected.

    This is the real-hardware regression: a single command per id was
    unreliable, so the scan returned empty and nothing got dropped.
    """
    ch = FakeScanChannel(present_ids={5}, reply_after=2)
    found = _scan(ch, monkeypatch, ids=[5], rounds=3)
    assert found == [5], (
        "A motor answering only the second probe must still be found, got"
        f" {found}"
    )


def test_scan_bus_single_round_misses_first_probe_ignorer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One round is not enough for first-probe-ignoring firmware.

    Documents *why* the scan re-probes: at rounds=1 a motor that ignores
    its first probe is never found.
    """
    ch = FakeScanChannel(present_ids={5}, reply_after=2)
    found = _scan(ch, monkeypatch, ids=[5], rounds=1)
    assert (
        found == []
    ), f"One round cannot find first-probe-ignoring firmware, got {found}"


def test_scan_bus_filters_error_frames_but_keeps_real_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply-shaped ERROR_FRAME is never counted as a present motor."""
    ch = FakeScanChannel(present_ids={5}, error_ids=(7,))
    found = _scan(ch, monkeypatch, ids=[5, 7], rounds=2)
    assert found == [
        5
    ], f"An error frame must never count as a present motor, got {found}"


def test_scan_bus_returns_empty_when_no_motor_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty bus yields an empty list (dashboard then hides the node)."""
    ch = FakeScanChannel(present_ids=set())
    found = _scan(ch, monkeypatch, ids=[1, 2, 3], rounds=2)
    assert found == [], f"An empty bus must yield an empty list, got {found}"


def test_scan_bus_real_read_error_is_reported_not_swallowed(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """A genuine read error is logged, not silently taken for "no reply".

    ``CanNoMsg`` means "nothing on the bus yet"; anything else is a real
    fault. Catching both alike would hide a broken channel behind an empty
    scan result, which is the failure this guards against.
    """
    ch = FakeScanChannel(present_ids={5})
    ch.raise_once(RuntimeError("canERR_HARDWARE"))
    found = _scan(ch, monkeypatch, ids=[5], rounds=2)
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert (
        "canERR_HARDWARE" in warnings
    ), f"A genuine read error must be reported, got {warnings}"
    # One bad read must not abort discovery: the motor is still found.
    assert found == [
        5
    ], f"The scan must survive the read error and keep its finds, got {found}"


class _ErrorOnReplyScanChannel(FakeScanChannel):
    """Scan channel whose failure lands in the *reply* window, not the drain.

    ``raise_once`` alone is consumed by the pre-scan drain, so it never
    reaches the reply-collection read. Arming the error when the first
    probe is written puts it in the window instead, covering the other
    read site.
    """

    def __init__(self, present_ids: set[int], exc: BaseException) -> None:
        """Store the error to arm once probing starts."""
        super().__init__(present_ids=present_ids)
        self._armed = exc

    def write(self, frame: FakeFrame) -> None:
        """Write the probe, then arm the error for the reply read."""
        super().write(frame)
        if self._armed is not None:
            self.raise_once(self._armed)
            self._armed = None


def test_scan_bus_read_error_in_reply_window_is_reported(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """A read fault while collecting replies is surfaced and survivable.

    Covers the reply-window read specifically -- the pre-scan drain is a
    separate read site with its own handler.
    """
    ch = _ErrorOnReplyScanChannel({5}, RuntimeError("canERR_NOMSG_FAKE"))
    found = _scan(ch, monkeypatch, ids=[5], rounds=3)
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert (
        "canERR_NOMSG_FAKE" in warnings
    ), f"A fault while collecting replies must be surfaced, got {warnings}"
    assert found == [
        5
    ], f"The scan must continue past the bad read, got {found}"


def test_scan_bus_no_msg_during_scan_is_not_logged_as_error(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """An empty bus is silent -- CanNoMsg must not be reported as a fault.

    The counterpart to the test above: read timeouts are the normal idle
    signal and would otherwise flood the log on every quiet scan.
    """
    ch = FakeScanChannel(present_ids=set())
    found = _scan(ch, monkeypatch, ids=[1, 2], rounds=2)
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert found == [], f"An empty bus must yield an empty list, got {found}"
    assert (
        "read error" not in warnings
    ), f"CanNoMsg is silence, not a fault, got {warnings}"


def test_scan_bus_returns_empty_when_channel_open_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel that cannot be opened returns empty rather than raising."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    fake = patch_canlib(
        monkeypatch, FakeCanlib(FakeScanChannel(present_ids={5}))
    )

    def _boom(*_a: Any, **_k: Any) -> FakeChannel:
        raise RuntimeError("channel busy")

    monkeypatch.setattr(fake, "openChannel", _boom)
    assert (
        ActuatorMyActuator.scan_bus(channel=0, ids=[5]) == []
    ), "A channel that cannot be opened must return empty, not raise."


def test_scan_bus_closes_channel_after_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scan releases its own channel (busOff + close) when done."""
    ch = FakeScanChannel(present_ids={5})
    _scan(ch, monkeypatch, ids=[5], rounds=1)
    assert ch.bus_off_calls >= 1, (
        "The scan must take its channel bus-off when done, got"
        f" {ch.bus_off_calls}"
    )
    assert (
        ch.close_calls >= 1
    ), f"The scan must close its own channel, got {ch.close_calls}"


def test_scan_bus_closes_channel_when_bus_on_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial open (bus-on raising) still closes the channel, no leak.

    Kvaser channels are typically exclusive: if openChannel succeeds but
    busOn raises, the handle must be released (else the next scan or an
    actuator construction hits "channel busy"). The scan still returns an
    empty list rather than propagating the error.
    """
    ch = FakeScanChannel(present_ids={5})

    def _boom() -> None:
        raise RuntimeError("bus-on failed")

    monkeypatch.setattr(ch, "busOn", _boom)
    found = _scan(ch, monkeypatch, ids=[5], rounds=1)
    assert found == [], f"A failed bus-on must yield an empty scan, got {found}"
    assert (
        ch.close_calls >= 1
    ), f"A partial open must still close the channel, got {ch.close_calls}"


# --------------------------------------------------------------------------- #
# Silent-scan classification: dead bus vs quiet bus
# --------------------------------------------------------------------------- #


class _DeadBusScanChannel(FakeChannel):
    """Fake channel modeling a physically broken bus.

    Writes queue but are never acknowledged (``writeSync`` always times
    out), every TX attempt surfaces a bus-error frame on RX, and the
    controller reports BUS_OFF -- exactly what a shorted / unterminated /
    bitrate-mismatched bus looks like through canlib.
    """

    def __init__(self) -> None:
        """Start with a BUS_OFF controller status."""
        super().__init__()
        self.status = 0x2  # canlib Stat.BUS_OFF

    def write(self, frame: FakeFrame) -> None:
        """Queue the write and emit a bus-error frame, like a faulted bus."""
        super().write(frame)
        self.push(FakeFrame(id_=0, data=b"\x00" * 4, dlc=4, flags=ERROR_FRAME))

    def writeSync(self, *_: Any, **__: Any) -> None:
        """Time out: nothing ever ACKs, so the TX queue never drains."""
        raise RuntimeError("canERR_TIMEOUT")

    def readStatus(self) -> int:
        """Report the faulted controller status."""
        return self.status


def test_scan_bus_dead_bus_is_logged_as_wiring_error(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """Probes never ACKed -> ERROR with the physical-layer checklist.

    "Motors are powered" and "the scan heard nothing" can both be true
    when the wiring is broken; without this classification that state is
    indistinguishable from an unpowered bus and gets misdiagnosed.
    """
    found = _scan(_DeadBusScanChannel(), monkeypatch, ids=[1, 2], rounds=2)
    assert found == [], f"A dead bus must yield an empty scan, got {found}"
    errors = " ".join(str(c[0][0]) for c in spy_logger.error.call_args_list)
    assert (
        "no probe was ever acknowledged" in errors
    ), f"An unACKed bus must be named as a wiring fault, got {errors}"
    assert (
        "termination" in errors
    ), f"The wiring checklist must mention termination, got {errors}"


def test_scan_bus_acked_but_silent_is_logged_as_alive(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """ACKed probes with zero replies -> WARNING that the bus is alive."""
    found = _scan(FakeScanChannel(present_ids=set()), monkeypatch, ids=[7])
    assert found == [], f"An alive but silent bus finds no motors, got {found}"
    warnings = " ".join(str(c[0][0]) for c in spy_logger.warning.call_args_list)
    assert (
        "alive" in warnings
    ), f"ACKed probes with no replies must be reported as alive, got {warnings}"
    assert not spy_logger.error.call_args_list, (
        "An alive bus is a warning, not an error, got"
        f" {spy_logger.error.call_args_list}"
    )


def test_scan_bus_success_emits_no_bus_diagnosis(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """A scan that finds motors logs neither fault nor alive-but-silent."""
    found = _scan(FakeScanChannel(present_ids={5}), monkeypatch, ids=[5])
    assert found == [
        5
    ], f"A successful scan must return its motors, got {found}"
    assert not spy_logger.error.call_args_list, (
        "A successful scan must diagnose nothing, got"
        f" {spy_logger.error.call_args_list}"
    )


class _RunAttemptChannel(FakeScanChannel):
    """Tries to start a run on the channel while the scan sends a probe."""

    def __init__(self, present_ids: set[int]) -> None:
        """Answer like ``FakeScanChannel``; no run attempted yet."""
        super().__init__(present_ids=present_ids)
        self.run_refused: bool | None = None

    def write(self, frame: FakeFrame) -> None:
        """On the first probe, record whether a run could take the lock."""
        if self.run_refused is None:
            try:
                with CanBusLock(0, "run"):
                    self.run_refused = False
            except CanBusBusyError:
                self.run_refused = True
        super().write(frame)


def test_scan_bus_is_refused_during_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan's zero-speed probes would brake the run's motors.

    It raises rather than returning empty, so the dashboard reports a busy
    bus instead of a dead one, and it sends nothing.
    """
    ch = FakeScanChannel(present_ids={5})

    with (
        CanBusLock(0, "run"),
        pytest.raises(
            CanBusBusyError, match="A FlowGames run is using CAN channel 0"
        ),
    ):
        _scan(ch, monkeypatch, ids=[5])

    assert ch.writes == [], "A refused scan must send no probe"
    assert not ch.bus_on, "A refused scan must not go bus-on"


def test_scan_bus_keeps_runs_off_the_channel_while_it_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scan holds the operator lock while probing, then releases it."""
    ch = _RunAttemptChannel(present_ids={5})

    found = _scan(ch, monkeypatch, ids=[5], rounds=1)

    assert found == [5], f"The scan must still find motor 5, got {found}"
    assert ch.run_refused is True, "A run must be refused while the scan probes"
    with CanBusLock(0, "run") as run:
        assert run.held, "The scan must release its lock when done"


def test_scan_bus_releases_its_lock_when_the_channel_will_not_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel that cannot be opened leaves no lock behind."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    fake = patch_canlib(
        monkeypatch, FakeCanlib(FakeScanChannel(present_ids={5}))
    )

    def _boom(*_a: Any, **_k: Any) -> FakeChannel:
        raise RuntimeError("canERR_NOTFOUND")

    monkeypatch.setattr(fake, "openChannel", _boom)

    assert (
        ActuatorMyActuator.scan_bus(channel=0, ids=[5]) == []
    ), "A channel that cannot be opened must still return empty"
    with CanBusLock(0, "run") as run:
        assert run.held, "A failed open must release the scan's lock"


@pytest.mark.parametrize(
    "overrides",
    [
        {"ids": []},
        {"ids": [0]},
        {"ids": [33]},
        {"ids": [True]},
        {"rounds": 0},
        {"rounds": 1.5},
        {"reply_window_ms": 0},
        {"inter_frame_delay_s": float("nan")},
    ],
)
def test_invalid_scan_never_opens_channel(monkeypatch, overrides) -> None:
    """Invalid discovery requests must fail before sending any CAN frames."""
    from unittest.mock import MagicMock

    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    open_channel = MagicMock()
    monkeypatch.setattr(ActuatorMyActuator, "_open_scan_channel", open_channel)
    with pytest.raises(
        ValueError, match=r"IDs|rounds|reply_window|inter_frame"
    ):
        ActuatorMyActuator.scan_bus(channel=0, **overrides)
    open_channel.assert_not_called()
