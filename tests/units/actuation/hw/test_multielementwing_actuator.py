"""ActuatorMultiElementWing against the fake Teensy, no hardware.

The driver opens its port through ``_open_port``, which
``tests/support/fake_teensy.patch_teensy`` points at a ``FakeTeensy``. The
driver runs on real time; the tests keep it short with small timeouts in
the config and drive telemetry with ``fake.tick()``.
"""

import math
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import serial

from flowgames.actuation.multielementwing import config as config_module
from flowgames.actuation.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.actuation.multielementwing.hw import actuator as actuator_module
from flowgames.actuation.multielementwing.hw.actuator import (
    FEEDBACK_NAMES,
    FEEDBACK_SIZE,
    ActuatorMultiElementWing,
    aoa_sine_pose,
    coords_to_command,
)
from flowgames.actuation.multielementwing.protocol import (
    N_COORDS,
    PROTOCOL_VERSION,
    MsgType,
    Status,
    encode_frame,
    move_to,
    set_target,
    start_stream,
    tare,
)
from flowgames.usb import UsbSerialPort
from tests.support.fake_teensy import FakeTeensy, patch_teensy

# Feedback indices, by name from the driver's layout.
REFUSED = FEEDBACK_NAMES.index("target_refused")
MOVING = FEEDBACK_NAMES.index("moving")
PATH_BLOCKED = FEEDBACK_NAMES.index("path_blocked")
ADC_ERROR = FEEDBACK_NAMES.index("adc_error")
LAST_STATUS = FEEDBACK_NAMES.index("last_status")

START_POSE = [0.5] * N_COORDS
HOME_POSE = [0.3 + 0.01 * i for i in range(N_COORDS)]


def _wait_until(condition: Callable[[], bool], timeout_s: float = 1.0) -> None:
    """Poll ``condition`` until it holds; fail after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "Condition never became true"
        time.sleep(0.001)


def _types(fake: FakeTeensy) -> list[int]:
    """Command types the fake received, in order."""
    return [frame.msg_type for frame in fake.received]


def _sent_targets(fake: FakeTeensy) -> list[bytes]:
    """Payloads of every SET_TARGET the fake received, in order."""
    return [
        f.payload for f in fake.received if f.msg_type == MsgType.SET_TARGET
    ]


def _with(**coords: float) -> list[float]:
    """START_POSE with some coordinates changed, e.g. ``_with(c2=0.6)``."""
    pose = list(START_POSE)
    for name, value in coords.items():
        pose[int(name[1:])] = value
    return pose


def _warnings(log: MagicMock) -> list[str]:
    """Every warning message the spied logger received."""
    return [str(call.args[0]) for call in log.warning.call_args_list]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTeensy:
    """A fake Teensy at the start pose, wired in as the driver's port."""
    return patch_teensy(monkeypatch, FakeTeensy(initial_pose=START_POSE))


@pytest.fixture
def make_config() -> Callable[..., ActuatorConfigMultiElementWing]:
    """Config factory with short timeouts, so failure paths stay fast."""

    def _make(**overrides: Any) -> ActuatorConfigMultiElementWing:
        values: dict[str, Any] = {
            "port": "fake-port",
            "reply_timeout_s": 0.02,
            "wait_timeout_s": 0.2,
        }
        values.update(overrides)
        return ActuatorConfigMultiElementWing(**values)

    return _make


@pytest.fixture
def make_actuator(
    fake: FakeTeensy,
    make_config: Callable[..., ActuatorConfigMultiElementWing],
) -> Iterator[Callable[..., ActuatorMultiElementWing]]:
    """Build drivers on the fake's port; close them all at teardown.

    Depends on ``fake`` so no driver built here can open a real port.
    """
    built: list[ActuatorMultiElementWing] = []

    def _make(**overrides: Any) -> ActuatorMultiElementWing:
        actuator = ActuatorMultiElementWing(make_config(**overrides))
        built.append(actuator)
        return actuator

    yield _make
    for actuator in built:
        actuator.close()


@pytest.fixture
def make_ready(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> Callable[..., ActuatorMultiElementWing]:
    """Build a driver that has received its first telemetry frame."""

    def _make(**overrides: Any) -> ActuatorMultiElementWing:
        actuator = make_actuator(**overrides)
        fake.tick()
        _wait_until(lambda: actuator.latest_telemetry() is not None)
        return actuator

    return _make


# --------------------------------------------------------------------- #
# 3.1 Construction
# --------------------------------------------------------------------- #
def test_construction_says_hello_then_starts_stream(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """The driver opens config.port, sends HELLO, then START_STREAM."""
    actuator = make_actuator()
    cfg = actuator.config
    assert fake.port == "fake-port", "The driver must open config.port"
    assert _types(fake) == [
        MsgType.HELLO,
        MsgType.START_STREAM,
    ], "Construction must be exactly HELLO, then START_STREAM"
    assert fake.received[1].payload == start_stream(
        cfg.period_us, cfg.max_step_deg, cfg.watchdog_ms
    ), "START_STREAM must carry the configured period, step and watchdog"
    assert fake.streaming, "The setup must stream after construction"


def test_construction_moves_nothing(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """After construction the setup holds its pose while the ticks run."""
    make_actuator()
    fake.tick(10)
    assert fake.target == pytest.approx(
        START_POSE
    ), "Construction must not change the target"
    assert fake.applied == pytest.approx(START_POSE), "The setup must not move"


@pytest.mark.parametrize(
    ("hello", "match"),
    [
        ({"version": PROTOCOL_VERSION + 1}, "version"),
        ({"n_coords": N_COORDS - 1}, "coordinates"),
        ({"n_forces": 7}, "forces"),
    ],
)
def test_wrong_hello_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., ActuatorConfigMultiElementWing],
    hello: dict[str, Any],
    match: str,
) -> None:
    """A firmware with another version or counts is refused; port closed."""
    fake = patch_teensy(monkeypatch, FakeTeensy(**hello))
    with pytest.raises(ConnectionError, match=match):
        ActuatorMultiElementWing(make_config())
    assert _types(fake) == [
        MsgType.HELLO
    ], "Nothing may be sent to a firmware that speaks another protocol"
    assert not fake.is_open, "A failed construction must close the port"


def test_lost_hello_ack_is_resent_once(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """One lost HELLO_ACK is survived by resending HELLO once."""
    fake.drop(MsgType.HELLO_ACK)
    make_actuator()
    assert _types(fake) == [
        MsgType.HELLO,
        MsgType.HELLO,
        MsgType.START_STREAM,
    ], "A lost reply must be resent once, then construction goes on"


def test_silent_teensy_times_out(
    fake: FakeTeensy,
    make_config: Callable[..., ActuatorConfigMultiElementWing],
) -> None:
    """Two lost replies in a row raise TimeoutError and close the port."""
    fake.drop(MsgType.HELLO_ACK, count=2)
    with pytest.raises(TimeoutError, match="HELLO"):
        ActuatorMultiElementWing(make_config())
    assert not fake.is_open, "A failed construction must close the port"


def test_no_tare_by_default(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Without tare_on_start the load cells are not zeroed."""
    make_actuator()
    assert MsgType.TARE not in _types(fake), "TARE must be opt-in"


def test_tare_on_start(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """tare_on_start sends TARE with tare_samples after START_STREAM."""
    make_actuator(tare_on_start=True, tare_samples=100)
    assert _types(fake) == [
        MsgType.HELLO,
        MsgType.START_STREAM,
        MsgType.TARE,
    ], "TARE must follow START_STREAM"
    assert fake.received[2].payload == tare(
        100
    ), "TARE must average the configured number of samples"
    assert fake.tared, "The setup must be tared after construction"


def test_tare_that_never_answers_times_out(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., ActuatorConfigMultiElementWing],
) -> None:
    """A TARE without ACK raises after tare_timeout_s, without a resend."""
    monkeypatch.setattr(config_module, "_TARE_MARGIN_S", 0.0)
    fake = patch_teensy(
        monkeypatch, FakeTeensy(initial_pose=START_POSE, tare_ticks=None)
    )
    with pytest.raises(TimeoutError, match="TARE"):
        ActuatorMultiElementWing(
            make_config(tare_on_start=True, tare_samples=5)
        )
    assert (
        _types(fake).count(MsgType.TARE) == 1
    ), "TARE is not idempotent in time: it must not be resent"
    assert not fake.is_open, "A failed construction must close the port"


@pytest.mark.parametrize(
    ("tare_on_start", "expected"),
    [
        (False, [MsgType.HELLO, MsgType.START_STREAM, MsgType.MOVE_TO]),
        (
            True,
            [
                MsgType.HELLO,
                MsgType.START_STREAM,
                MsgType.MOVE_TO,
                MsgType.TARE,
            ],
        ),
    ],
)
def test_home_pose_moves_home_before_the_tare(
    fake: FakeTeensy,
    make_actuator: Callable[..., ActuatorMultiElementWing],
    tare_on_start: bool,
    expected: list[MsgType],
) -> None:
    """With home_pose, construction sends MOVE_TO home, then TARE if set."""
    actuator = make_actuator(home_pose=HOME_POSE, tare_on_start=tare_on_start)
    cfg = actuator.config
    assert (
        _types(fake) == expected
    ), "The setup must move home after START_STREAM and be tared there"
    assert fake.received[2].payload == move_to(
        HOME_POSE, cfg.move_to_step_deg, cfg.move_to_step_delay_ms
    ), "MOVE_TO must carry the home pose and the configured step and delay"
    assert fake.applied == pytest.approx(
        HOME_POSE
    ), "The setup must stand at the home pose after construction"


def test_settle_time_comes_between_the_home_move_and_the_tare(
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeTeensy,
    make_actuator: Callable[..., ActuatorMultiElementWing],
) -> None:
    """With a tare, the driver waits tare_settle_s after homing, then tares."""
    waits: list[tuple[float, list[int]]] = []
    monkeypatch.setattr(
        actuator_module,
        "_settle",
        lambda seconds: waits.append((seconds, _types(fake))),
    )
    make_actuator(home_pose=HOME_POSE, tare_on_start=True, tare_settle_s=1.5)
    assert waits == [
        (1.5, [MsgType.HELLO, MsgType.START_STREAM, MsgType.MOVE_TO])
    ], "The setup must settle at home for tare_settle_s before TARE"
    assert _types(fake)[-1] == MsgType.TARE, "TARE follows the settle time"


def test_no_settle_time_without_a_tare(
    monkeypatch: pytest.MonkeyPatch,
    make_actuator: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Without tare_on_start the driver does not wait after homing."""
    waits: list[float] = []
    monkeypatch.setattr(actuator_module, "_settle", waits.append)
    make_actuator(home_pose=HOME_POSE, tare_settle_s=1.5)
    assert not waits, "The settle time only precedes a tare"


def test_commands_after_homing_build_on_the_home_pose(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A partial command after homing keeps the other home coordinates."""
    actuator = make_actuator(home_pose=HOME_POSE)
    actuator.apply({0: 0.0})
    assert _sent_targets(fake) == [
        set_target([0.5, *HOME_POSE[1:]])
    ], "The commanded pose after construction must be the home pose"


def test_refused_home_pose_fails_construction(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., ActuatorConfigMultiElementWing],
) -> None:
    """A home pose the firmware refuses raises; no TARE, port closed."""
    fake = patch_teensy(
        monkeypatch,
        FakeTeensy(initial_pose=START_POSE, infeasible=lambda _: True),
    )
    with pytest.raises(RuntimeError, match="MOVE_TO"):
        ActuatorMultiElementWing(
            make_config(home_pose=HOME_POSE, tare_on_start=True)
        )
    assert MsgType.TARE not in _types(
        fake
    ), "The load cells must not be tared away from the home pose"
    assert not fake.is_open, "A failed construction must close the port"


def test_close_stops_rx_and_closes_port(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """close() stops the RX thread and closes the port; twice is fine."""
    actuator = make_actuator()
    actuator.close()
    actuator.close()
    assert not fake.is_open, "close() must close the port"
    _wait_until(lambda: not actuator._rx_thread.is_alive())


# --------------------------------------------------------------------- #
# 3.2 RX thread
# --------------------------------------------------------------------- #
def test_telemetry_reaches_the_driver(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A tick's telemetry frame becomes the driver's latest sample."""
    actuator = make_actuator()
    assert (
        actuator.latest_telemetry() is None
    ), "Before the first tick there is no telemetry"
    fake.tick()
    _wait_until(lambda: actuator.latest_telemetry() is not None)
    sample = actuator.latest_telemetry()
    assert sample is not None, "The sample must stay available"
    assert sample.applied == pytest.approx(
        START_POSE
    ), "The decoded sample must carry the setup's pose"


def test_latest_telemetry_is_the_newest(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Frames that arrive in one read all count; the newest one wins."""
    actuator = make_actuator()
    fake.tick(5)

    def _newest_is_4() -> bool:
        sample = actuator.latest_telemetry()
        return sample is not None and sample.tick == 4

    _wait_until(_newest_is_4)


def test_bad_frames_are_skipped(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_actuator: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Garbage and undecodable frames are skipped; the next frame counts."""
    actuator = make_actuator()
    fake.inject(b"\x00\xa5garbage")
    fake.inject(encode_frame(MsgType.TELEMETRY, 0, b"short"))
    fake.inject(encode_frame(0x99, 0, b""))
    fake.tick()
    _wait_until(lambda: actuator.latest_telemetry() is not None)
    warnings = " ".join(_warnings(spy_logger))
    assert "TELEMETRY" in warnings, "An undecodable frame must be warned"
    assert "0x99" in warnings, "An unexpected frame type must be warned"


def test_keepalive_ping_when_idle(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Without commands the RX thread pings to feed the watchdog."""
    make_actuator(watchdog_ms=40)
    _wait_until(lambda: MsgType.PING in _types(fake))


def test_keepalive_waits_a_quarter_watchdog(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """No PING is sent before a quarter of the watchdog has passed."""
    make_actuator(watchdog_ms=2000)
    time.sleep(0.05)
    assert MsgType.PING not in _types(
        fake
    ), "With a 2 s watchdog, no PING is due within 0.5 s"


def test_keepalive_acks_do_not_disturb_requests(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """The RX thread drops PING ACKs; replies to commands stay apart."""
    actuator = make_actuator(watchdog_ms=40)
    _wait_until(lambda: _types(fake).count(MsgType.PING) >= 3)
    with actuator._cond:
        assert (
            not actuator._replies
        ), "Replies nobody waits for must not pile up"


def test_empty_read_is_not_an_error(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_actuator: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Pyserial's zero-byte read on macOS is retried without a warning."""
    actuator = make_actuator()
    fake.fail_reads(
        serial.SerialException(
            "device reports readiness to read but returned no data"
        ),
        count=3,
    )
    _wait_until(lambda: fake.failing_reads == 0)
    fake.tick()
    _wait_until(lambda: actuator.latest_telemetry() is not None)
    assert not any(
        "RX error" in w for w in _warnings(spy_logger)
    ), "A zero-byte read is not an error"


def test_read_errors_are_survived_and_rate_limited(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_actuator: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Real read errors are logged (at most 3 in a row) and survived."""
    actuator = make_actuator()
    fake.fail_reads(serial.SerialException("boom"), count=5)
    _wait_until(lambda: fake.failing_reads == 0)
    fake.tick()
    _wait_until(lambda: actuator.latest_telemetry() is not None)
    errors = [w for w in _warnings(spy_logger) if "RX error" in w]
    assert len(errors) == 3, "A burst of errors must not flood the log"


# --------------------------------------------------------------------- #
# 3.3 apply(cmd): SET_TARGET
# --------------------------------------------------------------------- #
def test_apply_maps_commands_to_coordinates(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A full command in [-1, 1] is sent as the target (v + 1) / 2."""
    actuator = make_ready()
    values = [-1.0, -0.5, 0.0, 0.5, 1.0, 0.2] * 2
    assert (
        actuator.apply(dict(enumerate(values))) == {}
    ), "Hardware apply() publishes nothing"
    assert _sent_targets(fake) == [
        set_target([(v + 1) / 2 for v in values])
    ], "One SET_TARGET with every coordinate mapped to [0, 1]"
    assert fake.target == pytest.approx(
        [(v + 1) / 2 for v in values]
    ), "The setup must take the mapped target"


def test_partial_command_keeps_other_coordinates(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Unnamed coordinates keep their commanded value across commands."""
    actuator = make_ready()
    actuator.apply({2: 0.2})
    actuator.apply({5: -0.2})
    assert _sent_targets(fake) == [
        set_target(_with(c2=0.6)),
        set_target(_with(c2=0.6, c5=0.4)),
    ], "Each command changes only its own coordinates"


def _band(index: int, low: float, high: float) -> dict[str, list[float]]:
    """Config overrides with one band set and the whole range elsewhere."""
    coord_min = [0.0] * N_COORDS
    coord_max = [1.0] * N_COORDS
    coord_min[index] = low
    coord_max[index] = high
    return {"coord_min": coord_min, "coord_max": coord_max}


@pytest.mark.parametrize(
    ("value", "coord"), [(-1.0, 0.2), (0.0, 0.4), (1.0, 0.6)]
)
def test_command_maps_into_the_band(
    fake: FakeTeensy,
    make_ready: Callable[..., ActuatorMultiElementWing],
    value: float,
    coord: float,
) -> None:
    """[-1, 1] maps linearly onto [coord_min, coord_max] of its coordinate."""
    actuator = make_ready(**_band(2, 0.2, 0.6))
    actuator.apply({2: value})
    assert fake.target == pytest.approx(
        _with(c2=coord)
    ), "Both ends and the middle of [-1, 1] must land on the band"


def test_zero_width_band_holds_the_coordinate(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A band with coord_min == coord_max holds the coordinate there."""
    actuator = make_ready(**_band(0, 0.3, 0.3))
    for value in (-1.0, 0.7, 1.0):
        actuator.apply({0: value})
        assert fake.target[0] == pytest.approx(
            0.3
        ), "Every command must hold a zero-width coordinate at its band"


def test_move_to_maps_into_the_band(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """apply(wait=True) maps through the band like SET_TARGET."""
    actuator = make_ready(**_band(5, 0.1, 0.3))
    actuator.apply({5: 1.0}, wait=True)
    assert fake.applied == pytest.approx(
        _with(c5=0.3)
    ), "A reset move must stay inside the band"


def test_empty_command_sends_nothing(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """An empty command is valid and sends no frame."""
    actuator = make_ready()
    actuator.apply({})
    assert not _sent_targets(fake), "An empty command must not send"


def test_apply_waits_for_the_ack_not_the_motion(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """apply() returns on the ACK; the setup moves with the next ticks."""
    actuator = make_ready()
    actuator.apply({11: 1.0})
    assert fake.applied == pytest.approx(
        START_POSE
    ), "No tick ran: apply() must not have waited for the motion"


def test_first_apply_needs_telemetry(
    fake: FakeTeensy, make_actuator: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Without telemetry the commanded pose is unknown: apply() raises."""
    actuator = make_actuator(feedback_stale_after_s=0.05)
    with pytest.raises(TimeoutError, match="telemetry"):
        actuator.apply({0: 0.0})
    assert not _sent_targets(fake), "Nothing may be sent without a pose"


def test_refused_target_warns_and_does_not_raise(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_ready: Callable[..., ActuatorMultiElementWing],
) -> None:
    """An infeasible target is a warning and a flag, never an exception."""
    fake.infeasible = lambda coords: coords[0] > 0.9
    actuator = make_ready()
    actuator.apply({0: 1.0})
    assert actuator.target_refused, "The refusal must be flagged"
    assert any(
        "INFEASIBLE_TARGET" in w for w in _warnings(spy_logger)
    ), "The refusal must be logged with its status"
    assert fake.target == pytest.approx(
        START_POSE
    ), "The setup keeps its previous target"


def test_refused_value_is_not_carried_into_the_next_command(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """After a refusal, the next command builds on the last accepted pose."""
    fake.infeasible = lambda coords: coords[0] > 0.9
    actuator = make_ready()
    actuator.apply({0: 1.0})
    actuator.apply({1: 0.2})
    assert _sent_targets(fake)[-1] == set_target(
        _with(c1=0.6)
    ), "The refused coordinate must fall back to its accepted value"
    assert not actuator.target_refused, "An accepted target clears the flag"


def test_lost_ack_is_resent_once(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """One lost SET_TARGET ACK is survived by resending the same target."""
    actuator = make_ready()
    fake.drop(MsgType.ACK, cmd_type=MsgType.SET_TARGET)
    actuator.apply({3: 0.0})
    assert (
        _sent_targets(fake) == [set_target(START_POSE)] * 2
    ), "The same target must be resent once"


def test_resends_are_counted(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Every resend after a lost reply increases ``resends`` by one."""
    actuator = make_ready()
    assert actuator.resends == 0, "A clean start has resent nothing"
    fake.drop(MsgType.ACK, cmd_type=MsgType.SET_TARGET)
    actuator.apply({3: 0.0})
    actuator.apply({3: 0.2})
    assert actuator.resends == 1, "Only the lost reply is resent"


def test_ack_lost_twice_raises(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Two lost ACKs in a row are a transport failure: apply() raises."""
    actuator = make_ready()
    fake.drop(MsgType.ACK, count=2, cmd_type=MsgType.SET_TARGET)
    with pytest.raises(TimeoutError, match="SET_TARGET"):
        actuator.apply({3: 0.0})


@pytest.mark.parametrize("key", [-1, N_COORDS])
def test_key_outside_the_coordinates_raises(
    fake: FakeTeensy,
    make_ready: Callable[..., ActuatorMultiElementWing],
    key: int,
) -> None:
    """A key that names no coordinate raises ValueError; nothing is sent."""
    actuator = make_ready()
    with pytest.raises(ValueError, match="coordinate"):
        actuator.apply({0: 0.0, key: 0.0})
    assert not _sent_targets(fake), "A bad command must not be sent at all"


def test_other_refusal_raises(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A status that is no target refusal (WRONG_STATE) raises."""
    actuator = make_ready()
    fake.streaming = False
    with pytest.raises(RuntimeError, match="WRONG_STATE"):
        actuator.apply({0: 0.0})


# --------------------------------------------------------------------- #
# 3.4 apply(cmd, wait=True): MOVE_TO
# --------------------------------------------------------------------- #
def _apply_in_thread(
    actuator: ActuatorMultiElementWing, command: dict[int, float]
) -> tuple[threading.Thread, list[BaseException]]:
    """Run apply(command, wait=True) in a thread; collect what it raises."""
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            actuator.apply(command, wait=True)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread, errors


def test_wait_sends_one_move_to(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """apply(wait=True) is one MOVE_TO with the configured speed."""
    actuator = make_ready()
    before = len(fake.received)
    actuator.apply({2: 0.2, 5: -0.2}, wait=True)
    cfg = actuator.config
    goal = _with(c2=0.6, c5=0.4)
    assert [f.msg_type for f in fake.received[before:]] == [
        MsgType.MOVE_TO
    ], "A reset must be exactly one MOVE_TO, no SET_TARGET"
    assert fake.received[-1].payload == move_to(
        goal, cfg.move_to_step_deg, cfg.move_to_step_delay_ms
    ), "MOVE_TO must carry the goal and the configured step and delay"
    assert fake.applied == pytest.approx(
        goal
    ), "The setup must stand at the goal"


def test_move_to_blocks_until_its_ack(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """apply(wait=True) returns only after the ACK; busy meanwhile."""
    fake.move_to_ticks = 3
    actuator = make_ready()
    thread, errors = _apply_in_thread(actuator, {0: 0.0})
    _wait_until(lambda: actuator.teensy_busy)
    assert thread.is_alive(), "apply(wait=True) must block during MOVE_TO"
    fake.tick(3)
    thread.join(timeout=1.0)
    assert not thread.is_alive(), "apply(wait=True) must return on the ACK"
    assert not errors, "A MOVE_TO answered OK must not raise"
    assert not actuator.teensy_busy, "The busy flag must clear after MOVE_TO"


def test_no_keepalive_while_move_to_blocks(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """No PING is queued at a Teensy that cannot read during MOVE_TO."""
    fake.move_to_ticks = None
    actuator = make_ready(watchdog_ms=40, wait_timeout_s=0.5)
    thread, _ = _apply_in_thread(actuator, {0: 0.0})
    _wait_until(lambda: MsgType.MOVE_TO in _types(fake))
    time.sleep(0.1)  # ten keepalive periods
    after_move = _types(fake)[_types(fake).index(MsgType.MOVE_TO) + 1 :]
    assert actuator.teensy_busy, "The MOVE_TO must still be in progress"
    assert (
        MsgType.PING not in after_move
    ), "The keepalive must pause while the Teensy is blocked"
    thread.join(timeout=1.0)


def test_move_to_timeout_raises_without_resend(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A MOVE_TO without ACK raises after wait_timeout_s; never resent."""
    fake.move_to_ticks = None
    actuator = make_ready(wait_timeout_s=0.05)
    with pytest.raises(TimeoutError, match="MOVE_TO"):
        actuator.apply({0: 0.0}, wait=True)
    assert (
        _types(fake).count(MsgType.MOVE_TO) == 1
    ), "A blocking move must never be resent"
    assert not actuator.teensy_busy, "The busy flag must clear on timeout"


def test_move_to_sets_the_commanded_pose(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """After a MOVE_TO, partial commands build on its goal."""
    actuator = make_ready()
    actuator.apply({2: 0.2}, wait=True)
    actuator.apply({5: -0.2})
    assert _sent_targets(fake) == [
        set_target(_with(c2=0.6, c5=0.4))
    ], "The SET_TARGET after a MOVE_TO must keep the MOVE_TO's goal"


def test_refused_move_to_warns_and_does_not_raise(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_ready: Callable[..., ActuatorMultiElementWing],
) -> None:
    """An infeasible MOVE_TO goal is handled like a refused target."""
    fake.infeasible = lambda coords: coords[0] > 0.9
    actuator = make_ready()
    actuator.apply({0: 1.0}, wait=True)
    assert actuator.target_refused, "The refusal must be flagged"
    assert any(
        "INFEASIBLE_TARGET" in w for w in _warnings(spy_logger)
    ), "The refusal must be logged with its status"
    assert fake.applied == pytest.approx(START_POSE), "The setup must not move"
    actuator.apply({1: 0.2})
    assert _sent_targets(fake) == [
        set_target(_with(c1=0.6))
    ], "The refused goal must not become the commanded pose"


def test_move_to_detail_is_kept(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """The MOVE_TO ACK (detail 1: no hysteresis compensation) is kept."""
    fake.move_to_detail = 1
    actuator = make_ready()
    actuator.apply({0: 0.0}, wait=True)
    ack = actuator.last_ack
    assert ack is not None, "The last ACK must be kept"
    assert (ack.cmd_type, ack.status, ack.detail) == (
        MsgType.MOVE_TO,
        Status.OK,
        1,
    ), "last_ack must be the MOVE_TO's ACK with its detail"


def test_failed_move_to_raises_and_resyncs_the_pose(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """MOTION_FAILED raises; the pose is re-read from fresh telemetry."""
    fake.move_to_status = Status.MOTION_FAILED
    actuator = make_ready()
    with pytest.raises(RuntimeError, match="MOTION_FAILED"):
        actuator.apply({2: 0.2}, wait=True)
    fake.tick()  # first frame after the move: target = where the setup stopped
    actuator.apply({5: -0.2})
    assert _sent_targets(fake) == [
        set_target(_with(c2=0.6, c5=0.4))
    ], "After a failed move, commands must start from the setup's new target"


# --------------------------------------------------------------------- #
# 3.5 Sinusoidal angle-of-attack sweep
# --------------------------------------------------------------------- #
# The default sweep: element 1, t = 0.3 +- 0.1, period 4 s, at 50 Hz.
AOA_CENTER = 0.3
AOA_AMPLITUDE = 0.1
AOA_PERIOD_S = 4.0
TICK_S = 0.02
T_INDEX = (2, 5, 8, 11)  # t of elements 1..4


def _sine(time_s: float, elements: tuple[int, ...] = (1,)) -> list[float]:
    return aoa_sine_pose(
        START_POSE,
        elements,
        AOA_CENTER,
        AOA_AMPLITUDE,
        AOA_PERIOD_S,
        time_s,
    )


@pytest.mark.parametrize(
    ("fraction", "t_expected"),
    [
        (0.0, AOA_CENTER),
        (0.25, AOA_CENTER + AOA_AMPLITUDE),
        (0.5, AOA_CENTER),
        (0.75, AOA_CENTER - AOA_AMPLITUDE),
        (1.0, AOA_CENTER),
    ],
)
def test_aoa_sine_pose_values(fraction: float, t_expected: float) -> None:
    """T = center + amplitude * sin(2 pi time / period) on the element."""
    pose = _sine(fraction * AOA_PERIOD_S)
    assert pose[2] == pytest.approx(
        t_expected, abs=1e-12
    ), "Element 1's t must follow the sine"


def test_aoa_sine_pose_changes_only_the_chosen_t() -> None:
    """Only the chosen elements' t change; everything else is start_pose."""
    pose = _sine(1.0, elements=(1, 3))
    changed = [i for i in range(N_COORDS) if pose[i] != START_POSE[i]]
    assert changed == [
        T_INDEX[0],
        T_INDEX[2],
    ], "Only the t of elements 1 and 3 may change"
    assert pose[2] == pose[8], "All chosen elements follow the same sine"


def test_aoa_sine_pose_stays_in_unit_range() -> None:
    """Over a sampled period, every coordinate stays within [0, 1]."""
    for k in range(48):
        pose = _sine(k * AOA_PERIOD_S / 48, elements=(1, 2, 3, 4))
        assert all(
            0.0 <= c <= 1.0 for c in pose
        ), "A sine within [0, 1] must give only valid coordinates"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"center": 0.95}, r"\[0, 1\]"),
        ({"center": 0.05}, r"\[0, 1\]"),
        ({"elements": (0,)}, "element"),
        ({"elements": (5,)}, "element"),
        ({"period_s": 0.0}, "period"),
    ],
)
def test_aoa_sine_pose_rejects_bad_arguments(
    kwargs: dict[str, Any], match: str
) -> None:
    """A sine leaving [0, 1], an unknown element or no period raises."""
    args: dict[str, Any] = {
        "start_pose": START_POSE,
        "elements": (1,),
        "center": AOA_CENTER,
        "amplitude": AOA_AMPLITUDE,
        "period_s": AOA_PERIOD_S,
        "time_s": 0.0,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        aoa_sine_pose(**args)


def test_coords_to_command_inverts_the_mapping() -> None:
    """coords_to_command is the inverse of (v + 1) / 2."""
    command = coords_to_command([0.0, 0.25, 0.5, 1.0] * 3)
    assert command == {
        i: v for i, v in enumerate([-1.0, -0.5, 0.0, 1.0] * 3)
    }, "Coordinates must map back to [-1, 1], keyed by index"


def test_coords_to_command_inverts_the_band(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A pose inside the bands, sent as coords_to_command, is that pose."""
    bands = _band(2, 0.2, 0.6)
    bands["coord_min"][0] = bands["coord_max"][0] = 0.5
    actuator = make_ready(**bands)
    pose = _with(c2=0.3)
    actuator.apply(coords_to_command(pose, **bands))
    assert fake.target == pytest.approx(
        pose
    ), "The command must land on the pose, zero-width bands included"


def test_check_target_moves_nothing(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """check_target answers OK or refused; nothing moves, no flag changes."""
    fake.infeasible = lambda coords: coords[0] > 0.9
    actuator = make_ready()
    assert (
        actuator.check_target(_with(c2=0.3)).status == Status.OK
    ), "A feasible pose must be checked OK"
    assert (
        actuator.check_target(_with(c0=1.0)).status == Status.INFEASIBLE_TARGET
    ), "An infeasible pose must come back as a status"
    assert fake.target == pytest.approx(START_POSE), "Nothing may move"
    assert not actuator.target_refused, "A check is not a refused command"
    assert not _sent_targets(fake), "A check must not send SET_TARGET"


def test_aoa_sweep_against_the_fake(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """MOVE_TO the safe pose, stream one sine period, MOVE_TO back.

    The fake clock runs one tick per SET_TARGET, like the 50 Hz loop on
    the bench.
    """
    fake.move_to_ticks = 3
    # A long watchdog: the keepalive must not depend on how fast CI runs.
    actuator = make_ready(watchdog_ms=60_000)
    n_ticks = round(AOA_PERIOD_S / TICK_S)
    safe = _sine(0.0)
    assert all(
        actuator.check_target(pose).status == Status.OK
        for pose in [safe, *(_sine(k * TICK_S) for k in range(0, n_ticks, 8))]
    ), "The safe pose and the sampled sine must all be feasible"

    # Phase 1: MOVE_TO the safe pose; no telemetry while the Teensy blocks.
    before = len(fake.received)
    tick_before = fake.ticks
    thread, errors = _apply_in_thread(actuator, coords_to_command(safe))
    _wait_until(lambda: actuator.teensy_busy)
    fake.tick(3)
    thread.join(timeout=1.0)
    assert not errors, "The MOVE_TO to the safe pose must succeed"
    assert fake.ticks == tick_before, "No telemetry while MOVE_TO blocks"
    assert _types(fake)[before:] == [
        MsgType.MOVE_TO
    ], "Reaching the safe pose is exactly one MOVE_TO"
    ack = actuator.last_ack
    assert ack is not None, "The MOVE_TO must be answered"
    assert ack.status == Status.OK, "The MOVE_TO must be answered OK"

    # Phase 2: one SET_TARGET per tick, telemetry keeps arriving.
    fake.move_to_ticks = 0
    before = len(fake.received)
    max_step = actuator.config.max_step_deg / fake.deg_per_coord
    previous_t = fake.applied[2]
    for k in range(1, n_ticks + 1):
        commanded = _sine(k * TICK_S)
        actuator.apply(coords_to_command(commanded))
        ack = actuator.last_ack
        assert ack is not None, "Every SET_TARGET must be answered"
        assert ack.status == Status.OK, "Every sine pose must be accepted"
        fake.tick()
        assert (
            abs(fake.applied[2] - previous_t) <= max_step + 1e-6
        ), "The setup may move at most max_step_deg per tick"
        assert fake.applied[2] == pytest.approx(
            commanded[2], abs=1e-6
        ), "A 4 s sine is slow enough to be followed within one tick"
        previous_t = fake.applied[2]
    assert set(_types(fake)[before:]) == {
        MsgType.SET_TARGET
    }, "The sine is streamed with SET_TARGET only"

    def _last_tick_arrived() -> bool:
        sample = actuator.latest_telemetry()
        return sample is not None and sample.tick == fake.ticks - 1

    _wait_until(_last_tick_arrived)

    # Phase 3: MOVE_TO back to the start pose.
    before = len(fake.received)
    actuator.apply(coords_to_command(START_POSE), wait=True)
    assert _types(fake)[before:] == [
        MsgType.MOVE_TO
    ], "Going back is exactly one MOVE_TO"
    ack = actuator.last_ack
    assert ack is not None, "The MOVE_TO back must be answered"
    assert ack.status == Status.OK, "The MOVE_TO back must be answered OK"
    assert fake.applied == pytest.approx(
        START_POSE, abs=1e-6
    ), "The setup must end at the start pose"


# --------------------------------------------------------------------- #
# 3.6 get_feedback()
# --------------------------------------------------------------------- #
def _fresh_feedback(
    actuator: ActuatorMultiElementWing, fake: FakeTeensy
) -> np.ndarray:
    """Tick once and return the feedback built from that frame."""
    fake.tick()

    def _arrived() -> bool:
        sample = actuator.latest_telemetry()
        return sample is not None and sample.tick == fake.ticks - 1

    _wait_until(_arrived)
    return actuator.get_feedback()


def test_feedback_layout() -> None:
    """The layout has 25 values: pose, forces, flags and status."""
    assert FEEDBACK_SIZE == 25, "The feedback has 25 values"
    assert FEEDBACK_NAMES[:3] == ("x1", "y1", "t1"), "Pose first"
    assert FEEDBACK_NAMES[11:14] == ("t4", "L1", "D1"), "Then L/D pairs"
    assert FEEDBACK_NAMES[19:] == (
        "D4",
        "target_refused",
        "moving",
        "path_blocked",
        "adc_error",
        "last_status",
    ), "Then the flags and the status"


def test_feedback_carries_pose_and_forces(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """0-11 are the applied pose, 12-19 the forces; all flags zero."""
    fake.forces = [float(i) for i in range(1, 9)]
    actuator = make_ready()
    feedback = _fresh_feedback(actuator, fake)
    assert feedback.shape == (FEEDBACK_SIZE,), "One flat 25-value array"
    assert feedback[:12] == pytest.approx(
        START_POSE
    ), "Indices 0-11 must be the applied pose"
    assert feedback[12:20] == pytest.approx(
        list(range(1, 9))
    ), "Indices 12-19 must be L1 D1 ... D4 in firmware units"
    assert not feedback[20:].any(), "A quiet setup has no flag and status OK"


def test_feedback_flags_follow_the_telemetry(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """MOVING, PATH_BLOCKED (status 5) and ADC_ERROR (NaN forces)."""
    actuator = make_ready()
    actuator.apply({11: 1.0})
    feedback = _fresh_feedback(actuator, fake)
    assert feedback[MOVING] == 1.0, "Far from the target: MOVING"
    fake.block_next_step()
    feedback = _fresh_feedback(actuator, fake)
    assert feedback[PATH_BLOCKED] == 1.0, "A blocked step must be flagged"
    assert (
        feedback[LAST_STATUS] == Status.INFEASIBLE_PATH
    ), "Index 24 is the telemetry's last_status"
    fake.adc_error = True
    feedback = _fresh_feedback(actuator, fake)
    assert feedback[ADC_ERROR] == 1.0, "An ADC error must be flagged"
    assert all(
        math.isnan(f) for f in feedback[12:20]
    ), "With an ADC error the forces are NaN"


def test_feedback_reports_a_refused_target(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Index 20 is the driver's refusal flag; 24 the firmware's status."""
    fake.infeasible = lambda coords: coords[0] > 0.9
    actuator = make_ready()
    actuator.apply({0: 1.0})
    feedback = _fresh_feedback(actuator, fake)
    assert feedback[REFUSED] == 1.0, "The refused target must be flagged"
    assert (
        feedback[LAST_STATUS] == Status.INFEASIBLE_TARGET
    ), "The firmware reports the refusal in last_status"
    actuator.apply({1: 0.0})
    feedback = _fresh_feedback(actuator, fake)
    assert feedback[REFUSED] == 0.0, "An accepted target clears the flag"


def test_feedback_before_any_telemetry_raises(
    make_actuator: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Without telemetry there is nothing to report: _get_feedback raises."""
    actuator = make_actuator()
    with pytest.raises(TimeoutError, match="telemetry"):
        actuator._get_feedback()


def test_stale_feedback_raises_and_the_base_keeps_the_last_sample(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_ready: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Old telemetry raises; get_feedback() then repeats the last sample."""
    actuator = make_ready(feedback_stale_after_s=0.05)
    fresh = _fresh_feedback(actuator, fake)
    time.sleep(0.08)
    with pytest.raises(TimeoutError, match="stale"):
        actuator._get_feedback()
    assert np.array_equal(
        actuator.get_feedback(), fresh
    ), "The base class must keep publishing the last good sample"
    assert any(
        "Failed to get actuation values" in w for w in _warnings(spy_logger)
    ), "Stale feedback must be warned"


def test_feedback_repeats_during_move_to(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """While MOVE_TO blocks the Teensy, the last sample is repeated."""
    actuator = make_ready(feedback_stale_after_s=0.05, wait_timeout_s=1.0)
    fresh = _fresh_feedback(actuator, fake)
    fake.move_to_ticks = 1000
    thread, errors = _apply_in_thread(actuator, {0: 0.0})
    _wait_until(lambda: actuator.teensy_busy)
    time.sleep(0.08)  # longer than the stale window
    assert np.array_equal(
        actuator._get_feedback(), fresh
    ), "During MOVE_TO the last sample is repeated, without raising"
    fake.tick(1000)
    thread.join(timeout=1.0)
    assert not errors, "The MOVE_TO must succeed"


def test_no_stale_feedback_right_after_move_to(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """The stale window restarts when the Teensy is no longer busy."""
    actuator = make_ready(feedback_stale_after_s=0.05, wait_timeout_s=1.0)
    _fresh_feedback(actuator, fake)
    fake.move_to_ticks = 1000
    thread, _ = _apply_in_thread(actuator, {0: 0.0})
    _wait_until(lambda: actuator.teensy_busy)
    time.sleep(0.08)
    fake.tick(1000)
    thread.join(timeout=1.0)
    actuator._get_feedback()  # no frame yet after the move: must not raise
    time.sleep(0.08)
    with pytest.raises(TimeoutError, match="stale"):
        actuator._get_feedback()


# --------------------------------------------------------------------- #
# 3.7 set_mode, stop, close, context manager
# --------------------------------------------------------------------- #
def test_set_mode_accepts_only_position(
    make_ready: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Position is the only mode; speed or current raise."""
    actuator = make_ready()
    actuator.set_mode("position")
    assert actuator.mode == "position", "The mode must stay position"
    with pytest.raises(ValueError, match="position"):
        actuator.set_mode("speed")


def test_stop_holds_the_rig_where_it_is(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """stop() sends HOLD; later commands start from the held pose."""
    actuator = make_ready()
    actuator.apply({11: 1.0})
    fake.tick()  # one step toward t4 = 1.0
    actuator.stop()
    assert _types(fake)[-1] == MsgType.HOLD, "stop() must send HOLD"
    assert fake.target == pytest.approx(
        fake.applied
    ), "HOLD must freeze the target at the applied pose"
    held = list(fake.target)
    fake.tick()  # the first frame after HOLD carries the held target
    actuator.apply({0: 0.0})
    expected = list(held)
    expected[0] = 0.5
    assert _sent_targets(fake)[-1] == set_target(
        expected
    ), "After stop() commands must build on the held pose"


def test_close_holds_then_stops_the_stream(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """close() sends HOLD, then STOP_STREAM, then closes the port."""
    actuator = make_ready()
    actuator.close()
    assert _types(fake)[-2:] == [
        MsgType.HOLD,
        MsgType.STOP_STREAM,
    ], "close() must hold the setup, then stop the stream"
    assert not fake.streaming, "The control tick must be stopped"
    assert not fake.is_open, "The port must be closed"
    _wait_until(lambda: not actuator._rx_thread.is_alive())


def test_close_twice_sends_nothing_more(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """A second close() is a no-op."""
    actuator = make_ready()
    actuator.close()
    sent = len(fake.received)
    actuator.close()
    assert len(fake.received) == sent, "A second close() must not send"


def test_close_survives_a_silent_teensy(
    spy_logger: MagicMock,
    fake: FakeTeensy,
    make_ready: Callable[..., ActuatorMultiElementWing],
) -> None:
    """Lost HOLD / STOP_STREAM ACKs are warned; the port still closes."""
    actuator = make_ready()
    fake.drop(MsgType.ACK, count=100)
    actuator.close()
    assert not fake.is_open, "The port must close even without replies"
    assert any(
        "HOLD" in w for w in _warnings(spy_logger)
    ), "The failed HOLD must be warned"


def test_close_survives_a_dead_port(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """close() on a port that died (unplugged) does not raise."""
    actuator = make_ready()
    fake.close()
    actuator.close()
    _wait_until(lambda: not actuator._rx_thread.is_alive())


def test_commands_after_close_raise(
    fake: FakeTeensy, make_ready: Callable[..., ActuatorMultiElementWing]
) -> None:
    """Apply and check_target on a closed driver raise; stop() is a no-op."""
    actuator = make_ready()
    actuator.close()
    with pytest.raises(RuntimeError, match="closed"):
        actuator.apply({0: 0.0})
    with pytest.raises(RuntimeError, match="closed"):
        actuator.check_target(START_POSE)
    sent = len(fake.received)
    actuator.stop()
    assert len(fake.received) == sent, "stop() after close() must not send"


def test_context_manager_closes_even_on_error(
    fake: FakeTeensy,
    make_config: Callable[..., ActuatorConfigMultiElementWing],
) -> None:
    """Leaving a with-block closes the driver, also when it raised."""
    entered: list[object] = []

    def _use_and_fail() -> None:
        with ActuatorMultiElementWing(make_config()) as actuator:
            entered.append(actuator)
            raise KeyError("inside")

    with pytest.raises(KeyError, match="inside"):
        _use_and_fail()
    assert len(entered) == 1, "The with-block must have been entered"
    assert isinstance(
        entered[0], ActuatorMultiElementWing
    ), "__enter__ must return the driver"
    assert _types(fake)[-1] == MsgType.STOP_STREAM, "The stream must stop"
    assert not fake.is_open, "The port must be closed"


# --------------------------------------------------------------------- #
# 3.8 detect_port()
# --------------------------------------------------------------------- #
TEENSY_VID = 0x16C0
TEENSY_DUAL_SERIAL_PID = 0x048B


def _teensy(device: str, serial_number: str, location: str) -> UsbSerialPort:
    """One Teensy Dual Serial port as pyserial reports it."""
    return UsbSerialPort(
        device,
        TEENSY_VID,
        TEENSY_DUAL_SERIAL_PID,
        serial_number,
        location,
        "Dual Serial",
    )


def _fake_ports(
    monkeypatch: pytest.MonkeyPatch, ports: list[UsbSerialPort]
) -> list[dict[str, Any]]:
    """Make the driver see ``ports``; return the filters it asked for."""
    calls: list[dict[str, Any]] = []

    def _list(**filters: Any) -> list[UsbSerialPort]:
        calls.append(filters)
        return sorted(ports, key=lambda port: port.device)

    monkeypatch.setattr(actuator_module, "list_usb_serial_ports", _list)
    return calls


@pytest.mark.parametrize(
    ("ports", "expected"),
    [
        pytest.param(
            [
                _teensy("/dev/cu.usbmodem199914501", "19991450", "1-1"),
                _teensy("/dev/cu.usbmodem199914503", "19991450", "1-1"),
            ],
            ["/dev/cu.usbmodem199914503"],
            id="macos-name-suffix",
        ),
        pytest.param(
            [
                _teensy("/dev/ttyACM0", "19991450", "1-1:1.0"),
                _teensy("/dev/ttyACM1", "19991450", "1-1:1.2"),
            ],
            ["/dev/ttyACM1"],
            id="linux-interface-in-location",
        ),
        pytest.param(
            [
                _teensy("/dev/ttyACM0", "19991450", "1-1:1.2"),
                _teensy("/dev/ttyACM1", "19991450", "1-1:1.0"),
            ],
            ["/dev/ttyACM0"],
            id="linux-location-beats-name",
        ),
        pytest.param(
            [
                _teensy("COM3", "19991450", "1-1:x.2"),
                _teensy("COM4", "19991450", "1-1:x.0"),
            ],
            ["COM3"],
            id="windows-interface-in-location",
        ),
        pytest.param(
            [
                _teensy("/dev/ttyACM0", "11111111", "1-1:1.0"),
                _teensy("/dev/ttyACM1", "11111111", "1-1:1.2"),
                _teensy("/dev/ttyACM2", "22222222", "1-2:1.0"),
                _teensy("/dev/ttyACM3", "22222222", "1-2:1.2"),
            ],
            ["/dev/ttyACM1", "/dev/ttyACM3"],
            id="two-setups",
        ),
        pytest.param([], [], id="none-connected"),
    ],
)
def test_detect_port_picks_the_data_port(
    monkeypatch: pytest.MonkeyPatch,
    ports: list[UsbSerialPort],
    expected: list[str],
) -> None:
    """Per Teensy, the port with the higher USB interface is the data port."""
    calls = _fake_ports(monkeypatch, ports)
    assert (
        ActuatorMultiElementWing.detect_port() == expected
    ), "detect_port must return one data port per setup"
    assert calls == [
        {"vid": TEENSY_VID, "pid": TEENSY_DUAL_SERIAL_PID}
    ], "Only Teensy Dual Serial ports may be considered"


def test_detect_port_skips_a_teensy_without_two_ports(
    spy_logger: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Teensy with one port (USB type Serial) is skipped and warned."""
    _fake_ports(monkeypatch, [_teensy("/dev/ttyACM0", "19991450", "1-1:1.0")])
    assert (
        ActuatorMultiElementWing.detect_port() == []
    ), "A single-port Teensy cannot run the RL server firmware"
    assert any(
        "Dual Serial" in w for w in _warnings(spy_logger)
    ), "The skipped Teensy must be warned about"


@pytest.mark.parametrize(
    ("pose", "low", "high"),
    [
        ([0.5, 0.5], [0.0], [1.0, 1.0]),
        ([0.5], [0.6], [1.0]),
        ([0.5], [0.0], [0.4]),
        ([0.4], [0.5], [0.5]),
        ([math.nan], [0.0], [1.0]),
        ([True], [0.0], [1.0]),
    ],
)
def test_coords_to_command_rejects_invalid_pose_or_bands(
    pose: list[float], low: list[float], high: list[float]
) -> None:
    """Malformed inverse mappings must fail before any motion is sent."""
    with pytest.raises(ValueError, match="pose"):
        coords_to_command(pose, low, high)
