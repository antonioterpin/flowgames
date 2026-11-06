"""Unit coverage for the MyActuator speed-command CLI helpers.

The CLI is an operator tool: its bus takes the operator lock, so it is
refused while a FlowGames run uses the channel, and it keeps a run from
starting while it is open. A refusal ends the CLI with an error message and
exit code 1, not a traceback.
"""

from __future__ import annotations

import sys
from itertools import count
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import pytest

from flowgames.actuation.myactuator.hw.cli import bus as bus_module
from flowgames.actuation.myactuator.hw.cli import cli as cli_module
from flowgames.actuation.myactuator.hw.cli import commands
from flowgames.actuation.myactuator.hw.protocol import (
    MyActuatorSpeedCommand,
    MyActuatorStopCommand,
    rx_id,
)
from flowgames.can import CanBitrate, CanBusBusyError, CanBusLock
from tests.support.fake_canlib import FakeCanlib, FakeChannel, FakeFrame


def _args(**overrides: Any) -> SimpleNamespace:
    """Return a complete speed-command namespace with valid defaults."""
    values = {
        "motor": [(1, 12.5)],
        "send_rate_hz": 10.0,
        "inter_frame_delay_ms": 2.0,
        "startup_burst": 2,
        "seconds": 0.1,
        "monitor": False,
        "read_timeout_ms": 20,
        "stop_ack_timeout": 0.2,
        "no_stop": False,
        "channel": 0,
        "bitrate": "1M",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_canlib_backend_loader_converts_vendor_exit_to_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing native DLL cannot abort pytest or another importing process."""

    def _vendor_exit(_: str) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(bus_module.importlib, "import_module", _vendor_exit)

    with pytest.raises(RuntimeError, match=r"native libcanlib\.so") as raised:
        bus_module._load_canlib_backend()

    assert isinstance(
        raised.value.__cause__, SystemExit
    ), "The vendor loader's exit should remain available as root cause."


def test_canlib_backend_loader_returns_frame_and_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A healthy Kvaser package supplies the two bus runtime dependencies."""
    frame_type = object()
    canlib_module = object()
    package = SimpleNamespace(Frame=frame_type, canlib=canlib_module)
    monkeypatch.setattr(
        bus_module.importlib, "import_module", lambda _: package
    )

    assert bus_module._load_canlib_backend() == (
        frame_type,
        canlib_module,
    ), "The loader changed the backend objects exported by canlib."


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"motor": []}, "at least one"),
        ({"send_rate_hz": -1}, "send-rate"),
        ({"inter_frame_delay_ms": -1}, "inter-frame"),
        ({"startup_burst": 0}, "startup-burst"),
    ],
)
def test_speed_settings_rejects_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    message: str,
) -> None:
    """Every invalid speed option fails before the CAN bus is opened."""
    error = MagicMock()
    monkeypatch.setattr(commands.logger, "error", error)

    assert (
        commands._speed_settings(_args(**overrides)) is None
    ), "Invalid speed settings must return no launch configuration."
    assert (
        message.lower() in error.call_args.args[0].lower()
    ), "The CLI error lacks context."


@pytest.mark.parametrize(
    ("rate", "expected_period"),
    [(0.0, None), (20.0, 0.05)],
)
def test_speed_settings_normalizes_period_and_delay(
    rate: float, expected_period: float | None
) -> None:
    """Send frequency and millisecond delay are converted exactly once."""
    settings = commands._speed_settings(_args(send_rate_hz=rate))

    assert settings is not None, "Valid speed settings were rejected."
    speeds, period, delay = settings
    assert speeds == {1: 12.5}, "Motor ordering/value normalization changed."
    assert period == expected_period, "Resend period conversion is wrong."
    assert delay == pytest.approx(0.002), "Inter-frame delay must be seconds."


def test_send_speed_batch_writes_flushes_announces_and_delays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each repeated setpoint is flushed and paced on the CAN bus."""
    bus = MagicMock()
    sleep = MagicMock()
    info = MagicMock()
    monkeypatch.setattr(commands, "sleep", sleep)
    monkeypatch.setattr(commands.logger, "info", info)

    commands.send_speed_batch(
        bus,
        {1: 10.0, 2: -5.0},
        announce=True,
        inter_frame_delay_s=0.001,
        repeats=2,
    )

    assert bus.write_motor.call_count == 4, "Every repeated motor was not sent."
    assert bus.flush_tx.call_count == 4, "Every CAN write must be flushed."
    assert sleep.call_count == 4, "Every frame must receive the configured gap."
    assert info.call_count == 2, "Only the first batch should be announced."


def test_monitored_frame_reports_error_and_decodes_matching_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Error frames warn; valid A2 replies decode for their matching motor."""
    warning = MagicMock()
    decode = MagicMock(return_value=object())
    log_status = MagicMock()
    monkeypatch.setattr(commands.logger, "warning", warning)
    monkeypatch.setattr(commands.MyActuatorFeedback, "from_bytes", decode)
    monkeypatch.setattr(commands, "log_motor_status", log_status)
    error_frame = SimpleNamespace(
        flags=commands.ERROR_FRAME_FLAG,
        data=b"\x00" * 8,
        id=0,
        dlc=8,
    )

    commands._log_monitored_frame(error_frame, {1: 5.0})
    frame = SimpleNamespace(
        flags=0,
        data=bytes([MyActuatorSpeedCommand.COMMAND_BYTE]) + b"\x00" * 7,
        id=rx_id(1),
        dlc=8,
    )
    commands._log_monitored_frame(frame, {1: 5.0})

    warning.assert_called_once()
    decode.assert_called_once()
    log_status.assert_called_once_with(decode.return_value)


def test_speed_loop_resends_without_monitoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A due resend occurs once and the non-monitoring loop yields."""
    clock = iter([0.0, 0.0, 0.2, 0.3])
    send = MagicMock()
    sleep = MagicMock()
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))
    monkeypatch.setattr(commands, "send_speed_batch", send)
    monkeypatch.setattr(commands, "sleep", sleep)
    bus = MagicMock()

    commands._run_speed_loop(
        bus,
        _args(seconds=0.25),
        {1: 5.0},
        resend_period=0.1,
        inter_frame_delay_s=0.002,
    )

    send.assert_called_once_with(
        bus,
        {1: 5.0},
        announce=False,
        inter_frame_delay_s=0.002,
        repeats=1,
    )
    sleep.assert_called_once_with(0.001)


def test_speed_loop_monitors_one_received_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monitoring bounds its read by the command deadline and logs a frame."""
    clock = iter([0.0, 0.0, 0.0, 0.0, 0.2])
    frame = object()
    bus = MagicMock()
    bus.read_frame.return_value = frame
    monitor = MagicMock()
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))
    monkeypatch.setattr(commands, "_log_monitored_frame", monitor)

    commands._run_speed_loop(
        bus,
        _args(seconds=0.1, monitor=True),
        {1: 5.0},
        resend_period=None,
        inter_frame_delay_s=0.0,
    )

    bus.read_frame.assert_called_once_with(timeout_ms=20)
    monitor.assert_called_once_with(frame, {1: 5.0})


def test_send_stop_commands_writes_every_motor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop sends, flushes, reports, and paces every configured motor."""
    bus = MagicMock()
    sleep = MagicMock()
    monkeypatch.setattr(commands, "sleep", sleep)

    commands._send_stop_commands(bus, {1: 1.0, 2: 2.0}, 0.001)

    assert bus.write_motor.call_count == 2, "A motor missed its stop frame."
    assert bus.flush_tx.call_count == 2, "Stop frames were not flushed."
    assert sleep.call_count == 2, "Stop frames were not paced."
    for write in bus.write_motor.call_args_list:
        assert (
            write.args[1][0] == MyActuatorStopCommand.COMMAND_BYTE
        ), "The stop helper emitted a non-stop protocol command."


def test_stop_acknowledgements_collect_matching_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only matching, well-formed stop replies satisfy acknowledgement."""
    frame = SimpleNamespace(
        flags=0,
        id=rx_id(1),
        dlc=8,
        data=bytes([MyActuatorStopCommand.COMMAND_BYTE]) + b"\x00" * 7,
    )
    bus = MagicMock()
    bus.read_frame.return_value = frame
    clock = iter([0.0, 0.0, 0.0, 2.0])
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))

    acknowledged = commands._wait_for_stop_acknowledgements(
        bus, _args(stop_ack_timeout=1.0), {1: 5.0}
    )

    assert acknowledged == {1}, "The valid stop reply was not recognized."
    bus.read_frame.assert_called_once_with(timeout_ms=20)


def test_stop_acknowledgements_expire_when_no_frame_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bounded acknowledgement wait returns missing motors on timeout."""
    bus = MagicMock()
    bus.read_frame.return_value = None
    clock = iter([0.0, 0.0, 0.0, 2.0])
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))

    acknowledged = commands._wait_for_stop_acknowledgements(
        bus, _args(stop_ack_timeout=1.0), {1: 5.0}
    )

    assert acknowledged == set(), "A missing reply cannot acknowledge a stop."


class _BusContext:
    """Context-managed fake bus returned by the CLI constructor."""

    def __init__(self) -> None:
        self.bus = MagicMock()
        self.bus.read_status.return_value = 0

    def __enter__(self) -> MagicMock:
        return self.bus

    def __exit__(self, *_: object) -> None:
        return None


@pytest.mark.parametrize("no_stop", [False, True])
def test_cmd_speed_runs_bounded_session_and_optional_stop(
    monkeypatch: pytest.MonkeyPatch,
    no_stop: bool,
) -> None:
    """The command opens one bus, runs the loop, and honors no-stop."""
    context = _BusContext()
    constructor = MagicMock(return_value=context)
    run_loop = MagicMock()
    stop = MagicMock(return_value=set())
    wait = MagicMock(return_value={1})
    monkeypatch.setattr(commands, "MyActuatorBus", constructor)
    monkeypatch.setattr(commands, "send_speed_batch", MagicMock())
    monkeypatch.setattr(commands, "_run_speed_loop", run_loop)
    monkeypatch.setattr(commands, "_send_stop_commands", stop)
    monkeypatch.setattr(commands, "_wait_for_stop_acknowledgements", wait)

    result = commands.cmd_speed(_args(no_stop=no_stop))

    assert result == 0, "A valid bounded speed session must succeed."
    run_loop.assert_called_once()
    if no_stop:
        stop.assert_not_called()
        wait.assert_not_called()
    else:
        stop.assert_called_once()
        wait.assert_called_once()


def test_cmd_speed_rejects_before_opening_bus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid normalized settings return CLI usage status immediately."""
    constructor = MagicMock()
    monkeypatch.setattr(commands, "_speed_settings", lambda _: None)
    monkeypatch.setattr(commands, "MyActuatorBus", constructor)

    assert commands.cmd_speed(_args()) == 2, "Invalid CLI usage must return 2."
    constructor.assert_not_called()


def test_cmd_stop_paces_between_motors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured inter-frame gap is honored between stop frames.

    The frames go out back to back otherwise, which the controller drops
    on a loaded bus.
    """
    context = _BusContext()
    sleep = MagicMock()
    clock = count(0.0, 1.0)
    monkeypatch.setattr(
        commands, "MyActuatorBus", MagicMock(return_value=context)
    )
    monkeypatch.setattr(commands, "sleep", sleep)
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))

    result = commands.cmd_stop(_args(motor_id=[1, 2], inter_frame_delay_ms=2.0))

    assert result == 1, "Missing stop acknowledgements must fail the command."
    assert sleep.call_args_list == [
        call(0.002),
        call(0.002),
    ], f"Each stop frame must be paced by the gap, got {sleep.call_args_list}"


def test_cmd_stop_without_a_gap_does_not_pace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero gap sends the frames back to back."""
    sleep = MagicMock()
    clock = count(0.0, 1.0)
    monkeypatch.setattr(
        commands, "MyActuatorBus", MagicMock(return_value=_BusContext())
    )
    monkeypatch.setattr(commands, "sleep", sleep)
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))

    commands.cmd_stop(_args(motor_id=[1], inter_frame_delay_ms=0.0))

    assert (
        sleep.call_count == 0
    ), f"A zero gap must not pace, got {sleep.call_args_list}"


@pytest.mark.parametrize(
    ("motor_id", "delay_ms", "reason"),
    [
        ([], 2.0, "no motor id"),
        ([33], 2.0, "out-of-range motor id"),
        ([1], -1.0, "negative gap"),
    ],
)
def test_cmd_stop_rejects_bad_usage_before_opening_the_bus(
    monkeypatch: pytest.MonkeyPatch,
    motor_id: list[int],
    delay_ms: float,
    reason: str,
) -> None:
    """Usage errors return CLI status without touching the hardware."""
    constructor = MagicMock()
    monkeypatch.setattr(commands, "MyActuatorBus", constructor)

    status = commands.cmd_stop(
        _args(motor_id=motor_id, inter_frame_delay_ms=delay_ms)
    )

    assert status == 2, f"{reason} must return CLI usage status 2"
    constructor.assert_not_called()


def _config_frame(data: bytes) -> SimpleNamespace:
    """A frame on the config arbitration ID carrying ``data``."""
    return SimpleNamespace(
        id=commands.CANID_CONFIG_ARB_ID, dlc=8, data=bytearray(data), flags=0
    )


def test_cmd_set_id_verifies_the_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--verify reads the id back and reports the decoded value.

    The motor latches the new id asynchronously, so the readback is paced
    before it is requested.
    """
    new_id = 7
    ack = _config_frame(
        bytes(commands.MyActuatorSetIdCommand(new_id=new_id).to_bytes())
    )
    reply = _config_frame(
        # DATA[6:8] is little-endian: 0x240 + id, low byte first.
        bytes([0x79, 0x00, 0x01, 0x00, 0x00, 0x00, 0x40 + new_id, 0x02])
    )
    bus = MagicMock()
    bus.wait_for.side_effect = [ack, reply]
    context = MagicMock()
    context.__enter__ = MagicMock(return_value=bus)
    context.__exit__ = MagicMock(return_value=None)
    sleep = MagicMock()
    monkeypatch.setattr(
        commands, "MyActuatorBus", MagicMock(return_value=context)
    )
    monkeypatch.setattr(commands, "sleep", sleep)

    status = commands.cmd_set_id(_args(new_id=new_id, verify=True, timeout=0.1))

    assert status == 0, "A verified set-id must succeed."
    # ``assert_called_once_with`` raises on a mismatch by itself, so it
    # needs no assert wrapper (and a trailing message would be dead code).
    sleep.assert_called_once_with(0.1)
    assert (
        bus.wait_for.call_count == 2
    ), "Verification must wait for the ack and then the readback."


def test_cmd_set_id_without_verify_does_not_read_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without --verify the command stops at the acknowledgement."""
    ack = _config_frame(
        bytes(commands.MyActuatorSetIdCommand(new_id=3).to_bytes())
    )
    bus = MagicMock()
    bus.wait_for.return_value = ack
    context = MagicMock()
    context.__enter__ = MagicMock(return_value=bus)
    context.__exit__ = MagicMock(return_value=None)
    sleep = MagicMock()
    monkeypatch.setattr(
        commands, "MyActuatorBus", MagicMock(return_value=context)
    )
    monkeypatch.setattr(commands, "sleep", sleep)

    status = commands.cmd_set_id(_args(new_id=3, verify=False, timeout=0.1))

    assert status == 0, "An acknowledged set-id must succeed."
    assert (
        bus.wait_for.call_count == 1
    ), "Without verification only the ack is awaited."
    sleep.assert_not_called()


def test_cmd_set_id_reports_a_missing_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An acknowledged set that never reads back is a failure, not a pass."""
    ack = _config_frame(
        bytes(commands.MyActuatorSetIdCommand(new_id=4).to_bytes())
    )
    bus = MagicMock()
    bus.wait_for.side_effect = [ack, None]
    context = MagicMock()
    context.__enter__ = MagicMock(return_value=bus)
    context.__exit__ = MagicMock(return_value=None)
    monkeypatch.setattr(
        commands, "MyActuatorBus", MagicMock(return_value=context)
    )
    monkeypatch.setattr(commands, "sleep", MagicMock())

    status = commands.cmd_set_id(_args(new_id=4, verify=True, timeout=0.1))

    assert status == 1, "A missing readback must report failure."


@pytest.mark.parametrize("new_id", [0, 33])
def test_cmd_set_id_rejects_an_out_of_range_id(
    monkeypatch: pytest.MonkeyPatch, new_id: int
) -> None:
    """An id outside 1..32 is refused before the bus is opened."""
    constructor = MagicMock()
    monkeypatch.setattr(commands, "MyActuatorBus", constructor)

    status = commands.cmd_set_id(_args(new_id=new_id, verify=False))

    assert status == 2, f"CAN id {new_id} must return CLI usage status 2"
    constructor.assert_not_called()


def test_cmd_set_id_reports_a_readback_that_disagrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A motor that reports a different id than requested is a failure."""
    ack = _config_frame(
        bytes(commands.MyActuatorSetIdCommand(new_id=7).to_bytes())
    )
    # Reads back 8, not the requested 7.
    reply = _config_frame(
        bytes([0x79, 0x00, 0x01, 0x00, 0x00, 0x00, 0x48, 0x02])
    )
    bus = MagicMock()
    bus.wait_for.side_effect = [ack, reply]
    context = MagicMock()
    context.__enter__ = MagicMock(return_value=bus)
    context.__exit__ = MagicMock(return_value=None)
    monkeypatch.setattr(
        commands, "MyActuatorBus", MagicMock(return_value=context)
    )
    monkeypatch.setattr(commands, "sleep", MagicMock())

    status = commands.cmd_set_id(_args(new_id=7, verify=True, timeout=0.1))

    assert status == 1, "A readback that disagrees must report failure."


# --- The operator lock ---------------------------------------------------


def _fake_backend(monkeypatch: pytest.MonkeyPatch) -> FakeChannel:
    """Wire ``MyActuatorBus`` to a fake channel, not the Kvaser library."""
    channel = FakeChannel()
    monkeypatch.setattr(bus_module, "to_canlib_bitrate", lambda _: 0)
    monkeypatch.setattr(
        bus_module,
        "_load_canlib_backend",
        lambda: (FakeFrame, FakeCanlib(channel)),
    )
    return channel


def test_the_cli_bus_keeps_runs_off_the_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the CLI's bus is open, a run cannot start on its channel."""
    _fake_backend(monkeypatch)

    with (
        bus_module.MyActuatorBus(0, CanBitrate.RATE_1M),
        pytest.raises(
            CanBusBusyError, match="An operator tool is using CAN channel 0"
        ),
    ):
        CanBusLock(0, "run").acquire()

    with CanBusLock(0, "run") as run:
        assert run.held, "Leaving the CLI's bus must release its lock"


def test_the_cli_bus_is_refused_during_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI cannot command motors a run is driving; nothing is sent."""
    channel = _fake_backend(monkeypatch)

    with (
        CanBusLock(0, "run"),
        pytest.raises(
            CanBusBusyError, match="A FlowGames run is using CAN channel 0"
        ),
    ):
        bus_module.MyActuatorBus(0, CanBitrate.RATE_1M).__enter__()

    assert not channel.bus_on, "A refused CLI must not go bus-on"


def test_the_cli_bus_releases_its_lock_when_the_channel_will_not_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel that will not go bus-on leaves no lock and no handle."""
    channel = _fake_backend(monkeypatch)

    def _refuse() -> None:
        raise RuntimeError("canERR_NOTINITIALIZED")

    monkeypatch.setattr(channel, "busOn", _refuse)

    with pytest.raises(RuntimeError, match="canERR_NOTINITIALIZED"):
        bus_module.MyActuatorBus(0, CanBitrate.RATE_1M).__enter__()

    assert (
        channel.close_calls == 1
    ), f"A failed open must close the channel, got {channel.close_calls}"
    with CanBusLock(0, "run") as run:
        assert run.held, "A failed open must release the CLI's lock"


def test_the_cli_reports_a_busy_bus_and_exits_with_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal is one error line and exit code 1, not a traceback."""
    _fake_backend(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["myactuator", "stop", "--motor-id", "1"])
    monkeypatch.setattr(cli_module, "attach_console", lambda *_a, **_k: None)
    monkeypatch.setattr(cli_module.gg, "finish", lambda: None)
    error = MagicMock()
    monkeypatch.setattr(cli_module.logger, "error", error)

    with CanBusLock(0, "run"):
        code = cli_module.main()

    assert code == 1, f"A busy bus must exit with code 1, got {code}"
    assert "A FlowGames run is using CAN channel 0" in str(
        error.call_args
    ), f"The refusal must be logged, got {error.call_args_list}"


@pytest.mark.parametrize("stage", ["startup", "loop"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("no_stop", [False, True])
def test_speed_failure_stops_every_motor_before_closing(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    error_type: type[BaseException],
    no_stop: bool,
) -> None:
    """Partial startup and interrupted loops both stop before releasing CAN."""
    bus = MagicMock()
    events: list[str] = []
    context = MagicMock()
    context.__enter__.return_value = bus
    context.__exit__.side_effect = lambda *args: events.append("close")
    monkeypatch.setattr(commands, "MyActuatorBus", lambda *args: context)
    start = MagicMock()
    loop = MagicMock()
    (start if stage == "startup" else loop).side_effect = error_type(
        "interrupted"
    )
    monkeypatch.setattr(commands, "send_speed_batch", start)
    monkeypatch.setattr(commands, "_run_speed_loop", loop)
    monkeypatch.setattr(commands, "sleep", lambda _: None)
    bus.write_motor.side_effect = lambda mid, data: events.append(f"stop:{mid}")
    monkeypatch.setattr(
        commands, "_wait_for_stop_acknowledgements", lambda *a: {1, 2}
    )

    with pytest.raises(error_type, match="interrupted"):
        commands.cmd_speed(_args(motor=[(1, 10.0), (2, 10.0)], no_stop=no_stop))

    assert events == [
        "stop:1",
        "stop:2",
        "close",
    ], "Stop must precede channel release."


@pytest.mark.parametrize("command", [commands.cmd_speed, commands.cmd_stop])
def test_missing_stop_ack_is_a_failed_command(monkeypatch, command) -> None:
    """A process exit of zero must not imply an unconfirmed stop succeeded."""
    monkeypatch.setattr(commands, "MyActuatorBus", lambda *args: _BusContext())
    monkeypatch.setattr(commands, "_run_speed_loop", lambda *args: None)
    monkeypatch.setattr(commands, "sleep", lambda _: None)
    monkeypatch.setattr(
        commands, "_wait_for_stop_acknowledgements", lambda *a: set()
    )
    assert (
        command(_args(motor_id=[1])) == 1
    ), "An unacknowledged stop must fail."


def test_stop_write_failure_does_not_skip_other_motors(monkeypatch) -> None:
    """A failure sending the first stop must not prevent the second attempt."""
    bus = MagicMock()
    bus.write_motor.side_effect = [RuntimeError("write failed"), None]
    monkeypatch.setattr(commands, "sleep", lambda _: None)
    failed = commands._send_stop_commands(bus, {1: 0.0, 2: 0.0}, 0.0)
    assert failed == {1}, "The failed stop must be reported."
    assert [c.args[0] for c in bus.write_motor.call_args_list] == [
        1,
        2,
    ], "Every motor needs a stop attempt."


@pytest.mark.parametrize("failure", ["setBusParams", "busOn", "readStatus"])
def test_bus_setup_failure_releases_handle(monkeypatch, failure) -> None:
    """Context-manager setup failure must close the handle it already opened."""
    channel = MagicMock()
    getattr(channel, failure).side_effect = RuntimeError("setup failed")
    backend = MagicMock()
    backend.openChannel.return_value = channel
    monkeypatch.setattr(
        bus_module, "_load_canlib_backend", lambda: (object, backend)
    )
    monkeypatch.setattr(bus_module, "to_canlib_bitrate", lambda _: 0)
    bus = bus_module.MyActuatorBus(0, CanBitrate.RATE_1M)
    with pytest.raises(RuntimeError, match="setup failed"):
        with bus:
            pytest.fail("Failed initialization must not enter the body.")
    channel.close.assert_called_once()
    assert bus.ch is None, "No failed handle may remain attached."


@pytest.mark.parametrize(
    "overrides",
    [
        {"motor": [(1, 1.0), (1, 2.0)]},
        {"motor": [(33, 1.0)]},
        {"motor": [(1, float("nan"))]},
        {"motor": [(1, float("inf"))]},
        {"motor": [(1, 1e20)]},
        {"seconds": -1.0},
        {"seconds": float("nan")},
        {"send_rate_hz": float("inf")},
        {"inter_frame_delay_ms": float("nan")},
        {"read_timeout_ms": 0},
        {"stop_ack_timeout": 0},
    ],
)
def test_invalid_speed_request_never_opens_bus(monkeypatch, overrides) -> None:
    """Reject duplicate IDs and non-finite or invalid settings before I/O."""
    constructor = MagicMock()
    monkeypatch.setattr(commands, "MyActuatorBus", constructor)
    assert (
        commands.cmd_speed(_args(**overrides)) == 2
    ), "Invalid request must fail."
    constructor.assert_not_called()


def test_parser_and_help_work_without_native_driver(monkeypatch) -> None:
    """Getting help or parsing a bitrate needs no Kvaser installation."""
    from flowgames import can
    from flowgames.actuation.myactuator.hw.cli.cli import build_parser

    monkeypatch.setattr(can, "_canlib", None)
    parser = build_parser()
    args = parser.parse_args(["--channel", "2", "--bitrate", "500K", "scan"])
    assert args.channel == 2, "Explicit channel must survive parsing."
    assert (
        args.bitrate == CanBitrate.RATE_500K
    ), "Bitrate must stay symbolic until bus open."
    with pytest.raises(SystemExit) as result:
        parser.parse_args(["--help"])
    assert result.value.code == 0, "Help must work without the native driver."


def test_channels_does_not_scan_or_open_bus(monkeypatch) -> None:
    """Channel enumeration must not send motor probes."""
    monkeypatch.setattr(
        commands.ActuatorMyActuator, "detect_channel", lambda: ["1", "0"]
    )
    scan = MagicMock()
    constructor = MagicMock()
    monkeypatch.setattr(commands.ActuatorMyActuator, "scan_bus", scan)
    monkeypatch.setattr(commands, "MyActuatorBus", constructor)
    assert (
        commands.cmd_channels(_args()) == 0
    ), "Channel enumeration should succeed."
    scan.assert_not_called()
    constructor.assert_not_called()


def test_channels_fails_when_only_virtual_channels_exist(
    monkeypatch, patched_canlib
) -> None:
    """Virtual-only enumeration must not report hardware readiness."""
    from tests.support.fake_canlib import VIRTUAL_CAP

    patched_canlib.channel_caps = [VIRTUAL_CAP, VIRTUAL_CAP]
    monkeypatch.setattr(
        commands.ActuatorMyActuator,
        "diagnose_missing_channels",
        staticmethod(lambda: None),
    )
    open_channel = MagicMock()
    monkeypatch.setattr(patched_canlib, "openChannel", open_channel)
    assert (
        commands.cmd_channels(_args()) == 1
    ), "Virtual channels must not count as available hardware."
    open_channel.assert_not_called()


@pytest.mark.parametrize("found", [[], [1, 19]])
def test_scan_uses_selected_channel_and_reports_missing_motors(
    monkeypatch, found
) -> None:
    """Inventory respects the selected channel and IDs and fails when empty."""
    scan = MagicMock(return_value=found)
    monkeypatch.setattr(commands.ActuatorMyActuator, "scan_bus", scan)
    args = _args(channel=2, motor_id=[1, 19])
    assert commands.cmd_scan(args) == (
        0 if found else 1
    ), "Empty inventory must fail."
    scan.assert_called_once_with(channel=2, bitrate="1M", ids=[1, 19])


@pytest.mark.parametrize("error_type", [RuntimeError, SystemExit])
def test_stop_read_failure_preserves_original_motion_error(
    monkeypatch, error_type
) -> None:
    """Cleanup failures must not replace the exception that ended motion."""
    context = _BusContext()
    monkeypatch.setattr(commands, "MyActuatorBus", lambda *a: context)
    monkeypatch.setattr(commands, "sleep", lambda _: None)
    monkeypatch.setattr(
        commands,
        "_run_speed_loop",
        MagicMock(side_effect=error_type("motion failure")),
    )
    monkeypatch.setattr(
        commands,
        "_wait_for_stop_acknowledgements",
        MagicMock(side_effect=RuntimeError("read failed")),
    )
    with pytest.raises(error_type, match="motion failure"):
        commands.cmd_speed(_args())
    assert any(
        c.args[1][0] == 0x81 for c in context.bus.write_motor.call_args_list
    ), "Cleanup must still send a stop."


def test_cli_sigterm_unwinds_motion_before_exiting(monkeypatch) -> None:
    """The installed SIGTERM handler must reach the speed-command cleanup."""
    import signal
    import sys

    from flowgames.actuation.myactuator.hw.cli import cli

    context = _BusContext()
    handlers = {}

    def install(sig, handler):
        previous = handlers.get(sig, signal.SIG_DFL)
        handlers[sig] = handler
        return previous

    monkeypatch.setattr(cli.signal, "signal", install)
    monkeypatch.setattr(
        sys, "argv", ["flowgames-myactuator", "speed", "--motor", "1=10"]
    )
    monkeypatch.setattr(cli, "attach_console", lambda: None)
    monkeypatch.setattr(cli, "track_current_process", lambda _: None)
    monkeypatch.setattr(cli.gg, "finish", lambda: None)
    monkeypatch.setattr(commands, "MyActuatorBus", lambda *a: context)
    monkeypatch.setattr(commands, "sleep", lambda _: None)
    monkeypatch.setattr(
        commands,
        "_run_speed_loop",
        lambda *a: handlers[signal.SIGTERM](signal.SIGTERM, None),
    )
    monkeypatch.setattr(
        commands, "_wait_for_stop_acknowledgements", lambda *a: {1}
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 143, "SIGTERM must retain its process status."
    assert (
        context.bus.write_motor.call_args_list[-1].args[1][0] == 0x81
    ), "SIGTERM must send the stop before exit."
    assert (
        handlers[signal.SIGTERM] == signal.SIG_DFL
    ), "Signal handler must be restored."


def test_truncated_stop_reply_is_ignored(monkeypatch) -> None:
    """A short/error frame cannot satisfy a stop acknowledgement."""
    bus = MagicMock()
    bus.read_frame.return_value = SimpleNamespace(
        id=rx_id(1), dlc=8, flags=0, data=b""
    )
    clock = iter([0.0, 0.0, 0.0, 2.0])
    monkeypatch.setattr(commands, "monotonic_time", lambda: next(clock))
    assert (
        commands._wait_for_stop_acknowledgements(bus, _args(), {1: 0.0})
        == set()
    ), "Malformed stop reply must remain unconfirmed."
