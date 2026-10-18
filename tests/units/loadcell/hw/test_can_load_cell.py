"""Load cell driver tests on a fake node 108.

The driver keeps the latest lift and drag and tares on request; nothing
else reaches the node from a run. These tests pin its conversation with
the firmware: startup (the run lock, then a first reading, or a clear
error naming the node); the reading (lift then drag in mN, the node's NaN
passed through, both NaN once stale or while a tare settles, other nodes'
frames ignored); the tare (exactly ``_T_``, answered only by ``Ack`` or
``Nack``, returning once the zero has settled); the reading callback the
publisher's filter hangs on (every reading once, none from a tare); what
the operator tool needs (its own lock role, any command and its reply, the
calibration's pushes, the parameter dump); the watchdog (a command to node
108 that the driver did not send latches a fault); and close.

The fake node (``tests/support/fake_load_cell.py``) answers like the
firmware and pushes telemetry on events rather than on a clock, so a test
can wait until every frame sent so far has been handled.
"""

import math
import struct
import threading
import time
from collections.abc import Callable, Generator
from typing import Any

import numpy as np
import pytest

from flowgames.can import CanBusBusyError, CanBusLock
from flowgames.loadcell.hw.can_load_cell import CanLoadCell
from flowgames.loadcell.hw.protocol import (
    PARAMETER_KEYS,
    CalibrationError,
    CalibrationStage,
    LoadCellCalibrateCommand,
    LoadCellConfirmCommand,
    LoadCellLiftSignCommand,
    LoadCellParametersCommand,
    LoadCellReply,
    LoadCellTareCommand,
    MessageType,
    arbitration_id,
)
from tests.support.fake_canlib import EXT, FakeCanlib, FakeFrame, patch_canlib
from tests.support.fake_load_cell import FakeLoadCellBus

_DRIVER = "flowgames.loadcell.hw.can_load_cell"

# Staleness window so wide that event-driven telemetry never expires
# mid-test, even on a loaded machine.
_NO_STALE_WINDOW_S = 60.0
# Staleness window for the staleness test, and a clock jump past it.
_STALE_WINDOW_S = 0.05
_PAST_STALE_JUMP_S = 3 * _STALE_WINDOW_S
# Short bounds for the tests that expect a timeout or a settle.
_SHORT_TIMEOUT_S = 0.1
_SHORT_SETTLE_S = 0.05


def _as_float32(value: float) -> float:
    """Round a value to float32, as it travels on the wire."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _both_nan(reading: np.ndarray) -> bool:
    """Whether a ``[lift, drag]`` reading is NaN on both channels."""
    return bool(np.isnan(reading).all())


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> FakeLoadCellBus:
    """A fake node 108 on a fake Kvaser channel, wired into the driver."""
    bus = FakeLoadCellBus()
    patch_canlib(monkeypatch, FakeCanlib(bus), module=_DRIVER)
    return bus


@pytest.fixture
def make_load_cell(
    node: FakeLoadCellBus,
) -> Generator[Callable[..., CanLoadCell], None, None]:
    """Factory building drivers on the fake node, closed in teardown."""
    created: list[CanLoadCell] = []

    def _make(**overrides: Any) -> CanLoadCell:
        values: dict[str, Any] = {
            "stale_after_s": _NO_STALE_WINDOW_S,
            "tare_settle_s": _SHORT_SETTLE_S,
        }
        values.update(overrides)
        load_cell = CanLoadCell(**values)
        created.append(load_cell)
        return load_cell

    yield _make
    for load_cell in created:
        load_cell.close()


# --------------------------------------------------------------------- #
# Startup
# --------------------------------------------------------------------- #
def test_startup_returns_with_a_first_reading(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """Construction goes bus-on and waits until the node has been heard."""
    node.lift_mn, node.drag_mn = 12.5, -3.0

    load_cell = make_load_cell()

    assert node.bus_on, "The driver must take the channel bus-on"
    assert load_cell.read() == pytest.approx(
        [12.5, -3.0]
    ), "The first reading must be available once construction returns"
    assert node.commands == [], "Startup must send the node nothing"


def test_startup_refuses_when_the_node_is_silent(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A silent node means a wrong address, no power or a wrong bitrate."""
    node.streams = False

    with pytest.raises(
        RuntimeError, match="No telemetry from load cell node 108"
    ):
        make_load_cell(startup_timeout_s=_SHORT_TIMEOUT_S)

    assert (
        node.close_calls == 1
    ), "A failed startup must release the channel it opened"
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "A failed startup must release the run lock"


def test_startup_listens_to_the_configured_node(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A node commissioned at another address is not mistaken for 108."""
    with pytest.raises(RuntimeError, match="load cell node 109"):
        make_load_cell(node=109, startup_timeout_s=_SHORT_TIMEOUT_S)


def test_init_without_canlib_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the Kvaser driver the load cell refuses to be built."""
    monkeypatch.setattr(f"{_DRIVER}._canlib_module", None)

    with pytest.raises(ImportError, match="canlib"):
        CanLoadCell()


# --------------------------------------------------------------------- #
# The run lock
# --------------------------------------------------------------------- #
def test_the_driver_holds_the_run_lock_until_closed(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """While forces are read, no operator tool may use the channel."""
    load_cell = make_load_cell()

    with pytest.raises(
        CanBusBusyError, match="A FlowGames run is using CAN channel 0"
    ):
        CanBusLock(0, "operator").acquire()

    load_cell.close()
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "Closing the driver must release the run lock"


def test_startup_refuses_while_an_operator_tool_holds_the_bus(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A run cannot start in the middle of a calibration, say.

    The lock is taken before the channel opens, so nothing reaches the bus.
    """
    with (
        CanBusLock(0, "operator"),
        pytest.raises(
            CanBusBusyError, match="An operator tool is using CAN channel 0"
        ),
    ):
        make_load_cell()

    assert node.writes == [], "A refused run must send nothing"
    assert not node.bus_on, "A refused run must not go bus-on"


def test_a_channel_that_will_not_go_bus_on_releases_everything(
    make_load_cell: Callable[..., CanLoadCell],
    node: FakeLoadCellBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed open leaves no lock and no channel handle behind."""

    def _refuse() -> None:
        raise RuntimeError("canERR_NOTINITIALIZED")

    monkeypatch.setattr(node, "busOn", _refuse)

    with pytest.raises(RuntimeError, match="canERR_NOTINITIALIZED"):
        make_load_cell()

    assert (
        node.close_calls == 1
    ), f"A failed open must close the channel, got {node.close_calls}"
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "A failed open must release the run lock"


# --------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------- #
def test_read_is_lift_then_drag_in_mn(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """The latest telemetry frame, lift first, in mN, as an array."""
    load_cell = make_load_cell()

    node.send_reading(-62.4, 10.0)
    node.wait_all_handled()
    reading = load_cell.read()

    assert reading.shape == (2,), f"A reading is [lift, drag], got {reading}"
    assert reading[0] == _as_float32(-62.4), "Lift must come first, in mN"
    assert reading[1] == _as_float32(10.0), "Drag must come second, in mN"


def test_a_channel_the_node_sends_as_nan_stays_nan(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """The node's own stale marker passes through; the other channel reads."""
    load_cell = make_load_cell()

    node.send_reading(math.nan, 3.0)
    node.wait_all_handled()
    reading = load_cell.read()

    assert math.isnan(reading[0]), "A lift the node sends as NaN stays NaN"
    assert reading[1] == 3.0, "The other channel must still be reported"


def test_readings_go_stale_to_nan(
    make_load_cell: Callable[..., CanLoadCell],
    node: FakeLoadCellBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without telemetry for the stale window, both channels are NaN.

    A silent node is not mistaken for a foil with no load on it.
    """
    load_cell = make_load_cell(stale_after_s=_STALE_WINDOW_S)
    node.send_reading(5.0, 1.0)
    node.wait_all_handled()
    assert not _both_nan(load_cell.read()), "A fresh reading must be reported"

    frozen_now = time.perf_counter() + _PAST_STALE_JUMP_S
    monkeypatch.setattr(f"{_DRIVER}.time.perf_counter", lambda: frozen_now)

    assert _both_nan(load_cell.read()), "A stale reading must be NaN"


@pytest.mark.parametrize(
    "frame",
    [
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 101),
            data=b"_AA_" + struct.pack("<f", 3.0),
            dlc=8,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.COMMAND, 101),
            data=b"_SA_" + struct.pack("<f", 3.0),
            dlc=8,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.REPLY, 101),
            data=b"_OC_",
            dlc=4,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.REPLY, 108),
            data=b"_CAL_\x09",
            dlc=6,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.REPLY, 108),
            data=b"_P_BEG_c",
            dlc=8,
            flags=EXT,
        ),
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 108),
            data=bytes(6),
            dlc=6,
            flags=EXT,
        ),
        FakeFrame(id_=0x141, data=bytes([0xA2] + [0] * 7), dlc=8),
    ],
    ids=[
        "joint-telemetry",
        "joint-setpoint",
        "joint-reply",
        "calibration-push",
        "parameter-dump",
        "short-telemetry",
        "myactuator-frame",
    ],
)
def test_other_frames_change_nothing(
    make_load_cell: Callable[..., CanLoadCell],
    node: FakeLoadCellBus,
    frame: FakeFrame,
) -> None:
    """The bus is shared with the joints and other drivers.

    Their frames, commands included, are not the load cell's business, and
    a malformed reading or an unasked reply from node 108 is not a reading
    or a fault either.
    """
    load_cell = make_load_cell()
    node.send_reading(7.0, 2.0)

    node.push(frame)
    node.wait_all_handled()

    assert load_cell.read() == pytest.approx(
        [7.0, 2.0]
    ), "A frame that is not a reading must not change the reading"


def test_rx_survives_a_read_error(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A real bus error is logged and the RX thread keeps decoding."""
    load_cell = make_load_cell()

    node.raise_once(RuntimeError("canERR_HARDWARE"))
    node.wait_errors_handled(1)
    node.send_reading(4.0, 0.5)
    node.wait_all_handled()

    assert load_cell.read() == pytest.approx(
        [4.0, 0.5]
    ), "The RX thread must survive a read error and decode later frames"


# --------------------------------------------------------------------- #
# Tare
# --------------------------------------------------------------------- #
def test_tare_sends_exactly_t_to_the_nodes_command_id(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """One extended, unpadded ``_T_``: the firmware matches its length."""
    load_cell = make_load_cell()

    load_cell.tare()

    (frame,) = node.writes
    assert frame.id == 0x026C0000, f"_T_ must go to node 108, got {frame.id:#x}"
    assert (
        bytes(frame.data) == b"_T_"
    ), f"The tare must be _T_, got {frame.data}"
    assert frame.dlc == 3, f"The tare must not be padded, got dlc {frame.dlc}"
    assert frame.flags & EXT, "The tare must use a 29-bit ID"


def test_readings_are_nan_while_a_tare_is_in_progress(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """From _T_ until a reading taken after the settle, none is reported.

    The node is busy for about 0.3 s and its zero is moving; a reading
    from then would be neither the old zero nor the new one, so it is not
    reported after the tare either, until a fresh one arrives.
    """
    load_cell = make_load_cell()
    node.hold_replies()
    tare = threading.Thread(target=load_cell.tare)
    tare.start()
    assert node.tare_received.wait(2.0), "The driver must send _T_"

    node.send_reading(9.0, 9.0)
    node.wait_all_handled()
    during = load_cell.read()
    node.release_replies()
    tare.join(timeout=2.0)
    after = load_cell.read()
    node.send_reading(0.5, -0.5)
    node.wait_all_handled()

    assert _both_nan(during), f"A tare in progress must read NaN, got {during}"
    assert not tare.is_alive(), "The tare must return once the node answers"
    assert _both_nan(
        after
    ), f"A reading from during the tare must not outlive it, got {after}"
    assert load_cell.read() == pytest.approx(
        [0.5, -0.5]
    ), "Readings after the tare must be reported again"


def test_tare_returns_only_once_the_zero_has_settled(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """When tare() returns, the zero is good; no caller waits on its own."""
    settle_s = 0.2
    load_cell = make_load_cell(tare_settle_s=settle_s)

    start = time.monotonic()
    load_cell.tare()
    elapsed = time.monotonic() - start

    assert (
        elapsed >= settle_s
    ), f"tare() must wait {settle_s} s for the zero to settle, took {elapsed}"


def test_a_refused_tare_raises(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """Nack: a calibration is running, or a cell timed out."""
    load_cell = make_load_cell()
    node.tare_reply = LoadCellReply.NACK

    with pytest.raises(RuntimeError, match=r"refused the tare \(Nack\)"):
        load_cell.tare()


def test_a_tare_the_node_does_not_answer_raises(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """No answer within the reply timeout is an error, not a hang."""
    load_cell = make_load_cell(reply_timeout_s=_SHORT_TIMEOUT_S)
    node.tare_reply = None

    with pytest.raises(RuntimeError, match="did not answer the tare"):
        load_cell.tare()

    assert node.commands == [b"_T_"] * 3, f"Three tries, got {node.commands}"


def test_a_lost_tare_answer_is_asked_for_again(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """An Ack lost on the bus: tare again, which is safe with the flow off."""
    load_cell = make_load_cell(reply_timeout_s=_SHORT_TIMEOUT_S)
    node.lost_tare_answers = 1

    load_cell.tare()  # raises if the second try's Ack were not taken

    assert node.commands == [b"_T_", b"_T_"], f"Sent {node.commands}"


def test_only_ack_or_nack_answers_a_tare(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A _CAL_ push or another command's _E1_ is not the tare's answer.

    Tare is the one command the firmware answers with a bare Ack or Nack.
    """
    load_cell = make_load_cell()
    node.before_tare_reply = [b"_CAL_\x09", LoadCellReply.E1.value]

    load_cell.tare()  # raises if _E1_ were taken for the tare's answer


# --------------------------------------------------------------------- #
# Reading callback
# --------------------------------------------------------------------- #
def test_each_new_reading_reaches_the_callback_in_order(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """The publisher's filter sees every reading exactly once, NaN included.

    Whether a NaN reading is filtered is the publisher's decision.
    """
    received: list[np.ndarray] = []
    make_load_cell(on_reading=received.append)

    node.send_reading(1.0, 2.0)
    node.send_reading(3.0, math.nan)
    node.wait_all_handled()

    lifts = [float(reading[0]) for reading in received]
    assert lifts == [
        0.0,
        1.0,
        3.0,
    ], f"The startup reading, then each one sent, in order; got {lifts}"
    assert math.isnan(received[-1][1]), "A NaN reading is handed on as it is"


def test_readings_during_a_tare_never_reach_the_callback(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """From _T_ until the settle ends, no reading reaches the filter.

    A reading from then would mix the old zero with the new one.
    """
    received: list[np.ndarray] = []
    load_cell = make_load_cell(on_reading=received.append)
    node.hold_replies()
    tare = threading.Thread(target=load_cell.tare)
    tare.start()
    assert node.tare_received.wait(2.0), "The driver must send _T_"

    node.send_reading(9.0, 9.0)
    node.wait_all_handled()
    during = len(received)
    node.release_replies()
    tare.join(timeout=2.0)
    node.send_reading(0.5, -0.5)
    node.wait_all_handled()

    assert during == 1, f"Only the startup reading may arrive, got {during}"
    assert len(received) == 2, "Readings resume once the tare has settled"
    assert received[-1] == pytest.approx(
        [0.5, -0.5]
    ), "The first reading after the tare must reach the callback"


def test_a_failing_callback_does_not_stop_the_readings(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A callback that raises is logged; the RX thread keeps going."""
    calls: list[np.ndarray] = []

    def _failing(reading: np.ndarray) -> None:
        calls.append(reading)
        raise RuntimeError("filter failed")

    load_cell = make_load_cell(on_reading=_failing)

    node.send_reading(4.0, 0.5)
    node.wait_all_handled()

    assert load_cell.read() == pytest.approx(
        [4.0, 0.5]
    ), "Readings must keep arriving after a callback fails"
    assert len(calls) == 2, "The callback must still be called afterwards"


# --------------------------------------------------------------------- #
# The operator tool's lock
# --------------------------------------------------------------------- #
def test_the_operator_tool_takes_the_lock_alone(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """While the tool is open, no run starts and no other tool opens."""
    make_load_cell(lock_role="operator")

    with pytest.raises(
        CanBusBusyError, match="An operator tool is using CAN channel 0"
    ):
        CanBusLock(0, "run").acquire()
    with pytest.raises(CanBusBusyError, match="Another operator tool"):
        CanBusLock(0, "operator").acquire()


def test_the_operator_tool_is_refused_during_a_run(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A calibration never starts under a run; nothing is sent."""
    with (
        CanBusLock(0, "run"),
        pytest.raises(
            CanBusBusyError, match="A FlowGames run is using CAN channel 0"
        ),
    ):
        make_load_cell(lock_role="operator")

    assert node.writes == [], "A refused tool must send nothing"


# --------------------------------------------------------------------- #
# Operator commands
# --------------------------------------------------------------------- #
def test_send_returns_the_nodes_answer(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A command goes out unpadded and its _OK_ comes back."""
    load_cell = make_load_cell(lock_role="operator")

    reply = load_cell.send(LoadCellLiftSignCommand(negated=True))

    assert reply is LoadCellReply.OK, f"The node accepts _LN_, got {reply}"
    assert node.commands == [b"_LN_\x01"], f"Sent {node.commands}"
    assert node.negate_lift, "The node must have flipped lift's sign"


def test_send_returns_a_refusal_as_the_answer(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """_E1_ and _E2_ are answers for the caller to judge, not errors."""
    load_cell = make_load_cell(lock_role="operator")

    reply = load_cell.send(LoadCellConfirmCommand())

    assert (
        reply is LoadCellReply.E1
    ), f"_LDA_ with no calibration running is refused, got {reply}"


def test_send_raises_when_the_node_does_not_answer(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """No answer within the reply timeout is an error, not a hang."""
    load_cell = make_load_cell(
        lock_role="operator", reply_timeout_s=_SHORT_TIMEOUT_S
    )
    node.answers = False

    with pytest.raises(RuntimeError, match="did not answer _LN_"):
        load_cell.send(LoadCellLiftSignCommand(negated=True))


def test_send_refuses_a_tare(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A tare is answered by Ack and needs its settle: tare() does both."""
    load_cell = make_load_cell(lock_role="operator")

    with pytest.raises(ValueError, match=r"tare\(\)"):
        load_cell.send(LoadCellTareCommand())

    assert node.commands == [], "Nothing may be sent"


def test_only_ok_e1_or_e2_answers_a_command(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A stray Ack or a _CAL_ push is not a command's answer."""
    load_cell = make_load_cell(lock_role="operator")
    node.before_command_reply = [b"Ack", b"_CAL_\x09"]

    reply = load_cell.send(LoadCellLiftSignCommand(negated=False))

    assert reply is LoadCellReply.OK, f"Only _OK_ answers here, got {reply}"


def test_calibration_pushes_arrive_in_order(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """Each _CAL_ push is handed on as it arrives, up to each prompt."""
    load_cell = make_load_cell(lock_role="operator")

    started = load_cell.send(LoadCellCalibrateCommand(proof_mass_g=50.0))
    first = [load_cell.next_calibration_status(1.0) for _ in range(2)]
    confirmed = load_cell.send(LoadCellConfirmCommand())
    second = [load_cell.next_calibration_status(1.0) for _ in range(2)]

    assert started is LoadCellReply.OK, f"_LD_ must be accepted, got {started}"
    assert first == [
        (CalibrationStage.TARE_LIFT, None),
        (CalibrationStage.PROMPT_LIFT, None),
    ], f"The tare, then the first prompt, got {first}"
    assert confirmed is LoadCellReply.OK, "_LDA_ at a prompt is accepted"
    assert second == [
        (CalibrationStage.SAMPLE_LIFT, None),
        (CalibrationStage.PROMPT_UNLOAD_DRAG, None),
    ], f"The sample, then the next prompt, got {second}"


def test_a_failed_calibration_reports_its_reason(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """ERROR comes with the reason, such as a cell that barely responded."""
    load_cell = make_load_cell(lock_role="operator")
    node.calibration_failure = (
        CalibrationStage.TARE_LIFT,
        CalibrationError.SAMPLE_TIMEOUT,
    )

    load_cell.send(LoadCellCalibrateCommand(proof_mass_g=50.0))
    statuses = [load_cell.next_calibration_status(1.0) for _ in range(2)]

    assert statuses == [
        (CalibrationStage.TARE_LIFT, None),
        (CalibrationStage.ERROR, CalibrationError.SAMPLE_TIMEOUT),
    ], f"The stage, then the error and its reason, got {statuses}"


def test_no_push_gives_none_after_the_timeout(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """Waiting for a push that never comes ends, empty-handed."""
    load_cell = make_load_cell(lock_role="operator")

    assert (
        load_cell.next_calibration_status(_SHORT_TIMEOUT_S) is None
    ), "No push within the timeout must give None"


def test_a_malformed_push_raises(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """An unknown stage means the tool and node disagree: stop, don't guess.

    Following prompts for a sequence the tool cannot track would have the
    operator hang or remove the mass at the wrong moment.
    """
    load_cell = make_load_cell(lock_role="operator")

    node.reply(b"_CAL_\x0a")

    with pytest.raises(ValueError, match="_CAL_"):
        load_cell.next_calibration_status(1.0)


def test_starting_a_calibration_forgets_old_pushes(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A push left over from before cannot be mistaken for this one's."""
    load_cell = make_load_cell(lock_role="operator")
    node.reply(b"_CAL_\x09")
    node.wait_all_handled()

    load_cell.send(LoadCellCalibrateCommand(proof_mass_g=50.0))
    first = load_cell.next_calibration_status(1.0)

    assert first == (
        CalibrationStage.TARE_LIFT,
        None,
    ), f"The first push must be this calibration's, got {first}"


def test_read_parameters_reassembles_the_dump(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """The settings come back as key=value text, from their 8-byte frames."""
    load_cell = make_load_cell(lock_role="operator")
    node.negate_drag = True
    node.inverse_milli = (1, -31, 4, 2)

    parameters = load_cell.read_parameters()

    assert parameters["can_addr"] == "0x6C", f"Got {parameters}"
    assert parameters["negate_rows"] == "2", "Drag's sign is bit 1"
    assert parameters["inv_ld_milli"] == "-31", "Negative values survive"


def test_a_dump_garbled_on_the_bus_is_asked_for_again(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """The node never resends a lost frame, so the tool asks again.

    On the setup (2026-10-18) three frames of a dump were lost to the
    joints' telemetry, which wins arbitration over the load cell's replies.
    """
    load_cell = make_load_cell(lock_role="operator")
    node.garbled_dumps = 1

    parameters = load_cell.read_parameters()

    assert PARAMETER_KEYS <= parameters.keys(), f"Incomplete: {parameters}"
    assert node.commands.count(b"_PARAM_") == 2, "One retry was needed"


def test_a_dump_garbled_every_time_raises_after_three_tries(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A bus too busy for a whole dump is said, not half-read."""
    load_cell = make_load_cell(lock_role="operator")
    node.garbled_dumps = 99

    with pytest.raises(RuntimeError, match="complete parameter dump"):
        load_cell.read_parameters()

    assert node.commands.count(b"_PARAM_") == 3, "Three tries, then give up"


def test_a_broken_dump_never_stops_the_readings(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A dump line with no '=' is skipped, never fatal to the read thread."""
    load_cell = make_load_cell(
        lock_role="operator", reply_timeout_s=_SHORT_TIMEOUT_S
    )
    node.dump_text = b"_P_BEG_broken line\r\n_P_END"

    with pytest.raises(RuntimeError, match="complete parameter dump"):
        load_cell.read_parameters()
    node.send_reading(4.0, 0.5)
    node.wait_all_handled()

    assert load_cell.read() == pytest.approx(
        [4.0, 0.5]
    ), "The read thread must still be decoding readings"


def test_a_dump_that_never_ends_raises(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A dump cut short is an error, not a half-read set of settings."""
    load_cell = make_load_cell(
        lock_role="operator", reply_timeout_s=_SHORT_TIMEOUT_S
    )
    node.dump_ends = False

    with pytest.raises(RuntimeError, match="parameter dump"):
        load_cell.read_parameters()


# --------------------------------------------------------------------- #
# Watchdog
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("payload", "tag"),
    [
        (LoadCellTareCommand().to_bytes(), "_T_"),
        (LoadCellCalibrateCommand(proof_mass_g=112.34).to_bytes(), "_LD_"),
        (LoadCellParametersCommand().to_bytes(), "_PARAM_"),
    ],
    ids=["tare", "calibrate", "parameters"],
)
def test_another_senders_command_latches_a_fault(
    make_load_cell: Callable[..., CanLoadCell],
    node: FakeLoadCellBus,
    payload: bytes,
    tag: str,
) -> None:
    """A command to node 108 that the driver did not send stops the run.

    The adapter never hands the driver its own frames (confirmed on the
    setup), so such a frame comes from another sender, such as the
    hydrofoil's can_ui. A tare from it would move the zero under the run,
    a calibration would lock out the run's own tares. Even a read-only
    dump means another tool is on the bus during a run.
    """
    load_cell = make_load_cell()

    node.command_from_another_sender(payload)
    node.wait_all_handled()

    message = f"Another sender sent {tag} to load cell node 108"
    for _ in range(2):
        with pytest.raises(RuntimeError, match=message):
            load_cell.read()
    with pytest.raises(RuntimeError, match=message):
        load_cell.tare()


def test_another_senders_command_during_startup_fails_it(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A command heard while the driver starts fails the startup."""
    node.command_from_another_sender(LoadCellTareCommand().to_bytes())

    with pytest.raises(
        RuntimeError, match="Another sender sent _T_ to load cell node 108"
    ):
        make_load_cell()

    assert node.close_calls == 1, "A failed startup must release the channel"


def test_the_first_command_from_another_sender_is_the_one_reported(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """Later commands keep the first fault; one with no tag shows raw."""
    load_cell = make_load_cell()

    node.command_from_another_sender(bytes([0x07]))
    node.command_from_another_sender(LoadCellTareCommand().to_bytes())
    node.wait_all_handled()

    with pytest.raises(
        RuntimeError,
        match=r"Another sender sent b'\\x07' to load cell node 108",
    ):
        load_cell.read()


# --------------------------------------------------------------------- #
# Close
# --------------------------------------------------------------------- #
def test_close_ends_the_thread_and_releases_the_channel(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """close() joins the RX thread and takes the channel bus-off.

    Only the driver's own thread is checked: the logging library may
    start a background thread of its own the first time the driver logs.
    """
    before = set(threading.enumerate())
    load_cell = make_load_cell()

    load_cell.close()

    left = [
        t
        for t in threading.enumerate()
        if t not in before and t.name.startswith("loadcell-rx")
    ]
    assert left == [], f"close() must end the RX thread, left {left}"
    assert node.bus_off_calls == 1, "close() must take the channel bus-off"
    assert node.close_calls == 1, "close() must release the channel"


def test_close_is_idempotent(
    make_load_cell: Callable[..., CanLoadCell], node: FakeLoadCellBus
) -> None:
    """A second close() does nothing."""
    load_cell = make_load_cell()

    load_cell.close()
    load_cell.close()

    assert node.close_calls == 1, "A second close() must not close again"


def test_context_manager_closes(node: FakeLoadCellBus) -> None:
    """``with CanLoadCell(...)`` releases the channel and the lock."""
    with CanLoadCell(stale_after_s=_NO_STALE_WINDOW_S):
        pass

    assert node.close_calls == 1, "Leaving the with block must close"
    with CanBusLock(0, "operator") as tool:
        assert tool.held, "Leaving the with block must release the run lock"
