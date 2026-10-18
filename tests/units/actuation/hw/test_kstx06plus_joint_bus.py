"""Tests for ``JointBus``, the KSTX06plus operator tool's passive bus.

The tool's settings commands go through ``JointBus``, which never
activates a joint, so these tests pin its whole conversation with the
firmware on a fake joint bus: the operator lock it holds while open (a run
is refused, and it is refused during a run, sending nothing); ``frames()``,
which only listens and reports every extended frame heard, raw, with its
node and type, including another sender's commands; ``diag()``, which
answers whether a joint was active (``_OK_``) or already in DIAG mode
(``_ACK_``), and takes a joint out of assembly mode; ``read_parameters()``,
which sends ``_DIAG_`` first and asks again, up to three times, for a dump
that arrives incomplete; and ``set_node_address()`` and ``set_bitrate()``,
which save a new setting and fail with the joint's reason when it is not
saved. A silent joint or another sender's command to the joint, or to the
broadcast address, stops a request with an error naming it; the bus only
ever sends ``_DIAG_``, ``_PARAM_``, ``_CANID_`` or ``_CAN_``, to one joint
at a time, never to the broadcast address.
"""

import struct
from collections.abc import Callable, Iterable

import pytest
from flowgames.actuation.hw.kstx06plus.cli.bus import JointBus

from flowgames.actuation.hw.kstx06plus.protocol import (
    PARAMETER_KEYS,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusReply,
    MessageType,
    arbitration_id,
    parse_arbitration_id,
)
from flowgames.can import CanBitrate, CanBusBusyError, CanBusLock
from tests.support.fake_canlib import (
    ERROR_FRAME,
    EXT,
    FakeCanlib,
    FakeFrame,
    patch_canlib,
)
from tests.support.fake_kstx06plus import BROADCAST_NODE, FakeKstx06PlusBus

_BUS = "flowgames.actuation.hw.kstx06plus.cli.bus"

NODES = (101, 102, 103, 104, 105, 106, 107)

# Bound for the tests that expect a timeout: long enough to be a real
# wait, short enough to keep the suite fast.
_SHORT_TIMEOUT_S = 0.1
# How long frames() listens in the tests: the fake pushes its frames on
# events, so everything is queued before the listening starts.
_LISTEN_S = 0.05

_DIAG = Kstx06PlusDiagnosticCommand().to_bytes()


@pytest.fixture
def make_firmware(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Iterable[int]], FakeKstx06PlusBus]:
    """Factory wiring fake joints at the given nodes into the bus module."""

    def _make(nodes: Iterable[int]) -> FakeKstx06PlusBus:
        firmware = FakeKstx06PlusBus(nodes)
        patch_canlib(monkeypatch, FakeCanlib(firmware), module=_BUS)
        return firmware

    return _make


@pytest.fixture
def firmware(
    make_firmware: Callable[[Iterable[int]], FakeKstx06PlusBus],
) -> FakeKstx06PlusBus:
    """The seven joints, 101 to 107, on a fake Kvaser channel."""
    return make_firmware(NODES)


def _sent(firmware: FakeKstx06PlusBus) -> list[tuple[int, bytes]]:
    """(node, payload) of every frame the bus wrote."""
    return [
        (parse_arbitration_id(frame.id)[1], bytes(frame.data))
        for frame in firmware.writes
    ]


# --------------------------------------------------------------------- #
# The operator lock
# --------------------------------------------------------------------- #
def test_the_bus_holds_the_operator_lock_while_open(
    firmware: FakeKstx06PlusBus,
) -> None:
    """While the tool is open a run is refused; closing the bus frees it."""
    with (
        JointBus(),
        pytest.raises(
            CanBusBusyError, match="An operator tool is using CAN channel 0"
        ),
    ):
        CanBusLock(0, "run").acquire()

    with CanBusLock(0, "run") as run:
        assert run.held, "Closing the bus must release the operator lock"


def test_the_bus_is_refused_during_a_run(firmware: FakeKstx06PlusBus) -> None:
    """The tool cannot open while a run uses the channel; nothing is sent."""
    with (
        CanBusLock(0, "run"),
        pytest.raises(
            CanBusBusyError, match="A FlowGames run is using CAN channel 0"
        ),
        JointBus(),
    ):
        pass

    assert firmware.writes == [], "A refused tool must send nothing"
    assert not firmware.bus_on, "A refused tool must not go bus-on"


def test_closing_the_bus_releases_the_channel(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The channel goes bus-off and is closed once, when the bus closes."""
    with JointBus():
        assert firmware.bus_on, "An open bus must be bus-on"

    assert firmware.bus_off_calls == 1, "Closing must take the bus off once"
    assert firmware.close_calls == 1, "Closing must close the channel once"


def test_without_canlib_the_bus_raises_import_error(
    firmware: FakeKstx06PlusBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the Kvaser driver the tool says so instead of crashing."""
    monkeypatch.setattr(f"{_BUS}._canlib_module", None)

    with pytest.raises(ImportError, match="canlib"):
        JointBus()


# --------------------------------------------------------------------- #
# frames(): listening
# --------------------------------------------------------------------- #
def test_frames_reports_every_frame_heard_with_its_node_and_type(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Each joint's telemetry comes back raw: _AA_, _TP_ or _ADC_.

    Other nodes' frames, such as the load cell's, come back too: the
    tool's scan lists every node on the bus. Listening sends nothing.
    """
    firmware.joints[102].calibrated = False
    firmware.joints[103].assembly = True
    firmware.push(
        FakeFrame(
            id_=arbitration_id(MessageType.TELEMETRY, 108),
            data=struct.pack("<ff", 1.0, 2.0),
            dlc=8,
            flags=EXT,
        )
    )

    with JointBus() as bus:
        heard = list(bus.frames(_LISTEN_S))

    by_node = {frame.node: frame for frame in heard}
    assert set(by_node) == {*NODES, 108}, f"Every node must be heard: {heard}"
    assert all(
        frame.message_type == MessageType.TELEMETRY for frame in heard
    ), "Every frame here is telemetry"
    assert by_node[101].data.startswith(b"_AA_"), "Joint 101 sends angles"
    assert by_node[102].data.startswith(b"_TP_"), "102 is uncalibrated"
    assert by_node[103].data.startswith(b"_ADC_"), "103 is in assembly mode"
    assert by_node[108].data == struct.pack(
        "<ff", 1.0, 2.0
    ), "Another node's frame must come back as it was sent"
    assert firmware.writes == [], "Listening must send nothing"


def test_frames_carry_the_time_they_were_heard(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Each frame has a time, in order, for the tool's rates and watch."""
    with JointBus() as bus:
        heard = list(bus.frames(_LISTEN_S))

    times = [frame.time_s for frame in heard]
    assert times == sorted(times), "Frames must come back in the order heard"


def test_frames_shows_another_senders_commands_without_stopping(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The scan reports another tool commanding a joint; it does not stop."""
    firmware.command_from_another_sender(103, _DIAG)

    with JointBus() as bus:
        heard = list(bus.frames(_LISTEN_S))

    commands = [
        frame.data
        for frame in heard
        if frame.node == 103 and frame.message_type == MessageType.COMMAND
    ]
    assert commands == [
        _DIAG
    ], f"Another sender's command must be reported, not raised: {heard}"


def test_frames_skips_standard_id_and_error_frames(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Only the 29-bit frames every node here uses are reported."""
    firmware.push(FakeFrame(id_=0x141, data=b"\xa2" + bytes(7), dlc=8))
    firmware.push(FakeFrame(id_=0, data=b"", dlc=0, flags=EXT | ERROR_FRAME))

    with JointBus() as bus:
        heard = list(bus.frames(_LISTEN_S))

    assert {frame.node for frame in heard} == set(
        NODES
    ), f"Standard-ID and error frames must be skipped, got {heard}"


# --------------------------------------------------------------------- #
# diag()
# --------------------------------------------------------------------- #
def test_diag_reports_a_joint_already_in_diag_mode(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A joint already braked answers _ACK_; only _DIAG_ is sent."""
    with JointBus() as bus:
        reply = bus.diag(103)

    assert reply is Kstx06PlusReply.ACK, f"Expected _ACK_, got {reply}"
    assert _sent(firmware) == [(103, _DIAG)], "Only _DIAG_ to 103 is sent"


def test_diag_brakes_a_joint_left_active(firmware: FakeKstx06PlusBus) -> None:
    """A joint a crashed program left active answers _OK_ and is braked."""
    firmware.joints[104].active = True

    with JointBus() as bus:
        reply = bus.diag(104)

    assert reply is Kstx06PlusReply.OK, "_OK_ means the joint was active"
    assert not firmware.joints[104].active, "_DIAG_ must brake the joint"


def test_diag_takes_a_joint_out_of_assembly_mode(
    firmware: FakeKstx06PlusBus,
) -> None:
    """_DIAG_ is assembly mode's way out; the joint answers _OK_."""
    firmware.joints[105].assembly = True

    with JointBus() as bus:
        reply = bus.diag(105)

    assert reply is Kstx06PlusReply.OK, "Leaving assembly mode answers _OK_"
    assert not firmware.joints[105].assembly, "The joint must leave assembly"


def test_a_silent_joint_raises_naming_it(firmware: FakeKstx06PlusBus) -> None:
    """No answer within the timeout is an error that names the joint."""
    firmware.joints[105].answers = False

    with (
        JointBus(reply_timeout_s=_SHORT_TIMEOUT_S) as bus,
        pytest.raises(
            RuntimeError, match="Joint node 105 did not answer _DIAG_"
        ),
    ):
        bus.diag(105)


def test_a_joint_that_is_not_there_raises_naming_it(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A wrong address times out the same way; the error says what to check."""
    with (
        JointBus(reply_timeout_s=_SHORT_TIMEOUT_S) as bus,
        pytest.raises(RuntimeError, match="Joint node 1 did not answer"),
    ):
        bus.diag(1)


@pytest.mark.parametrize(
    ("node", "recipient"),
    [(103, "joint node 103"), (BROADCAST_NODE, "the broadcast address 255")],
    ids=["same-joint", "broadcast"],
)
def test_another_senders_command_during_a_request_stops_it(
    firmware: FakeKstx06PlusBus, node: int, recipient: str
) -> None:
    """Another tool commanding the joint, or every joint, ends the request.

    Its command's answer could be taken for the joint's answer to ours.
    """
    firmware.command_from_another_sender(node, _DIAG)

    with (
        JointBus() as bus,
        pytest.raises(
            RuntimeError, match=f"Another sender sent _DIAG_ to {recipient}"
        ),
    ):
        bus.diag(103)


def test_another_senders_command_to_another_joint_is_no_concern(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A command to a joint the request does not involve is skipped."""
    firmware.command_from_another_sender(106, _DIAG)

    with JointBus() as bus:
        reply = bus.diag(103)

    assert reply is Kstx06PlusReply.ACK, "Joint 103's own answer must count"


# --------------------------------------------------------------------- #
# read_parameters()
# --------------------------------------------------------------------- #
def test_read_parameters_sends_diag_then_reads_the_dump(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The dump comes back whole, every key the firmware prints."""
    with JointBus() as bus:
        parameters = bus.read_parameters(103)

    assert PARAMETER_KEYS <= parameters.keys(), f"Incomplete: {parameters}"
    assert parameters["can_addr"] == "0x67", "The dump is joint 103's own"
    assert _sent(firmware) == [
        (103, _DIAG),
        (103, b"_PARAM_"),
    ], "_DIAG_ first, then _PARAM_, both to joint 103 only"


def test_read_parameters_brakes_an_active_joint_first(
    firmware: FakeKstx06PlusBus,
) -> None:
    """An active joint refuses _PARAM_, so _DIAG_ comes first and brakes it."""
    firmware.joints[104].active = True

    with JointBus() as bus:
        parameters = bus.read_parameters(104)

    assert not firmware.joints[104].active, "The joint must be braked first"
    assert parameters["can_addr"] == "0x68", "Its dump must still be read"


def test_an_incomplete_dump_is_asked_for_again(
    firmware: FakeKstx06PlusBus,
) -> None:
    """A dump that lost frames is asked for again, and the next one used."""
    firmware.joints[103].garbled_dumps = 1

    with JointBus() as bus:
        parameters = bus.read_parameters(103)

    assert PARAMETER_KEYS <= parameters.keys(), f"Incomplete: {parameters}"
    asked = [payload for _, payload in _sent(firmware)].count(b"_PARAM_")
    assert asked == 2, f"The dump must be asked for twice, got {asked}"


def test_a_dump_that_never_completes_raises_after_three_tries(
    firmware: FakeKstx06PlusBus,
) -> None:
    """Three incomplete dumps in a row are an error, not a partial result."""
    firmware.joints[103].garbled_dumps = 3

    with (
        JointBus(reply_timeout_s=_SHORT_TIMEOUT_S) as bus,
        pytest.raises(
            RuntimeError,
            match="Joint node 103 did not send a complete parameter dump in 3",
        ),
    ):
        bus.read_parameters(103)

    asked = [payload for _, payload in _sent(firmware)].count(b"_PARAM_")
    assert asked == 3, f"The dump must be asked for three times, got {asked}"


# --------------------------------------------------------------------- #
# set_node_address() and set_bitrate()
# --------------------------------------------------------------------- #
def test_set_node_address_saves_and_the_joint_reboots_there(
    make_firmware: Callable[[Iterable[int]], FakeKstx06PlusBus],
) -> None:
    """A new joint at address 1 gets 104: _DIAG_, then _CANID_ with 104."""
    firmware = make_firmware([1])

    with JointBus() as bus:
        bus.set_node_address(1, 104)

    assert _sent(firmware) == [
        (1, _DIAG),
        (1, b"_CANID_\x68"),
    ], "_DIAG_ first, then _CANID_ with the new address, to joint 1 only"
    assert list(firmware.joints) == [104], "The joint must reboot at 104"


def test_set_bitrate_saves_and_the_joint_goes_quiet_at_the_old_rate(
    firmware: FakeKstx06PlusBus,
) -> None:
    """The joint reboots onto 500k; the bus, still at 1M, hears it no more."""
    with JointBus() as bus:
        bus.set_bitrate(103, CanBitrate.RATE_500K)
        firmware.tick()
        heard = {frame.node for frame in bus.frames(_LISTEN_S)}

    assert _sent(firmware) == [
        (103, _DIAG),
        (103, b"_CAN_\x02"),
    ], "_DIAG_ first, then _CAN_ with the 500k code, to joint 103 only"
    assert 103 not in heard, "A joint at another bitrate is not heard"


@pytest.mark.parametrize(
    "change",
    [
        lambda bus: bus.set_node_address(103, 110),
        lambda bus: bus.set_bitrate(103, CanBitrate.RATE_500K),
    ],
    ids=["address", "bitrate"],
)
def test_a_setting_the_joint_could_not_save_raises(
    firmware: FakeKstx06PlusBus, change: Callable[[JointBus], None]
) -> None:
    """_E1_ means the save failed: the joint keeps its old setting."""
    firmware.joints[103].save_fails = True

    with (
        JointBus() as bus,
        pytest.raises(RuntimeError, match=r"Joint node 103 .*_E1_"),
    ):
        change(bus)

    assert 103 in firmware.joints, "The joint must keep its old address"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda bus: bus.set_node_address(103, 255), "address"),
        (lambda bus: bus.set_node_address(103, -1), "address"),
        (lambda bus: bus.set_bitrate(103, CanBitrate.RATE_100K), "bitrate"),
    ],
    ids=["broadcast-address", "negative-address", "100k"],
)
def test_a_setting_the_joint_would_refuse_is_never_sent(
    firmware: FakeKstx06PlusBus,
    change: Callable[[JointBus], None],
    match: str,
) -> None:
    """A bad value is refused before anything, even _DIAG_, is sent."""
    with JointBus() as bus, pytest.raises(ValueError, match=match):
        change(bus)

    assert firmware.writes == [], "Nothing may be sent for a refused value"


# --------------------------------------------------------------------- #
# What the bus may send
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "request_",
    [
        lambda bus: bus.diag(BROADCAST_NODE),
        lambda bus: bus.read_parameters(BROADCAST_NODE),
        lambda bus: bus.set_node_address(BROADCAST_NODE, 104),
        lambda bus: bus.set_bitrate(BROADCAST_NODE, CanBitrate.RATE_1M),
    ],
    ids=["diag", "parameters", "address", "bitrate"],
)
def test_nothing_is_ever_sent_to_the_broadcast_address(
    firmware: FakeKstx06PlusBus, request_: Callable[[JointBus], object]
) -> None:
    """Every joint obeys 255: a broadcast _CANID_ would readdress them all."""
    with JointBus() as bus, pytest.raises(ValueError, match="broadcast"):
        request_(bus)

    assert firmware.writes == [], "Nothing may be sent to the broadcast address"


def test_the_bus_only_ever_sends_diag_and_the_settings_commands(
    make_firmware: Callable[[Iterable[int]], FakeKstx06PlusBus],
) -> None:
    """Never _ACTIVE_, _SA_ or _MT_: the bus cannot move a joint.

    Every frame is an extended, unpadded command to one joint.
    """
    firmware = make_firmware([1, 103, 104])
    firmware.joints[104].active = True

    with JointBus() as bus:
        bus.diag(104)
        bus.read_parameters(103)
        bus.set_bitrate(103, CanBitrate.RATE_1M)
        bus.set_node_address(1, 105)

    for frame in firmware.writes:
        message_type, node = parse_arbitration_id(frame.id)
        payload = bytes(frame.data)
        assert message_type == MessageType.COMMAND, "Only commands are sent"
        assert node != BROADCAST_NODE, "Never to the broadcast address"
        assert frame.flags & EXT, "Every frame must have a 29-bit ID"
        assert frame.dlc == len(payload), f"{payload!r} must not be padded"
        assert payload == _DIAG or payload.startswith(
            (b"_PARAM_", b"_CANID_", b"_CAN_")
        ), f"The bus may not send {payload!r}"
