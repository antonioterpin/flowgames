"""Tests for the CAN plumbing shared by the Kvaser drivers.

Actuators and sensors on the same Kvaser bus share one vocabulary: the
bitrate names a YAML config uses, their canlib constants, and the frame
flags canlib sets. These tests pin that vocabulary in its shared home, so
every driver on the bus resolves a bitrate and reads a flag the same way.

They also cover channel discovery: ``detect_channels`` lists the usable
Kvaser channels, physical ones first so a caller taking the first entry
does not land on a virtual channel. When it finds none,
``diagnose_missing_channels`` reads sysfs to say *why* -- an adapter
claimed by the in-kernel driver, an unbound adapter, a canlib/linuxcan
version skew, or no Kvaser hardware at all -- because "zero channels"
alone is not actionable.

The bus lock keeps operator tools off a channel while a run uses it: a
run's drivers share the lock, an operator tool needs it alone, a refusal
is immediate and says who holds it, and the lock ends with its process.
Every test here keeps its locks in its own directory, never the real one.

Last, the parameter dump: the joints and the load cell answer ``_PARAM_``
with the same text, which one reassembler rebuilds from its 8-byte frames,
parsing what is left of a dump that lost frames rather than raising.
"""

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import goggles as gg
import pytest

from flowgames import can
from flowgames.loadcell.hw import protocol as load_cell_protocol
from tests.support.fake_canlib import VIRTUAL_CAP, FakeCanlib, FakeChannel


@pytest.mark.parametrize("bitrate", list(can.CanBitrate))
def test_can_bitrate_enum_members_are_strings(bitrate: can.CanBitrate) -> None:
    """Every CanBitrate member is a string so it round-trips through YAML.

    YAML deserialises scalars as plain strings; requiring string
    compatibility means config files can use '1M' and the enum value
    compares equal.
    """
    assert isinstance(bitrate, str), (
        "CanBitrate members must be strings to survive YAML, got"
        f" {type(bitrate)}"
    )
    assert (
        can.CanBitrate(bitrate.value) is bitrate
    ), f"A bitrate must round-trip through its own value, got {bitrate!r}"


def test_to_canlib_bitrate_maps_each_rate_to_its_canlib_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each bitrate resolves to the canlib constant of the same rate."""
    constants = {
        f"canBITRATE_{bitrate.value}": index
        for index, bitrate in enumerate(can.CanBitrate)
    }
    monkeypatch.setattr(can, "_canlib", SimpleNamespace(**constants))

    for bitrate in can.CanBitrate:
        assert (
            can.to_canlib_bitrate(bitrate)
            == constants[f"canBITRATE_{bitrate.value}"]
        ), f"{bitrate.value} must resolve to canBITRATE_{bitrate.value}"


def test_to_canlib_bitrate_without_canlib_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the Kvaser driver a bitrate cannot be resolved."""
    monkeypatch.setattr(can, "_canlib", None)

    with pytest.raises(ImportError, match="canlib"):
        can.to_canlib_bitrate(can.CanBitrate.RATE_1M)


@pytest.mark.parametrize(
    ("flag", "value"),
    [("ERROR_FRAME_FLAG", 0x20), ("EXTENDED_ID_FLAG", 0x0004)],
)
def test_frame_flags_match_canlib(flag: str, value: int) -> None:
    """The flags equal canlib's MessageFlag values, usable without canlib."""
    assert (
        getattr(can, flag) == value
    ), f"{flag} must equal canlib's MessageFlag value {value:#x}"


def test_detect_channels_deprioritizes_virtual_channels() -> None:
    """Virtual Kvaser channels are returned after physical ones.

    So a caller picking the first prefers a real interface. Channel
    indices are reported as strings.
    """
    canlib = FakeCanlib(FakeChannel())
    # Channel 0 virtual, channel 1 physical -> physical must come first. The
    # virtual marker lives in channel_cap; channel_flags is 0 on a closed
    # channel, so reading flags would (wrongly) call every channel physical.
    canlib.channel_caps = [VIRTUAL_CAP, 0]

    ports = can.detect_channels(canlib)

    assert ports == [
        "1",
        "0",
    ], f"The physical channel must come first, as a string, got {ports!r}"


def _fake_sysfs(tmp_path: Any, driver: str | None) -> str:
    """Build a sysfs skeleton with one Kvaser interface bound to ``driver``."""
    root = tmp_path / "usb"
    dev = root / "1-12.2"
    iface = dev / "1-12.2:1.0"
    iface.mkdir(parents=True)
    (dev / "idVendor").write_text("0bfd\n")
    if driver is not None:
        target = tmp_path / "drivers" / driver
        target.mkdir(parents=True)
        (iface / "driver").symlink_to(target)
    return str(root)


def test_diagnose_reports_socketcan_conflict(tmp_path: Any) -> None:
    """The in-kernel driver claiming the adapter names the fix script."""
    msg = can.diagnose_missing_channels(
        FakeCanlib(FakeChannel()), _fake_sysfs(tmp_path, "kvaser_usb")
    )
    assert (
        msg is not None
    ), "An adapter claimed by the in-kernel driver must be diagnosed."
    assert (
        "kvaser_usb" in msg
    ), f"The diagnosis must name the conflicting driver, got {msg}"
    assert (
        "fix-kvaser-driver.sh" in msg
    ), f"The diagnosis must point at the fix script, got {msg}"


def test_diagnose_reports_unbound_adapter(tmp_path: Any) -> None:
    """An adapter with no driver bound points at linuxcan + the script."""
    msg = can.diagnose_missing_channels(
        FakeCanlib(FakeChannel()), _fake_sysfs(tmp_path, None)
    )
    assert msg is not None, "An adapter with no driver bound must be diagnosed."
    assert (
        "no USB driver" in msg
    ), f"The diagnosis must say the adapter is unbound, got {msg}"
    assert (
        "fix-kvaser-driver.sh" in msg
    ), f"The diagnosis must point at the fix script, got {msg}"


def test_diagnose_linuxcan_bound_reports_version_skew(tmp_path: Any) -> None:
    """Bound to mhydra yet zero channels -> canlib/linuxcan skew message."""
    msg = can.diagnose_missing_channels(
        FakeCanlib(FakeChannel()), _fake_sysfs(tmp_path, "mhydra")
    )
    assert (
        msg is not None
    ), "Bound to mhydra yet zero channels must be diagnosed."
    assert (
        "mhydra" in msg
    ), f"The diagnosis must name the bound driver, got {msg}"
    assert (
        "linuxcan" in msg
    ), f"The diagnosis must name the skewed package, got {msg}"


def test_diagnose_none_without_kvaser_hardware(tmp_path: Any) -> None:
    """No Kvaser on USB: zero channels is the truth, nothing to explain."""
    root = tmp_path / "usb"
    root.mkdir()
    assert (
        can.diagnose_missing_channels(FakeCanlib(FakeChannel()), str(root))
        is None
    ), "With no Kvaser on USB, zero channels needs no explanation."


def test_diagnose_reports_missing_canlib(tmp_path: Any) -> None:
    """A missing canlib package is its own actionable message."""
    msg = can.diagnose_missing_channels(None, str(tmp_path))
    assert msg is not None, "A missing canlib package must be diagnosed."
    assert (
        "canlib" in msg
    ), f"The diagnosis must name the missing package, got {msg}"


def test_detect_channels_zero_channels_logs_diagnosis_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_channels with no channels ERROR-logs the diagnosis, once."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    monkeypatch.setattr(can, "_no_channel_diagnosis_logged", threading.Event())
    monkeypatch.setattr(
        can,
        "diagnose_missing_channels",
        lambda canlib_module, sysfs_usb_root="": "adapter stolen -- run it",
    )
    canlib = FakeCanlib(FakeChannel(), n_channels=0)

    assert (
        can.detect_channels(canlib) == []
    ), "With no channels detect_channels must return empty."
    assert (
        can.detect_channels(canlib) == []
    ), "A second call must still return empty."
    assert log.error.call_count == 1, (
        "The diagnosis must be logged once, not per call, got"
        f" {log.error.call_count}"
    )
    assert "adapter stolen" in str(log.error.call_args_list[0][0][0]), (
        "The logged diagnosis must be the real one, got"
        f" {log.error.call_args_list}"
    )


# --- The bus lock ------------------------------------------------------------


def test_runs_share_a_channel(tmp_path: Path) -> None:
    """The joints' and the load cell's drivers hold the lock together."""
    joints = can.CanBusLock(0, "run", lock_dir=tmp_path)
    load_cell = can.CanBusLock(0, "run", lock_dir=tmp_path)

    with joints, load_cell:
        assert joints.held, "The first run must hold the lock"
        assert load_cell.held, "A second run must hold it too"


def test_an_operator_tool_is_refused_during_a_run(tmp_path: Path) -> None:
    """A tool cannot send commands while a run's drivers are open."""
    tool = can.CanBusLock(0, "operator", lock_dir=tmp_path)

    with (
        can.CanBusLock(0, "run", lock_dir=tmp_path),
        pytest.raises(
            can.CanBusBusyError,
            match="A FlowGames run is using CAN channel 0",
        ),
    ):
        tool.acquire()
    assert not tool.held, "A refused tool must hold nothing"


def test_a_run_is_refused_while_an_operator_tool_is_open(
    tmp_path: Path,
) -> None:
    """A run cannot start in the middle of a calibration, say."""
    with (
        can.CanBusLock(0, "operator", lock_dir=tmp_path),
        pytest.raises(
            can.CanBusBusyError,
            match="An operator tool is using CAN channel 0",
        ),
    ):
        can.CanBusLock(0, "run", lock_dir=tmp_path).acquire()


def test_two_operator_tools_refuse_each_other(tmp_path: Path) -> None:
    """Only one operator tool talks to the bus at a time."""
    with (
        can.CanBusLock(0, "operator", lock_dir=tmp_path),
        pytest.raises(
            can.CanBusBusyError,
            match="Another operator tool is using CAN channel 0",
        ),
    ):
        can.CanBusLock(0, "operator", lock_dir=tmp_path).acquire()


def test_channels_are_locked_separately(tmp_path: Path) -> None:
    """A run on channel 0 does not stop a tool on channel 1."""
    with (
        can.CanBusLock(0, "run", lock_dir=tmp_path),
        can.CanBusLock(1, "operator", lock_dir=tmp_path) as tool,
    ):
        assert tool.held, "A tool on another channel must get its lock"


def test_the_lock_is_free_again_after_its_with_block(tmp_path: Path) -> None:
    """Leaving the with block releases the lock; releasing twice is safe."""
    run = can.CanBusLock(0, "run", lock_dir=tmp_path)
    with run:
        pass
    run.release()

    assert not run.held, "A released lock must no longer be held"
    with can.CanBusLock(0, "operator", lock_dir=tmp_path) as tool:
        assert tool.held, "A tool must get the lock once the run has ended"


def test_taking_a_held_lock_again_changes_nothing(tmp_path: Path) -> None:
    """A tool that takes its own lock twice is not refused by itself."""
    with can.CanBusLock(0, "operator", lock_dir=tmp_path) as tool:
        tool.acquire()

        assert tool.held, "Taking a held lock again must keep it held"


def test_a_refused_tool_leaves_the_lock_free_once_the_run_ends(
    tmp_path: Path,
) -> None:
    """Being refused must not leave part of a lock behind."""
    run = can.CanBusLock(0, "run", lock_dir=tmp_path)
    run.acquire()
    with pytest.raises(can.CanBusBusyError):
        can.CanBusLock(0, "operator", lock_dir=tmp_path).acquire()
    run.release()

    with can.CanBusLock(0, "operator", lock_dir=tmp_path) as tool:
        assert tool.held, "The refusal must not have kept a hold"


def test_a_refusal_is_immediate(tmp_path: Path) -> None:
    """A refused lock raises at once rather than waiting its turn."""
    with can.CanBusLock(0, "run", lock_dir=tmp_path):
        start = time.monotonic()
        with pytest.raises(can.CanBusBusyError):
            can.CanBusLock(0, "operator", lock_dir=tmp_path).acquire()
        elapsed = time.monotonic() - start

    assert elapsed < 1.0, f"A refusal must not wait, took {elapsed:.2f} s"


def test_a_killed_process_frees_the_lock(tmp_path: Path) -> None:
    """The lock ends with its process, so a crash leaves none behind."""
    code = (
        "import time\n"
        "from flowgames import can\n"
        f"can.CanBusLock(0, 'run', lock_dir={str(tmp_path)!r}).acquire()\n"
        "print('held', flush=True)\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None, "The child's output must be piped"
        assert (
            child.stdout.readline().strip() == "held"
        ), "The child process must take the run lock"
        with pytest.raises(can.CanBusBusyError):
            can.CanBusLock(0, "operator", lock_dir=tmp_path).acquire()

        child.kill()
        child.wait(timeout=10)

        with can.CanBusLock(0, "operator", lock_dir=tmp_path) as tool:
            assert tool.held, "A killed run must not keep the lock"
    finally:
        child.kill()
        child.wait(timeout=10)


def test_the_lock_file_is_per_channel_in_the_lock_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FLOWGAMES_CAN_LOCK_DIR moves every lock, as the test suite's does."""
    monkeypatch.setenv("FLOWGAMES_CAN_LOCK_DIR", str(tmp_path))

    with can.CanBusLock(3, "run") as run:
        assert run.path == (
            tmp_path / "flowgames-can-3.lock"
        ), f"Channel 3's lock must be in the lock directory, got {run.path}"
        assert run.path.exists(), "Holding the lock must create its file"


def _refuse_creating_existing_files(
    monkeypatch: pytest.MonkeyPatch,
) -> list[int]:
    """Make ``os.open`` refuse O_CREAT on an existing file, as Linux does.

    With ``fs.protected_regular``, opening another user's file in a sticky
    shared directory such as /tmp with O_CREAT is refused even when the
    file is readable, so the second user of a machine meets this.

    Returns:
        The flags of every ``os.open`` call, in order.
    """
    real_open = os.open
    calls: list[int] = []

    def protected_open(path: Any, flags: int, mode: int = 0o777) -> int:
        calls.append(flags)
        if flags & os.O_CREAT and Path(path).exists():
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, flags, mode)

    monkeypatch.setattr(can.os, "open", protected_open)
    return calls


def test_another_users_lock_file_can_be_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock file someone else created is opened, not re-created."""
    (tmp_path / "flowgames-can-0.lock").touch()
    _refuse_creating_existing_files(monkeypatch)

    with can.CanBusLock(0, "run", lock_dir=tmp_path) as run:
        assert run.held, "An existing lock file must not need O_CREAT"


def test_a_missing_lock_file_is_still_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first user of a channel creates its lock file."""
    calls = _refuse_creating_existing_files(monkeypatch)

    with can.CanBusLock(0, "run", lock_dir=tmp_path) as run:
        assert run.held, "The first user must take the lock"
        assert run.path.exists(), "The first user must create the lock file"
    assert any(
        flags & os.O_CREAT for flags in calls
    ), "Only a missing lock file may be opened with O_CREAT"


def test_a_lock_file_created_meanwhile_is_still_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another user creating the file between the two opens is no error.

    ``can.os`` is the global ``os`` module, so the patched ``open`` must
    create the other user's file through the real one.
    """
    lock_file = tmp_path / "flowgames-can-0.lock"
    real_open = os.open
    attempts: list[int] = []

    def racing_open(path: Any, flags: int, mode: int = 0o777) -> int:
        attempts.append(flags)
        if len(attempts) == 1:
            raise FileNotFoundError(2, "No such file", str(path))
        if flags & os.O_CREAT:
            os.close(real_open(lock_file, os.O_CREAT | os.O_RDONLY))  # won
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, flags, mode)

    monkeypatch.setattr(can.os, "open", racing_open)

    with can.CanBusLock(0, "run", lock_dir=tmp_path) as run:
        assert run.held, "Losing the creation race must still take the lock"


def test_by_default_the_lock_is_in_the_temp_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every FlowGames process on the machine finds the same file."""
    monkeypatch.delenv("FLOWGAMES_CAN_LOCK_DIR", raising=False)

    lock = can.CanBusLock(0, "run")

    assert lock.path == (
        Path(tempfile.gettempdir()) / "flowgames-can-0.lock"
    ), f"The default lock must be in the temp directory, got {lock.path}"


@pytest.mark.parametrize(
    ("channel", "role", "message"),
    [(0, "listener", "role"), (-1, "run", "channel")],
    ids=["unknown-role", "negative-channel"],
)
def test_a_lock_needs_a_known_role_and_a_channel(
    tmp_path: Path, channel: int, role: str, message: str
) -> None:
    """A lock is for a run or an operator tool, on a real channel index."""
    with pytest.raises(ValueError, match=message):
        can.CanBusLock(channel, role, lock_dir=tmp_path)  # type: ignore[arg-type]


# --------------------------------------------------------------------- #
# Parameter dump
# --------------------------------------------------------------------- #
# A joint's _PARAM_ dump as its firmware prints it (main.cpp,
# CANSendParameters), here from joint 103; the values are an example.
_JOINT_DUMP = (
    b"_P_BEG_"
    b"addr=0x67\r\n"
    b"ina219=0x40\r\n"
    b"dac_pivot=2048\r\n"
    b"rf_over_rin_milli=4700\r\n"
    b"iir_fc_milli_hz=20000\r\n"
    b"iir_enabled=0\r\n"
    b"pid_p_micro=1000\r\n"
    b"pid_i_micro=0\r\n"
    b"pid_d_micro=0\r\n"
    b"jiggle_band_milli_a=150\r\n"
    b"stall_milli_a=900\r\n"
    b"feedback_period_ms=10\r\n"
    b"can_addr=0x67\r\n"
    b"can_bitrate=3\r\n"
    b"adc_per_angle_milli=91022\r\n"
    b"angle_span_deg_milli=12000\r\n"
    b"deadband_deg_milli=0\r\n"
    b"deadband_hold_i=0\r\n"
    b"_P_END"
)
_JOINT_PARAMETERS = {
    "addr": "0x67",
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
    "can_addr": "0x67",
    "can_bitrate": "3",
    "adc_per_angle_milli": "91022",
    "angle_span_deg_milli": "12000",
    "deadband_deg_milli": "0",
    "deadband_hold_i": "0",
}


def _frames(data: bytes) -> list[bytes]:
    """Split a text into the 8-byte frames a node sends it in."""
    return [data[i : i + 8] for i in range(0, len(data), 8)]


def test_a_joints_parameter_dump_is_reassembled_from_its_frames() -> None:
    """Every key=value line comes back once the frame ending the dump does."""
    assembler = can.ParameterDumpAssembler()
    frames = _frames(_JOINT_DUMP)

    partial = [assembler.add(frame) for frame in frames[:-1]]
    parameters = assembler.add(frames[-1])

    assert all(
        result is None for result in partial
    ), "Nothing may be returned before the dump has ended"
    assert (
        parameters == _JOINT_PARAMETERS
    ), f"The dump must parse to every key and value, got {parameters}"


def test_a_dump_with_lost_frames_parses_what_is_left() -> None:
    """Frames lost on the bus garble lines; the dump never raises.

    The load cell's firmware never resends a frame that lost arbitration,
    so its dumps can arrive with whole frames missing (on the setup,
    2026-10-18). Raising would stop a driver's read thread; instead a line
    left without ``=`` is skipped, and the missing keys show the caller the
    dump is incomplete.
    """
    assembler = can.ParameterDumpAssembler()
    frames = _frames(_JOINT_DUMP)
    del frames[14:17]

    results = [assembler.add(frame) for frame in frames]

    parameters = results[-1]
    assert parameters is not None, "The dump ended, so it must parse"
    assert not (
        _JOINT_PARAMETERS.keys() <= parameters.keys()
    ), f"Keys must be missing from a dump that lost frames, got {parameters}"


def test_frames_before_a_dump_begins_are_ignored() -> None:
    """Replies already queued, or a dump's tail, cannot start a dump."""
    assembler = can.ParameterDumpAssembler()

    assert assembler.add(b"_OK_") is None, "A reply cannot start a dump"
    assert assembler.add(b"=0\r\n") is None, "A stray chunk cannot either"
    results = [assembler.add(frame) for frame in _frames(_JOINT_DUMP)]

    assert (
        results[-1] == _JOINT_PARAMETERS
    ), "The dump must still parse whole after unrelated frames"


def test_a_new_dump_restarts_the_reassembly() -> None:
    """A dump cut short and asked for again parses as the new dump alone."""
    assembler = can.ParameterDumpAssembler()
    for frame in _frames(_JOINT_DUMP)[:10]:
        assembler.add(frame)

    results = [assembler.add(frame) for frame in _frames(_JOINT_DUMP)]

    assert (
        results[-1] == _JOINT_PARAMETERS
    ), "Nothing of the abandoned dump may reach the new one"


def test_the_load_cell_shares_the_reassembler() -> None:
    """One reassembler serves every node; the load cell keeps its names."""
    assert (
        load_cell_protocol.ParameterDumpAssembler is can.ParameterDumpAssembler
    ), "The load cell must use the shared reassembler, not a copy"
    assert (
        load_cell_protocol.PARAMETERS_BEGIN
        == can.PARAMETERS_BEGIN
        == b"_P_BEG_"
    ), "Both nodes begin a dump with _P_BEG_"
    assert (
        load_cell_protocol.PARAMETERS_END == can.PARAMETERS_END == b"_P_END"
    ), "Both nodes end a dump with _P_END"
