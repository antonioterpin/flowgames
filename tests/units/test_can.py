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
"""

import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import goggles as gg
import pytest

from flowgames import can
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
