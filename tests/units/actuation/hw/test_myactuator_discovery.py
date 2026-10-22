"""Tests for MyActuator channel discovery and its failure diagnosis.

``detect_channel`` reports only physical Kvaser channels so a caller
never selects a virtual channel. When it finds none,
``diagnose_missing_channels`` reads sysfs to
say *why* -- an adapter claimed by the in-kernel driver, an unbound
adapter, a canlib/linuxcan version skew, or no Kvaser hardware at all --
because "zero channels" alone is not actionable.
"""

import threading
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.support.fake_canlib import VIRTUAL_CAP, FakeCanlib, FakeChannel


def test_detect_channel_excludes_virtual_channels(
    patched_canlib: FakeCanlib,
) -> None:
    """Virtual channels cannot reach motors and must never be selected."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    # Channel 0 virtual, channel 1 physical -> physical must come first. The
    # virtual marker lives in channel_cap; channel_flags is 0 on a closed
    # channel, so reading flags would (wrongly) call every channel physical.
    patched_canlib.channel_caps = [VIRTUAL_CAP, 0]
    ports = ActuatorMyActuator.detect_channel()
    assert ports == ["1"], "Only the physical channel should be returned."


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


def test_diagnose_reports_socketcan_conflict(
    tmp_path: Any, patched_canlib: FakeCanlib
) -> None:
    """The in-kernel driver claiming the adapter names the fix script."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    msg = ActuatorMyActuator.diagnose_missing_channels(
        _fake_sysfs(tmp_path, "kvaser_usb")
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


def test_diagnose_reports_unbound_adapter(
    tmp_path: Any, patched_canlib: FakeCanlib
) -> None:
    """An adapter with no driver bound points at linuxcan + the script."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    msg = ActuatorMyActuator.diagnose_missing_channels(
        _fake_sysfs(tmp_path, None)
    )
    assert msg is not None, "An adapter with no driver bound must be diagnosed."
    assert (
        "no USB driver" in msg
    ), f"The diagnosis must say the adapter is unbound, got {msg}"
    assert (
        "fix-kvaser-driver.sh" in msg
    ), f"The diagnosis must point at the fix script, got {msg}"


def test_diagnose_linuxcan_bound_reports_version_skew(
    tmp_path: Any, patched_canlib: FakeCanlib
) -> None:
    """Bound to mhydra yet zero channels -> canlib/linuxcan skew message."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    msg = ActuatorMyActuator.diagnose_missing_channels(
        _fake_sysfs(tmp_path, "mhydra")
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


def test_diagnose_none_without_kvaser_hardware(
    tmp_path: Any, patched_canlib: FakeCanlib
) -> None:
    """No Kvaser on USB: zero channels is the truth, nothing to explain."""
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    root = tmp_path / "usb"
    root.mkdir()
    assert (
        ActuatorMyActuator.diagnose_missing_channels(str(root)) is None
    ), "With no Kvaser on USB, zero channels needs no explanation."


def test_diagnose_reports_missing_canlib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A missing canlib package is its own actionable message."""
    import flowgames.actuation.hw.myactuator.actuator as m

    monkeypatch.setattr(m, "_canlib_module", None)
    msg = m.ActuatorMyActuator.diagnose_missing_channels(str(tmp_path))
    assert msg is not None, "A missing canlib package must be diagnosed."
    assert (
        "canlib" in msg
    ), f"The diagnosis must name the missing package, got {msg}"


@pytest.mark.parametrize("channel_caps", [[], [VIRTUAL_CAP, VIRTUAL_CAP]])
def test_detect_channel_no_physical_channels_logs_diagnosis_once(
    monkeypatch: pytest.MonkeyPatch,
    spy_logger: MagicMock,
    channel_caps: list[int],
) -> None:
    """Virtual channels must not hide an absent physical driver."""
    import flowgames.actuation.hw.myactuator.actuator as m

    backend = FakeCanlib(FakeChannel(), n_channels=len(channel_caps))
    backend.channel_caps = channel_caps
    monkeypatch.setattr(m, "_canlib_module", backend)
    monkeypatch.setattr(m, "_no_channel_diagnosis_logged", threading.Event())
    monkeypatch.setattr(
        m.ActuatorMyActuator,
        "diagnose_missing_channels",
        staticmethod(lambda sysfs_usb_root="": "adapter stolen -- run it"),
    )
    assert (
        m.ActuatorMyActuator.detect_channel() == []
    ), "With no channels detect_channel must return empty."
    assert (
        m.ActuatorMyActuator.detect_channel() == []
    ), "A second call must still return empty."
    assert spy_logger.error.call_count == 1, (
        "The diagnosis must be logged once, not per call, got"
        f" {spy_logger.error.call_count}"
    )
    assert "adapter stolen" in str(spy_logger.error.call_args_list[0][0][0]), (
        "The logged diagnosis must be the real one, got"
        f" {spy_logger.error.call_args_list}"
    )


@pytest.mark.parametrize("metadata_error", [False, True])
def test_physical_channel_open_failure_does_not_imply_driver_conflict(
    monkeypatch: pytest.MonkeyPatch,
    patched_canlib: FakeCanlib,
    spy_logger: MagicMock,
    metadata_error: bool,
) -> None:
    """Busy channels or unavailable metadata must not invent a USB fault."""
    import flowgames.actuation.hw.myactuator.actuator as m

    patched_canlib.channel_caps = [VIRTUAL_CAP, 0]
    if metadata_error:
        monkeypatch.setattr(
            patched_canlib,
            "ChannelData",
            MagicMock(side_effect=RuntimeError("metadata unavailable")),
        )
    monkeypatch.setattr(m, "_no_channel_diagnosis_logged", threading.Event())
    diagnosis = MagicMock(return_value="driver conflict")
    monkeypatch.setattr(
        m.ActuatorMyActuator, "diagnose_missing_channels", diagnosis
    )
    monkeypatch.setattr(
        patched_canlib,
        "openChannel",
        MagicMock(side_effect=RuntimeError("channel busy")),
    )
    assert (
        m.ActuatorMyActuator.scan_bus(channel=1) == []
    ), "An unavailable channel must return no motors."
    diagnosis.assert_not_called()
    spy_logger.error.assert_not_called()


def test_scan_virtual_channel_reports_problem_without_opening(
    monkeypatch: pytest.MonkeyPatch,
    patched_canlib: FakeCanlib,
    spy_logger: MagicMock,
) -> None:
    """A virtual scan should explain the problem before touching the bus."""
    import flowgames.actuation.hw.myactuator.actuator as m

    patched_canlib.channel_caps = [VIRTUAL_CAP, VIRTUAL_CAP]
    monkeypatch.setattr(m, "_no_channel_diagnosis_logged", threading.Event())
    monkeypatch.setattr(
        m.ActuatorMyActuator,
        "diagnose_missing_channels",
        staticmethod(lambda: "physical adapter unbound"),
    )
    open_channel = MagicMock()
    monkeypatch.setattr(patched_canlib, "openChannel", open_channel)
    assert (
        m.ActuatorMyActuator.scan_bus(channel=0) == []
    ), "Virtual channels cannot find physical motors."
    open_channel.assert_not_called()
    warnings = " ".join(
        str(c.args[0]) for c in spy_logger.warning.call_args_list
    )
    assert (
        "channel 0 is virtual" in warnings
    ), "The scan must identify the selected channel as virtual."
    spy_logger.error.assert_called_once_with("physical adapter unbound")
