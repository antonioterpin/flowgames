"""Tests for MyActuator channel discovery and its failure diagnosis.

``detect_channel`` reports the usable Kvaser channels, physical ones
first so a caller taking the first entry does not land on a virtual
channel. When it finds none, ``diagnose_missing_channels`` reads sysfs to
say *why* -- an adapter claimed by the in-kernel driver, an unbound
adapter, a canlib/linuxcan version skew, or no Kvaser hardware at all --
because "zero channels" alone is not actionable.
"""

import threading
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.support.fake_canlib import VIRTUAL_CAP, FakeCanlib, FakeChannel


def test_detect_channel_deprioritizes_virtual_channels(
    patched_canlib: FakeCanlib,
) -> None:
    """Virtual Kvaser channels are returned after physical ones.

    So a caller picking the first prefers a real interface. Channel
    indices are reported as strings.
    """
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    # Channel 0 virtual, channel 1 physical -> physical must come first. The
    # virtual marker lives in channel_cap; channel_flags is 0 on a closed
    # channel, so reading flags would (wrongly) call every channel physical.
    patched_canlib.channel_caps = [VIRTUAL_CAP, 0]
    ports = ActuatorMyActuator.detect_channel()
    assert ports, "detect_channel must list every usable channel."
    assert all(
        isinstance(p, str) for p in ports
    ), f"detect_channel must return channel indices as strings, got {ports!r}."
    assert ports[0] == "1", "The physical channel must be listed first."
    assert ports[-1] == "0", "The virtual channel must be listed last."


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


def test_detect_channel_zero_channels_logs_diagnosis_once(
    monkeypatch: pytest.MonkeyPatch, spy_logger: MagicMock
) -> None:
    """detect_channel with no channels ERROR-logs the diagnosis, once."""
    import flowgames.actuation.hw.myactuator.actuator as m

    monkeypatch.setattr(
        m, "_canlib_module", FakeCanlib(FakeChannel(), n_channels=0)
    )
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
