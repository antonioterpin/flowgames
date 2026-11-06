"""Tests for the GSV amplifier listing diagnostic.

The local.yaml walkthrough needs the USB serial number and data port of
every connected GSV-3USB amplifier. That listing must be a checked-in,
enumeration-only entry point (``tests.hw_diagnostics.detect_port.
gsv_amplifiers``) rather than an inline snippet, so nothing ad hoc runs
against the hardware machine.
"""

from __future__ import annotations

import pytest

from flowgames.torque.gsv3.hw.sensor import TorqueSensorGSV
from flowgames.usb import UsbSerialPort
from tests.hw_diagnostics.detect_port import gsv_amplifiers


def _port(serial: str, device: str) -> UsbSerialPort:
    return UsbSerialPort(
        device=device,
        vid=0x0403,
        pid=0x6010,
        serial_number=serial,
        location=None,
        description="GSV-3USB",
    )


def test_list_amplifiers_resolves_one_data_port_per_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The listing is find_devices with the amplifier's USB identity."""
    seen: dict[str, object] = {}

    def fake_find_devices(**kwargs: object) -> list[UsbSerialPort]:
        seen.update(kwargs)
        return [_port("25456341", "/dev/ttyUSB1")]

    monkeypatch.setattr(
        "flowgames.torque.gsv3.hw.sensor.find_devices", fake_find_devices
    )
    amplifiers = TorqueSensorGSV.list_amplifiers()

    assert seen == {
        "vid": 0x0403,
        "pid": 0x6010,
        "description_contains": "GSV",
    }, "the listing must pin the amplifier's USB identity"
    assert [(a.serial_number, a.device) for a in amplifiers] == [
        ("25456341", "/dev/ttyUSB1")
    ], "one entry per physical amplifier: serial number and data port"


def test_detect_port_is_the_device_column_of_the_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_port stays the ports-only view of the same enumeration."""
    monkeypatch.setattr(
        TorqueSensorGSV,
        "list_amplifiers",
        classmethod(
            lambda cls: [
                _port("25456341", "/dev/ttyUSB1"),
                _port("24364234", "/dev/ttyUSB3"),
            ]
        ),
    )
    assert TorqueSensorGSV.detect_port() == [
        "/dev/ttyUSB1",
        "/dev/ttyUSB3",
    ], "detect_port must agree with the listing"


def test_script_prints_serial_and_data_port_per_amplifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The diagnostic emits one ``serial data-port`` line per amplifier."""
    monkeypatch.setattr(
        TorqueSensorGSV,
        "list_amplifiers",
        classmethod(
            lambda cls: [
                _port("25456341", "/dev/ttyUSB1"),
                _port("24364234", "/dev/ttyUSB3"),
            ]
        ),
    )
    lines: list[str] = []
    monkeypatch.setattr(gsv_amplifiers, "_emit", lines.append)

    assert gsv_amplifiers.run() == 0, "a non-empty listing exits 0"
    assert lines == [
        "25456341 /dev/ttyUSB1",
        "24364234 /dev/ttyUSB3",
    ], "one line per amplifier: USB serial number, then the data port"


def test_script_fails_loudly_when_nothing_is_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No amplifier is an actionable error, not an empty success."""
    monkeypatch.setattr(
        TorqueSensorGSV, "list_amplifiers", classmethod(lambda cls: [])
    )
    lines: list[str] = []
    monkeypatch.setattr(gsv_amplifiers, "_emit", lines.append)

    assert gsv_amplifiers.run() == 1, "an empty listing exits nonzero"
    assert any(
        "No GSV" in line for line in lines
    ), "the error must name what was not found"
