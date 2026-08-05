"""Unit tests for the shared USB-serial discovery helper."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from flowgames import usb


@dataclass
class FakePort:
    """Minimal stand-in for serial.tools.list_ports.ListPortInfo."""

    device: str
    vid: int | None = None
    pid: int | None = None
    serial_number: str | None = None
    location: str | None = None
    description: str | None = None

    def __lt__(self, other: FakePort) -> bool:
        """Sort by device name, like ListPortInfo."""
        return self.device < other.device


# Two FTDI GSV amplifiers (each two interfaces) + one STM32 + one CP2104.
_GSV_A0 = FakePort(
    "/dev/ttyUSB0", 0x0403, 0x6010, "AAA", "1-11.1:1.0", "GSV-3USB"
)
_GSV_A1 = FakePort(
    "/dev/ttyUSB1", 0x0403, 0x6010, "AAA", "1-11.1:1.1", "GSV-3USB"
)
_GSV_B0 = FakePort(
    "/dev/ttyUSB4", 0x0403, 0x6010, "BBB", "3-2.4:1.0", "GSV-3USB"
)
_GSV_B1 = FakePort(
    "/dev/ttyUSB5", 0x0403, 0x6010, "BBB", "3-2.4:1.1", "GSV-3USB"
)
_STM = FakePort(
    "/dev/ttyACM1", 0x0483, 0x374B, "STSN", "3-2.3:1.2", "STM32 STLink"
)
_ESP = FakePort(
    "/dev/ttyACM0", 0x303A, 0x1001, "ESPSN", "1-9.2:1.0", "USB JTAG unit"
)

_ALL = [_GSV_A0, _GSV_A1, _GSV_B0, _GSV_B1, _STM, _ESP]


@pytest.fixture
def fake_comports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch comports() to return the fixed device set above."""
    monkeypatch.setattr(
        usb.serial.tools.list_ports, "comports", lambda: list(_ALL)
    )


def test_filter_by_vid_pid(fake_comports: None) -> None:
    """Only ports matching both vid and pid are returned."""
    ports = usb.list_usb_serial_ports(vid=0x0403, pid=0x6010)
    devices = [p.device for p in ports]
    assert devices == [
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
        "/dev/ttyUSB4",
        "/dev/ttyUSB5",
    ], f"Only ports matching both vid and pid may be returned, got {devices}"


def test_filter_by_description(fake_comports: None) -> None:
    """description_contains narrows to matching descriptions."""
    ports = usb.list_usb_serial_ports(pid=0x374B, description_contains="STM32")
    assert [p.device for p in ports] == [
        "/dev/ttyACM1"
    ], f"description_contains must narrow to the matching port, got {ports}"


def test_no_match_returns_empty(fake_comports: None) -> None:
    """A vid/pid with no device yields an empty list."""
    assert (
        usb.list_usb_serial_ports(vid=0xDEAD, pid=0xBEEF) == []
    ), "An unknown vid/pid must yield an empty list, not an error."


def test_group_by_device_uses_serial(fake_comports: None) -> None:
    """Both interfaces of one amplifier group under one serial number."""
    groups = usb.group_by_device(
        usb.list_usb_serial_ports(vid=0x0403, pid=0x6010)
    )
    assert list(groups.keys()) == [
        "AAA",
        "BBB",
    ], f"Ports must group by serial number, got {list(groups)}"
    assert [p.device for p in groups["AAA"]] == [
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
    ], (
        "Both interfaces of one amplifier belong to its serial, got"
        f" {groups['AAA']}"
    )


def test_find_devices_returns_interface_zero_per_device(
    fake_comports: None,
) -> None:
    """find_devices yields one interface-0 port per physical device."""
    found = usb.find_devices(vid=0x0403, pid=0x6010, description_contains="GSV")
    assert [p.device for p in found] == [
        "/dev/ttyUSB0",
        "/dev/ttyUSB4",
    ], f"find_devices must yield one interface-0 port per device, got {found}"


def test_group_by_device_falls_back_to_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ports without a serial number group by location prefix."""
    a0 = FakePort("/dev/ttyUSB0", 0x0403, 0x6010, None, "1-1:1.0", "GSV-3USB")
    a1 = FakePort("/dev/ttyUSB1", 0x0403, 0x6010, None, "1-1:1.1", "GSV-3USB")
    monkeypatch.setattr(
        usb.serial.tools.list_ports, "comports", lambda: [a0, a1]
    )
    groups = usb.group_by_device(usb.list_usb_serial_ports(vid=0x0403))
    assert list(groups.keys()) == [
        "1-1"
    ], f"Serial-less ports must group by location prefix, got {list(groups)}"
    assert (
        len(groups["1-1"]) == 2
    ), f"Both interfaces share the location, got {groups['1-1']}"


def test_group_by_device_empty_serial_falls_back_to_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two adapters both reporting an empty serial stay distinct groups.

    Some CH340/PL2303-class adapters report ``serial_number == ""``. An empty
    string is not ``None``, so keying on it directly would collapse both
    adapters into one group and drop one device; they must fall through to the
    location prefix instead.
    """
    a = FakePort("/dev/ttyUSB0", 0x1A86, 0x7523, "", "1-1:1.0", "USB Serial")
    b = FakePort("/dev/ttyUSB1", 0x1A86, 0x7523, "", "1-2:1.0", "USB Serial")
    monkeypatch.setattr(usb.serial.tools.list_ports, "comports", lambda: [a, b])
    groups = usb.group_by_device(usb.list_usb_serial_ports(vid=0x1A86))
    assert list(groups.keys()) == [
        "1-1",
        "1-2",
    ], f"Two empty serials must stay two groups, got {list(groups)}"
    assert [p.device for p in groups["1-1"]] == [
        "/dev/ttyUSB0"
    ], f"Each adapter keeps its own port, got {groups['1-1']}"
    assert [p.device for p in groups["1-2"]] == [
        "/dev/ttyUSB1"
    ], f"Each adapter keeps its own port, got {groups['1-2']}"
    # find_devices must therefore surface both adapters, not just one.
    found = usb.find_devices(vid=0x1A86)
    assert [p.device for p in found] == [
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
    ], f"Both adapters must be discoverable, got {found}"


def test_group_by_device_without_serial_or_location_keys_on_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ports reporting neither a serial nor a location group per device node.

    Some adapters expose no ``location`` either. With both identifiers
    missing nothing ties two interfaces of one device together, so the
    last fallback keys on the device node: each port becomes its own
    group, which keeps every one of them reachable instead of collapsing
    them into a single group and dropping the rest.
    """
    a = FakePort("/dev/ttyUSB0", 0x1A86, 0x7523, None, None, "USB Serial")
    b = FakePort("/dev/ttyUSB1", 0x1A86, 0x7523, "", None, "USB Serial")
    monkeypatch.setattr(usb.serial.tools.list_ports, "comports", lambda: [a, b])

    groups = usb.group_by_device(usb.list_usb_serial_ports(vid=0x1A86))

    assert list(groups.keys()) == [
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
    ], (
        "With neither identifier each port must key on its own node, got"
        f" {list(groups)}"
    )
    assert [p.device for p in groups["/dev/ttyUSB0"]] == [
        "/dev/ttyUSB0"
    ], f"Each group must hold only its own port, got {groups['/dev/ttyUSB0']}"
    assert [p.device for p in groups["/dev/ttyUSB1"]] == [
        "/dev/ttyUSB1"
    ], f"Each group must hold only its own port, got {groups['/dev/ttyUSB1']}"
    found = usb.find_devices(vid=0x1A86)
    assert [p.device for p in found] == [
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
    ], (
        "Both adapters must be discoverable without either identifier, got"
        f" {found}"
    )
