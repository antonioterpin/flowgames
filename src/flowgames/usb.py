"""USB-serial device discovery shared across hardware subsystems.

Hardware drivers used to identify their serial port by matching a substring
of the port *description* (e.g. ``"GSV" in desc``) and then taking
``ports[0]``. That is fragile: a single physical device can expose several
serial interfaces (FTDI FT2232 amplifiers expose two), so the count does not
match the number of physical devices, and the wrong interface can be picked.

This module matches on the stable USB ``(vid, pid)`` identifier and groups
the resulting ports by physical device (``serial_number``), so each subsystem
can resolve exactly the device(s) it owns without side effects.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import serial.tools.list_ports


@dataclass(frozen=True)
class UsbSerialPort:
    """A single USB-serial port and its identifying metadata."""

    device: str
    vid: int | None
    pid: int | None
    serial_number: str | None
    location: str | None
    description: str | None


def list_usb_serial_ports(
    vid: int | None = None,
    pid: int | None = None,
    description_contains: str | None = None,
) -> list[UsbSerialPort]:
    """List USB-serial ports matching the given filters.

    Has no side effects: it only enumerates ports, never opening them or
    writing to any device. Ports are returned sorted by device name so the
    ordering is stable across calls.

    Args:
        vid: USB vendor id to match, or None to accept any.
        pid: USB product id to match, or None to accept any.
        description_contains: Substring that must appear in the port
            description, or None to accept any.

    Returns:
        Matching ports, sorted by device name.
    """
    matches: list[UsbSerialPort] = []
    for port in sorted(serial.tools.list_ports.comports()):
        if vid is not None and port.vid != vid:
            continue
        if pid is not None and port.pid != pid:
            continue
        description = port.description or ""
        if (
            description_contains is not None
            and description_contains not in description
        ):
            continue
        matches.append(
            UsbSerialPort(
                device=port.device,
                vid=port.vid,
                pid=port.pid,
                serial_number=port.serial_number,
                location=port.location,
                description=port.description,
            )
        )
    return matches


def group_by_device(
    ports: list[UsbSerialPort],
) -> OrderedDict[str, list[UsbSerialPort]]:
    """Group ports by physical device.

    Ports of the same multi-interface device share a ``serial_number``; when
    that is missing or empty (some CH340/PL2303-class adapters report ``""``)
    we fall back to the USB location prefix (the path without the trailing
    ``:1.x`` interface segment) so the two interfaces of one device still group
    together -- and, crucially, two adapters both reporting ``""`` do not
    collapse into a single group. Insertion order follows the sorted ports, and
    each group keeps its ports sorted, so ``group[key][0]`` is the lowest
    interface (interface 0) of that device.

    Args:
        ports: Ports to group, typically from :func:`list_usb_serial_ports`.

    Returns:
        Mapping of device key to that device's ports.
    """
    groups: OrderedDict[str, list[UsbSerialPort]] = OrderedDict()
    for port in ports:
        if port.serial_number:
            key = port.serial_number
        elif port.location is not None:
            key = port.location.split(":")[0]
        else:
            key = port.device
        groups.setdefault(key, []).append(port)
    return groups


def find_devices(
    vid: int | None = None,
    pid: int | None = None,
    description_contains: str | None = None,
) -> list[UsbSerialPort]:
    """Resolve one serial port per physical device matching the filters.

    Combines :func:`list_usb_serial_ports` and :func:`group_by_device` and
    returns interface 0 of each physical device. This is the right default for
    a caller that wants "one entry per device I have plugged in" rather than
    one entry per serial interface.

    Args:
        vid: USB vendor id to match, or None to accept any.
        pid: USB product id to match, or None to accept any.
        description_contains: Substring that must appear in the port
            description, or None to accept any.

    Returns:
        Interface-0 port of each matching physical device.
    """
    groups = group_by_device(
        list_usb_serial_ports(
            vid=vid, pid=pid, description_contains=description_contains
        )
    )
    return [device_ports[0] for device_ports in groups.values()]
