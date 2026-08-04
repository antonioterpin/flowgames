#!/usr/bin/env python3
"""Bench check for FTDI serial-port detection on the rig.

The GSV-3USB torque amplifier and the Maxon EPOS are both FTDI serial
devices sharing the ``/dev/ttyUSB*`` namespace, so a hard-coded index
double-books a port and whichever node opens second fails. Run this after
any change to port detection, and after replugging the rig, to confirm each
device is still identified by USB identity rather than by index.

Exits non-zero when a check fails, so it can gate a bench session.

Usage:
    FLOWGAMES_SIM=false uv run scripts/check_serial_port_detection.py
"""

from __future__ import annotations

import sys
from collections import Counter

from flowgames.usb import group_by_device, list_usb_serial_ports

_PASS = "PASS"
_WARN = "WARN"
_FAIL = "FAIL"


def _report(status: str, message: str) -> None:
    """Print one check result.

    Args:
        status: Either ``PASS`` or ``FAIL``.
        message: Human-readable description of the check.
    """
    print(f"[{status}] {message}")


def _describe_ports() -> list[object]:
    """Print every enumerated serial port with its USB identity.

    Returns:
        The enumerated ports, in the order reported by the system.
    """
    # Only real USB devices carry a vendor id; the motherboard's legacy
    # /dev/ttyS* lines would otherwise bury the interesting ports.
    ports = [p for p in list_usb_serial_ports() if p.vid is not None]
    print(f"\n=== USB serial ports ({len(ports)}) ===")
    for port in ports:
        serial = getattr(port, "serial_number", None)
        shown = "<empty>" if serial == "" else repr(serial)
        vid, pid = port.vid, port.pid
        print(
            f"  {getattr(port, 'device', '?')}  "
            f"{vid:#06x}:{pid:#06x}  "
            f"serial={shown}  "
            f"location={getattr(port, 'location', None)!r}  "
            f"{getattr(port, 'description', '')}"
        )
    return ports


def _location_prefix(port: object) -> str:
    """Return the USB path of a port's physical device.

    Args:
        port: An enumerated serial port.

    Returns:
        The location without the trailing ``:1.x`` interface segment.
    """
    return str(getattr(port, "location", "") or "").split(":")[0]


def _check_serials(ports: list[object]) -> bool:
    """Check that serial numbers can distinguish the attached devices.

    A multi-interface device (the GSV-3USB is one) exposes several ports
    that legitimately share a serial, so a repeated serial is only a fault
    when it spans more than one USB location -- that is two *physical*
    devices claiming one identity, which collapses them into a single
    group and hides one from detection. Blank serials fail the same way.

    Args:
        ports: Enumerated serial ports.

    Returns:
        True when no ambiguous serial was found.
    """
    blank = [
        p
        for p in ports
        if getattr(p, "serial_number", None) is not None
        and not str(p.serial_number).strip()
    ]

    locations_per_serial: dict[str, set[str]] = {}
    for port in ports:
        serial = getattr(port, "serial_number", None)
        if serial and str(serial).strip():
            locations_per_serial.setdefault(str(serial), set()).add(
                _location_prefix(port)
            )
    shared = {
        serial: sorted(locations)
        for serial, locations in locations_per_serial.items()
        if len(locations) > 1
    }

    ok = True
    if blank:
        _report(
            _FAIL,
            f"{len(blank)} port(s) report a blank serial -- detection must "
            "fall back to the USB location prefix for these.",
        )
        ok = False
    else:
        _report(_PASS, "no port reports a blank serial")

    if shared:
        for serial, locations in shared.items():
            _report(
                _FAIL,
                f"serial {serial!r} is claimed by {len(locations)} physical "
                f"devices ({locations}) -- they cannot be told apart, and "
                "one will be hidden from detection.",
            )
        ok = False
    else:
        multi = Counter(
            str(p.serial_number)
            for p in ports
            if getattr(p, "serial_number", None)
            and str(p.serial_number).strip()
        )
        interfaces = sum(1 for c in multi.values() if c > 1)
        note = (
            f" ({interfaces} multi-interface device(s) share a serial across "
            "their own interfaces, which is expected)"
            if interfaces
            else ""
        )
        _report(_PASS, f"no serial is claimed by two physical devices{note}")
    return ok


def _check_grouping(ports: list[object]) -> bool:
    """Check that no two physical devices share a group.

    Args:
        ports: Enumerated serial ports.

    Returns:
        True when every group maps to a single USB location prefix.
    """
    groups = group_by_device(ports)
    ok = True
    for key, grouped in groups.items():
        prefixes = {_location_prefix(p) for p in grouped}
        if len(prefixes) > 1:
            _report(
                _FAIL,
                f"group {key!r} mixes {len(prefixes)} physical devices "
                f"({sorted(prefixes)}) -- one of them is unreachable.",
            )
            ok = False
    if ok:
        _report(_PASS, f"all {len(groups)} device group(s) are unambiguous")
    return ok


def _detect(label: str, detector: object) -> list[str]:
    """Run one device's detection, reporting what it found.

    Args:
        label: Human-readable device name.
        detector: Class exposing a ``detect_port`` classmethod.

    Returns:
        The detected device paths, empty when detection failed.
    """
    try:
        found = list(detector.detect_port())  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - bench tool reports, never raises
        _report(_FAIL, f"{label}: detection raised {type(exc).__name__}: {exc}")
        return []

    if not found:
        _report(_FAIL, f"{label}: no device detected")
    elif len(found) > 1:
        _report(
            _WARN,
            f"{label}: {len(found)} devices detected {found} -- the launcher "
            f"takes detected[0], so it will silently bind {found[0]}. "
            "Unplug the spare, or set `port` explicitly to choose.",
        )
    else:
        _report(_PASS, f"{label}: detected {found[0]}")
    return found


def main() -> int:
    """Run every bench check.

    Returns:
        0 when all checks pass, 1 otherwise.
    """
    from flowgames.actuation.hw.maxon.actuator import ActuatorMaxon
    from flowgames.torque.hw import TorqueSensorGSV

    ports = _describe_ports()
    if not ports:
        _report(_FAIL, "no serial ports enumerated at all -- check cabling")
        return 1

    print("\n=== USB identity checks ===")
    ok = _check_serials(ports)
    ok = _check_grouping(ports) and ok

    print("\n=== Per-device detection ===")
    gsv = _detect("GSV-3USB torque amplifier", TorqueSensorGSV)
    maxon = _detect("Maxon EPOS", ActuatorMaxon)

    print("\n=== Disambiguation ===")
    overlap = set(gsv) & set(maxon)
    if overlap:
        _report(
            _FAIL,
            f"both devices claim {sorted(overlap)} -- this is the "
            "double-booking bug; the node that opens second will fail.",
        )
        ok = False
    elif gsv and maxon:
        _report(_PASS, "the two devices resolve to different ports")
    else:
        _report(
            _FAIL,
            "cannot compare: at least one device was not detected "
            "(is it plugged in and powered?)",
        )
        ok = False

    print("\n" + ("ALL CHECKS PASSED" if ok else "CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
