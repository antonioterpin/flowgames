"""Kvaser CAN plumbing shared across hardware subsystems.

Actuators and sensors can share one Kvaser bus (the MyActuator motors, the
KSTX06plus joints and a load cell, for example), so the pieces every CAN
driver needs live here rather than in any one driver: the bitrate names a
YAML config uses, their canlib constants, the frame flags canlib sets, and
Kvaser channel discovery with its diagnosis of a missing adapter.

The discovery functions take the caller's canlib module rather than
importing their own, so each driver resolves channels through the same
handle it opens them with (and which its tests replace with a fake).
"""

import threading
from enum import Enum
from pathlib import Path
from typing import Any

import goggles as gg

# canlib imports the Kvaser driver (libcanlib) at import time. Guard it so
# this module (and its tests) work on machines without the driver; only
# to_canlib_bitrate actually needs it.
# NOTE: canlib's dll loader calls ``exit(1)`` (raising SystemExit, *not*
# Exception) when libcanlib is absent, so the guard must catch
# BaseException.
try:
    from canlib import canlib as _canlib
except BaseException:  # pragma: no cover - driver-absent path
    _canlib = None

# canlib's ``MessageFlag.ERROR_FRAME``, carried on ``Frame.flags`` for
# bus-error frames. Callers holding a loaded driver read the live value and
# fall back to this; callers that must stay driver-free use it directly. It
# lives here because this module imports without libcanlib.
ERROR_FRAME_FLAG = 0x20

# canlib's ``MessageFlag.EXT``, set on ``Frame.flags`` for a 29-bit
# (extended) identifier.
EXTENDED_ID_FLAG = 0x0004

# Kvaser channel-capability bit marking a virtual (non-physical) channel. It
# lives in ``ChannelData.channel_cap`` -- NOT ``.channel_flags``, which only
# carries transient state (IS_OPEN, ...) and is 0 for an unopened channel, so
# reading the wrong field silently classifies every channel as physical. Value
# equals canlib ``ChannelCap.VIRTUAL`` (0x10000).
_CHANNEL_CAP_VIRTUAL = 0x00010000

# USB vendor id of Kvaser adapters, and the USB drivers of Kvaser's linuxcan
# stack (the one canlib talks to). The in-kernel socketcan driver
# ("kvaser_usb") CONFLICTS with linuxcan: whichever loads first claims the
# adapter, and when socketcan wins canlib reports zero channels even though
# the hardware is attached -- a silent, maddening failure after any reboot or
# replug. ``diagnose_missing_channels`` turns it into an actionable error.
_KVASER_USB_VENDOR = "0bfd"
_LINUXCAN_USB_DRIVERS = frozenset({"mhydra", "leaf", "usbcanII"})
_KVASER_FIX_HINT = (
    "fix: run `sudo scripts/fix-kvaser-driver.sh` from the flowgames repo "
    "(add --persist so the fix survives reboots)"
)

# Log the no-channel diagnosis once per process: discovery paths (driver
# detect_channel, bus scans) may retry many times and must not spam the same
# error.
_no_channel_diagnosis_logged = threading.Event()


class CanBitrate(str, Enum):
    """Supported CAN bus bitrates for Kvaser interfaces.

    Values match the string identifiers accepted by the actuator config so
    that YAML configuration and Python code share the same vocabulary.
    """

    RATE_1M = "1M"
    RATE_500K = "500K"
    RATE_250K = "250K"
    RATE_125K = "125K"
    RATE_100K = "100K"
    RATE_83K = "83K"
    RATE_62K = "62K"
    RATE_50K = "50K"
    RATE_10K = "10K"


def to_canlib_bitrate(bitrate: CanBitrate) -> int:
    """Resolve a CanBitrate to the corresponding Kvaser canlib integer constant.

    The mapping lives next to the enum so there is a single place to update
    if Kvaser ever adds or renames a rate.

    Args:
        bitrate: The desired CAN bus bitrate.

    Returns:
        canlib integer constant (e.g. ``_canlib.canBITRATE_1M``).

    Raises:
        ImportError: If the canlib package / Kvaser driver is unavailable.
    """
    if _canlib is None:
        raise ImportError(
            "canlib (Kvaser driver) is required to resolve a CAN bitrate "
            "but is not available on this machine."
        )
    return {
        CanBitrate.RATE_1M: _canlib.canBITRATE_1M,
        CanBitrate.RATE_500K: _canlib.canBITRATE_500K,
        CanBitrate.RATE_250K: _canlib.canBITRATE_250K,
        CanBitrate.RATE_125K: _canlib.canBITRATE_125K,
        CanBitrate.RATE_100K: _canlib.canBITRATE_100K,
        CanBitrate.RATE_83K: _canlib.canBITRATE_83K,
        CanBitrate.RATE_62K: _canlib.canBITRATE_62K,
        CanBitrate.RATE_50K: _canlib.canBITRATE_50K,
        CanBitrate.RATE_10K: _canlib.canBITRATE_10K,
    }[bitrate]


def detect_channels(canlib_module: Any) -> list[str]:
    """Detect Kvaser CAN channel indices, physical channels first.

    Virtual / simulated Kvaser channels are returned *after* physical
    ones so a caller that picks the first prefers a real interface.
    When no channel is found but a Kvaser adapter is attached, an ERROR
    log explains why and what to run (see :func:`diagnose_missing_channels`).

    Args:
        canlib_module: The caller's canlib module, or None without one.

    Returns:
        List of channel index strings (e.g., ["0", "1"]).
    """
    try:
        n = canlib_module.getNumberOfChannels()
    except Exception:
        log_missing_channels(canlib_module)
        return []
    if n == 0:
        log_missing_channels(canlib_module)
        return []

    physical: list[str] = []
    virtual: list[str] = []
    for i in range(n):
        try:
            cap = int(canlib_module.ChannelData(i).channel_cap)
            is_virtual = bool(cap & _CHANNEL_CAP_VIRTUAL)
        except Exception:
            is_virtual = False
        (virtual if is_virtual else physical).append(str(i))
    return physical + virtual


def diagnose_missing_channels(
    canlib_module: Any,
    sysfs_usb_root: str = "/sys/bus/usb/devices",
) -> str | None:
    """Explain why canlib sees no channels despite attached hardware.

    Inspects sysfs for Kvaser USB interfaces (vendor id 0bfd) and the
    driver each one is bound to. Returns an actionable message when an
    adapter is present but unusable by canlib -- most commonly because
    the in-kernel socketcan driver (``kvaser_usb``) claimed it before
    Kvaser's linuxcan driver (``mhydra``) could -- and ``None`` when
    there is nothing to explain (no adapter attached, in which case
    "no channels" is simply the truth). Never raises: a diagnosis
    failure must not break discovery.

    Args:
        canlib_module: The caller's canlib module, or None without one.
        sysfs_usb_root: USB sysfs directory (overridable for tests).

    Returns:
        Human-readable problem + fix message, or ``None``.
    """
    if canlib_module is None:
        return (
            "the canlib python package is not installed, so the Kvaser "
            "CAN interface is unusable -- install the project environment "
            "(`uv sync --extra dev`)."
        )
    try:
        root = Path(sysfs_usb_root)
        if not root.is_dir():
            return None
        problems: list[str] = []
        for dev in sorted(root.iterdir()):
            vendor = dev / "idVendor"
            try:
                if not vendor.is_file():
                    continue
                if vendor.read_text().strip().lower() != _KVASER_USB_VENDOR:
                    continue
            except OSError:  # pragma: no cover - sysfs race
                continue
            for iface in sorted(dev.glob(f"{dev.name}:*")):
                driver_link = iface / "driver"
                driver = (
                    driver_link.resolve().name if driver_link.exists() else None
                )
                if driver in _LINUXCAN_USB_DRIVERS:
                    problems.append(
                        f"Kvaser adapter {iface.name} is bound to "
                        f"linuxcan driver '{driver}' yet canlib reports "
                        "no channels -- canlib/linuxcan version skew? "
                        "Reinstall Kvaser linuxcan (DKMS) and canlib."
                    )
                elif driver is None:
                    problems.append(
                        f"Kvaser adapter {iface.name} has no USB driver "
                        "bound (is Kvaser's linuxcan 'mhydra' DKMS "
                        f"module installed and loaded?); {_KVASER_FIX_HINT}"
                    )
                else:
                    problems.append(
                        f"Kvaser adapter {iface.name} was claimed by the "
                        f"in-kernel '{driver}' (socketcan) driver, so "
                        "canlib sees no channels and the CAN bus is "
                        f"unreachable; {_KVASER_FIX_HINT}"
                    )
        return "; ".join(problems) if problems else None
    except Exception:  # pragma: no cover - diagnosis is best-effort
        return None


def log_missing_channels(canlib_module: Any) -> None:
    """ERROR-log the no-channel diagnosis, once per process.

    Only fires when canlib truly reports zero channels: a failure to
    *open* an existing channel (busy, permissions) is a different
    problem and must not surface as a driver-conflict error.

    Args:
        canlib_module: The caller's canlib module, or None without one.
    """
    if _no_channel_diagnosis_logged.is_set():
        return
    if canlib_module is not None:
        try:
            if canlib_module.getNumberOfChannels() > 0:
                return
        except Exception:  # canlib itself broken: diagnose anyway
            pass
    msg = diagnose_missing_channels(canlib_module)
    if msg is None:
        return
    _no_channel_diagnosis_logged.set()
    gg.get_logger("flowgames.can", scope="flowgames.can").error(msg)
