"""Kvaser CAN plumbing shared across hardware subsystems.

Actuators and sensors can share one Kvaser bus (the MyActuator motors, the
KSTX06plus joints and a load cell, for example), so the pieces every CAN
driver needs live here rather than in any one driver: the bitrate names a
YAML config uses, their canlib constants, the frame flags canlib sets, and
Kvaser channel discovery with its diagnosis of a missing adapter.

The discovery functions take the caller's canlib module rather than
importing their own, so each driver resolves channels through the same
handle it opens them with (and which its tests replace with a fake).

``CanBusLock`` keeps operator tools off a channel while a run uses it:
every process on a channel hears the others' frames, so a tool's command
and its reply would reach the run's drivers too.

``ParameterDumpAssembler`` rebuilds the settings dump the joints and the
load cell both send in answer to ``_PARAM_``.
"""

import os
import tempfile
import threading
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Self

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


LOCK_DIR_ENV = "FLOWGAMES_CAN_LOCK_DIR"

CanBusRole = Literal["run", "operator"]

_LOCK_ROLES = ("run", "operator")


class CanBusBusyError(RuntimeError):
    """The CAN bus lock is held by a process this one must not run beside."""


class CanBusLock:
    """Keeps operator tools off a Kvaser channel while a run uses it.

    Every process on a channel hears the others' frames, and a reply does
    not say which process asked, so an operator tool commanding a node
    mid-run disturbs the run's drivers. A run's drivers therefore share
    this lock while they are open, so the joints and the load cell hold it
    together, and an operator tool needs it alone. Whichever comes second
    is refused at once, never kept waiting.

    The lock is the operating system's ``flock`` on one file per channel,
    in ``FLOWGAMES_CAN_LOCK_DIR`` (the temp directory by default). It ends
    with the process holding it, however that process ends, so a crash
    cannot leave a stale lock. Only FlowGames processes on this machine
    take it; the drivers' watchdogs catch every other sender. Linux only.

    Attributes:
        channel: The Kvaser channel index.
        role: ``"run"`` for a run's driver, ``"operator"`` for a tool.
        path: The lock file.
    """

    def __init__(
        self,
        channel: int,
        role: CanBusRole,
        lock_dir: str | Path | None = None,
    ) -> None:
        """Names the lock; nothing is held until :meth:`acquire`.

        Args:
            channel: The Kvaser channel index.
            role: ``"run"`` or ``"operator"``.
            lock_dir: Directory of the lock file. Defaults to
                ``FLOWGAMES_CAN_LOCK_DIR``, else the temp directory.

        Raises:
            ValueError: If the role is unknown or the channel negative.
        """
        if role not in _LOCK_ROLES:
            raise ValueError(f"role must be 'run' or 'operator', got {role!r}.")
        if channel < 0:
            raise ValueError(
                f"channel must be a channel index (0 or more), got {channel}."
            )
        if lock_dir is None:
            lock_dir = os.environ.get(LOCK_DIR_ENV) or tempfile.gettempdir()
        self.channel = channel
        self.role = role
        self.path = Path(lock_dir) / f"flowgames-can-{channel}.lock"
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        """Whether this lock is currently held."""
        return self._fd is not None

    def acquire(self) -> None:
        """Takes the lock, shared for a run and alone for a tool.

        Does nothing if this lock is already held.

        Raises:
            CanBusBusyError: At once, if the lock is held in a way that
                excludes this role; the message says by whom.
        """
        if self._fd is not None:
            return
        import fcntl  # noqa: PLC0415 - Linux only, so not at import time

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = self._open_lock_file()
        mode = fcntl.LOCK_SH if self.role == "run" else fcntl.LOCK_EX
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            message = self._refusal(fd)
            os.close(fd)
            raise CanBusBusyError(message) from None
        self._fd = fd

    def _open_lock_file(self) -> int:
        """Opens the lock file, creating it only when it does not exist.

        The file outlives the process that created it, so on a shared
        machine it often belongs to another user. Linux's
        ``fs.protected_regular`` refuses an ``O_CREAT`` open of another
        user's file in a sticky shared directory such as /tmp, even a
        readable one, so an existing file is opened without ``O_CREAT``.

        Returns:
            A read-only descriptor of the lock file.
        """
        try:
            return os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            pass
        try:
            return os.open(self.path, os.O_RDONLY | os.O_CREAT, 0o666)
        except PermissionError:
            # Another user created it between the two opens.
            return os.open(self.path, os.O_RDONLY)

    def _refusal(self, fd: int) -> str:
        """Says who holds the lock this role was refused.

        Only a tool excludes a run. A tool is excluded by runs or by
        another tool, and since runs share the lock, a shared attempt tells
        the two apart; closing ``fd`` drops it again.

        Args:
            fd: The refused lock file's descriptor.

        Returns:
            The refusal's message.
        """
        import fcntl  # noqa: PLC0415 - Linux only, so not at import time

        channel = self.channel
        if self.role == "run":
            return (
                f"An operator tool is using CAN channel {channel}. Close it"
                " before starting a run."
            )
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return (
                f"Another operator tool is using CAN channel {channel}."
                " Close it first."
            )
        return (
            f"A FlowGames run is using CAN channel {channel}. Stop it before"
            " using an operator tool."
        )

    def release(self) -> None:
        """Gives the lock back; does nothing if it is not held."""
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        os.close(fd)

    def __enter__(self) -> Self:
        """Takes the lock for a ``with`` block.

        Returns:
            This lock.
        """
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Gives the lock back at the end of the ``with`` block."""
        self.release()


# A ``_PARAM_`` dump begins and ends with these, from the joints and the
# load cell alike.
PARAMETERS_BEGIN = b"_P_BEG_"
PARAMETERS_END = b"_P_END"


class ParameterDumpAssembler:
    """Reassembles a ``_PARAM_`` dump from its 8-byte reply frames.

    The KSTX06plus joints and the load cell answer ``_PARAM_`` with the
    same kind of text, ``_P_BEG_``, then one ``key=value`` line per
    setting, each ending in CR LF, then ``_P_END``, sent as consecutive
    frames of up to 8 bytes. Frames before a dump begins are ignored, and a
    new ``_P_BEG_`` restarts the dump.

    The load cell's firmware never resends a frame that lost arbitration,
    so its dump can arrive with frames missing, gluing lines together. A
    line left without ``=`` is skipped rather than raised on: a dump
    missing any of the keys its node always prints is incomplete, and the
    caller asks again.
    """

    def __init__(self) -> None:
        """Starts with no dump in progress."""
        self._text: bytearray | None = None

    def add(self, frame: bytes) -> dict[str, str] | None:
        """Takes the next reply frame.

        Args:
            frame: A received CAN payload from the reply ID.

        Returns:
            The parameters, keys to their text values, once the frame that
            ends the dump arrives; otherwise None.
        """
        frame = bytes(frame)
        if frame.startswith(PARAMETERS_BEGIN):
            self._text = bytearray()
        if self._text is None:
            return None
        self._text += frame
        if not self._text.endswith(PARAMETERS_END):
            return None
        text = bytes(self._text[len(PARAMETERS_BEGIN) : -len(PARAMETERS_END)])
        self._text = None
        lines = text.decode("ascii", errors="replace").split("\r\n")
        return dict(line.split("=", 1) for line in lines if "=" in line)
