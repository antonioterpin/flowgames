"""Kvaser CAN plumbing shared across hardware subsystems.

Actuators and sensors can share one Kvaser bus (the MyActuator motors, the
KSTX06plus joints and a load cell, for example), so the pieces every CAN
driver needs live here rather than in any one driver: the bitrate names a
YAML config uses, their canlib constants, and the frame flags canlib sets.
"""

from enum import Enum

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
