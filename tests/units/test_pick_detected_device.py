"""Contract for the shared device-detection policy.

Every caller that asks a driver to locate its device resolves the answer
through ``pick_detected_device``, so an absent device fails the same way in
the experiment launchers and in the dashboard.
"""

from __future__ import annotations

import pytest

from flowgames.utils import pick_detected_device


def test_returns_the_first_detected_device_by_default() -> None:
    """With no index, the driver's first result is selected."""
    assert (
        pick_detected_device(["USB0", "USB1"], device="EPOS2") == "USB0"
    ), "the first detected device must be selected by default"


def test_selects_the_requested_index() -> None:
    """An index picks that slot, so several identical devices are usable."""
    assert (
        pick_detected_device(
            ["/dev/ttyUSB0", "/dev/ttyUSB3"],
            device="GSV torque amplifier",
            index=1,
        )
        == "/dev/ttyUSB3"
    ), "the indexed device must be selected"


def test_empty_detection_raises_and_names_the_device() -> None:
    """Detection that finds nothing must fail loudly, never fall back.

    A silent fallback to a configured default is what let a driver whose
    detection could never succeed look healthy.
    """
    with pytest.raises(RuntimeError, match="Maxon controller"):
        pick_detected_device([], device="Maxon controller")


def test_index_beyond_the_detected_devices_raises() -> None:
    """Asking for a slot the setup does not have is an error, not a wrap."""
    with pytest.raises(RuntimeError, match="only 1"):
        pick_detected_device(["/dev/ttyUSB0"], device="GSV", index=1)
