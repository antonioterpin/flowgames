"""Tests for the Optolution camera's laser handling.

``OptolutionCamera`` owns the laser that fires in step with acquisition,
so it -- not the config -- decides whether a laser exists at all: only a
triggered camera builds one, and ``detect_laser_port`` resolves the port
at build time instead of trusting the configured value.

The driver is imported through ``importorskip`` because it pulls in the
vendor acquisition SDK, which is absent on machines without the camera.
The laser itself is faked, so nothing here touches a device.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from flowgames.vision.camera import TriggeredCameraConfig

optolution = pytest.importorskip("flowgames.vision.hw.optolution")


def _triggered_cfg(**overrides: object) -> TriggeredCameraConfig:
    """A valid TriggeredCameraConfig with the given overrides."""
    return TriggeredCameraConfig.from_config(
        {"camera_model": "optolution", **overrides}
    )


def test_build_laser_none_when_not_triggered() -> None:
    """Free-run (non-triggered) acquisition creates no laser at all."""
    cfg = _triggered_cfg(triggered_mode=False)
    assert (
        optolution.OptolutionCamera._build_laser(cfg) is None
    ), "Free-run acquisition must build no laser at all."


def test_build_laser_created_in_triggered_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triggered camera builds its laser from the config."""
    built: list[tuple] = []

    class FakeLaser:
        def __init__(self, port: str, name: str, baud: int) -> None:
            built.append((port, name, baud))

    monkeypatch.setattr(optolution, "Laser", FakeLaser)
    cfg = _triggered_cfg(
        triggered_mode=True,
        laser_port="/dev/ttyUSB7",
        laser_name="L",
        laser_baud_rate=9600,
    )
    assert (
        optolution.OptolutionCamera._build_laser(cfg) is not None
    ), "A triggered camera must build its laser."
    assert built == [
        ("/dev/ttyUSB7", "L", 9600)
    ], f"The laser must be built from the config, got {built}"


def test_build_laser_uses_detected_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_laser_port resolves the port via Laser.detect_port()."""
    used: list[str] = []

    class FakeLaser:
        def __init__(self, port: str, *_: object) -> None:
            used.append(port)

        @classmethod
        def detect_port(cls) -> list[str]:
            return ["/dev/ttyUSBX"]

    monkeypatch.setattr(optolution, "Laser", FakeLaser)
    optolution.OptolutionCamera._build_laser(
        _triggered_cfg(
            triggered_mode=True, detect_laser_port=True, laser_port="/dev/wrong"
        )
    )
    assert used == [
        "/dev/ttyUSBX"
    ], f"detect_laser_port must resolve the port, got {used}"


def test_build_laser_raises_when_none_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_laser_port with no laser present raises."""

    class FakeLaser:
        def __init__(self, *_: object) -> None: ...

        @classmethod
        def detect_port(cls) -> list[str]:
            return []

    monkeypatch.setattr(optolution, "Laser", FakeLaser)
    with pytest.raises(RuntimeError, match="no laser was detected"):
        optolution.OptolutionCamera._build_laser(
            _triggered_cfg(triggered_mode=True, detect_laser_port=True)
        )


def test_set_pixel_format_logs_available_values_after_sdk_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected format reports both the error and available alternatives."""

    class FakeGenicamError(Exception):
        """Stand-in for the vendor SDK exception."""

    class FakePixelFormat:
        """Pixel-format node that rejects writes and lists one alternative."""

        def SetValue(self, _value: str) -> None:  # noqa: N802
            raise FakeGenicamError("unsupported")

        def GetAvailableValues(self) -> list[str]:  # noqa: N802
            return ["Mono8"]

    logger = MagicMock()
    camera = object.__new__(optolution.OptolutionCamera)
    camera.camera = SimpleNamespace(PixelFormat=FakePixelFormat())
    monkeypatch.setattr(optolution, "summary_logger", logger)
    monkeypatch.setattr(
        optolution,
        "genicam",
        SimpleNamespace(GenericException=FakeGenicamError),
    )

    camera.set_pixel_format("RGB8")

    assert logger.error.call_args_list[-1].args[0] == (
        "Available pixel formats: ['Mono8']"
    ), "The recovery log must name the formats accepted by the camera."
