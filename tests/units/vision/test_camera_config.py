"""Camera config dispatch + the laser-triggered camera's laser handling.

The base ``CameraConfig`` stays laser-free; only laser-triggered cameras use a
``TriggeredCameraConfig``. ``get_camera_config_from_dict`` picks the right one
by ``camera_model`` (mirroring ``get_actuator_config_from_dict``). The laser is
created only in triggered mode -- free-run acquisition needs none.
"""

from __future__ import annotations

from dataclasses import fields

import pytest

from flowgames.vision.camera import (
    CameraConfig,
    TriggeredCameraConfig,
    get_camera_config_from_dict,
)


def test_base_config_is_laser_free() -> None:
    """Laser settings live only on the triggered subclass, not the base."""
    base = {f.name for f in fields(CameraConfig)}
    triggered = {f.name for f in fields(TriggeredCameraConfig)}
    assert "laser_port" not in base
    assert {"laser_port", "detect_laser_port", "laser_freq"} <= triggered


def test_dispatch_optolution_yields_triggered_config() -> None:
    """The optolution model parses as a TriggeredCameraConfig with its laser."""
    cfg = get_camera_config_from_dict(
        {
            "camera_model": "optolution",
            "laser_port": "/dev/ttyUSB7",
            "laser_name": "calibration-laser",
            "laser_baud_rate": 19200,
            "laser_freq": 2,
            "laser_ener_percent": 75,
            "laser_interf": 3,
        }
    )
    assert isinstance(
        cfg, TriggeredCameraConfig
    ), "Expected a triggered camera config."
    assert cfg.laser_port == "/dev/ttyUSB7", "Laser port was not preserved."
    assert (
        cfg.laser_name == "calibration-laser"
    ), "Laser name was not preserved."
    assert cfg.laser_baud_rate == 19200, "Laser baud rate was not preserved."
    assert cfg.laser_freq == 2, "Laser frequency was not preserved."
    assert cfg.laser_ener_percent == 75, "Laser energy was not preserved."
    assert cfg.laser_interf == 3, "Laser interface timing was not preserved."


def _triggered_cfg(**overrides: object) -> TriggeredCameraConfig:
    """A valid TriggeredCameraConfig with the given overrides."""
    return TriggeredCameraConfig.from_config(
        {"camera_model": "optolution", **overrides}
    )


def test_build_laser_none_when_not_triggered() -> None:
    """Free-run (non-triggered) acquisition creates no laser at all."""
    optolution = pytest.importorskip("flowgames.vision.hw.optolution")
    cfg = _triggered_cfg(triggered_mode=False)
    assert optolution.OptolutionCamera._build_laser(cfg) is None


def test_build_laser_created_in_triggered_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triggered camera builds its laser from the config."""
    optolution = pytest.importorskip("flowgames.vision.hw.optolution")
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
    assert optolution.OptolutionCamera._build_laser(cfg) is not None
    assert built == [("/dev/ttyUSB7", "L", 9600)]


def test_build_laser_uses_detected_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_laser_port resolves the port via Laser.detect_port()."""
    optolution = pytest.importorskip("flowgames.vision.hw.optolution")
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
    assert used == ["/dev/ttyUSBX"]


def test_build_laser_raises_when_none_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_laser_port with no laser present raises."""
    optolution = pytest.importorskip("flowgames.vision.hw.optolution")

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
