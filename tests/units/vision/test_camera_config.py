"""Camera config dispatch by camera model.

The base ``CameraConfig`` stays laser-free; only laser-triggered cameras use a
``TriggeredCameraConfig``. ``get_camera_config_from_dict`` picks the right one
by ``camera_model`` (mirroring ``get_actuator_config_from_dict``). What a
driver then does with those laser settings is covered by
``hw/test_optolution.py``.
"""

from __future__ import annotations

from dataclasses import fields
from unittest.mock import MagicMock

import goggles as gg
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
    assert (
        "laser_port" not in base
    ), "The base camera config must not declare laser settings."
    assert {
        "laser_port",
        "detect_laser_port",
        "laser_freq",
    } <= triggered, f"The triggered config is missing laser fields: {triggered}"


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


def test_unknown_camera_config_key_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo'd key in the camera_config block is named, not silently lost.

    ``PrettyConfig.from_config`` drops unknown keys, so e.g. ``image_widht``
    would leave the default width in force on the bench.
    """
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    cfg = get_camera_config_from_dict(
        {
            "camera_model": "optolution",
            "image_widht": 1156,  # deliberate typo
        }
    )
    assert isinstance(
        cfg, TriggeredCameraConfig
    ), "The known keys must still be read."
    assert (
        log.warning.called
    ), "A dropped unknown key must be warned about, not silently lost."
    assert "image_widht" in log.warning.call_args[0][0], (
        "The warning must name the dropped key, got"
        f" {log.warning.call_args[0][0]}"
    )


def test_known_camera_config_keys_are_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A camera_config block using only declared fields raises no warning."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    get_camera_config_from_dict(
        {
            "camera_model": "optolution",
            "image_width": 1156,
            "image_height": 904,
            "laser_port": "/dev/ttyUSB7",
            "triggered_mode": True,
        }
    )
    assert (
        not log.warning.called
    ), f"Declared fields are expected here, got {log.warning.call_args_list}"
