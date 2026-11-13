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

import flowgames.vision.camera as camera_module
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


def test_dispatch_optolution_yields_triggered_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware the optolution model parses with its laser fields."""
    monkeypatch.setattr(camera_module, "RUN_ON_HARDWARE", True)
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
    monkeypatch.setattr(camera_module, "RUN_ON_HARDWARE", True)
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


def test_dispatch_in_simulation_skips_hardware_only_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In simulation the same dict parses as the base config.

    The simulated camera drives no laser or trigger, so the model's
    hardware-only fields ride along unparsed and unvalidated -- a null
    ``laser_port`` must not fail a simulated run -- and they must not be
    warned about as unknown keys either.
    """
    monkeypatch.setattr(camera_module, "RUN_ON_HARDWARE", False)
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)

    cfg = get_camera_config_from_dict(
        {
            "camera_model": "optolution",
            "triggered_mode": True,
            "laser_port": None,
            "laser_name": "LDPS_ETH1",
            "sim_config": {"image_shape": [16, 16]},
        }
    )

    assert (
        type(cfg) is CameraConfig
    ), f"simulation must parse the base config, got {type(cfg).__name__}"
    assert cfg.sim_config == {
        "image_shape": [16, 16]
    }, "the simulated backend's own section must be preserved"
    assert (
        not log.warning.called
    ), "hardware-only fields must not warn as unknown keys in simulation"


def test_rectified_dimensions_require_a_transform() -> None:
    """Reject output dimensions when there is no rectification transform."""
    with pytest.raises(ValueError, match="homography"):
        CameraConfig(rectified_width=80)


def test_calibrated_output_dimensions() -> None:
    """Keep acquisition and rectified dimensions separate in configuration."""
    config = get_camera_config_from_dict(
        {
            "image_width": 80,
            "image_height": 60,
            "rectified_width": 51,
            "rectified_height": 43,
            "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        }
    )
    assert (config.image_width, config.image_height) == (
        80,
        60,
    ), "Rectification must not replace acquisition dimensions."
    assert (config.rectified_width, config.rectified_height) == (
        51,
        43,
    ), "Output dimensions must survive configuration parsing."


def test_legacy_camera_geometry_defaults() -> None:
    """Keep legacy output sizing and distinguish centering from zero offsets."""
    config = get_camera_config_from_dict({})
    assert (
        config.rectified_width is config.rectified_height is None
    ), "Legacy configurations must leave output sizing to the camera."
    assert (
        config.offset_x is config.offset_y is None
    ), "Omitted offsets must request legacy centering."
    config = get_camera_config_from_dict({"offset_x": 0, "offset_y": 0})
    assert (config.offset_x, config.offset_y) == (
        0,
        0,
    ), "Explicit zero offsets must retain the sensor origin."


def test_led_illumination_free_runs_the_camera() -> None:
    """The camera fires the LED itself, so no external line triggers frames."""
    with pytest.raises(ValueError, match="triggered_mode"):
        TriggeredCameraConfig(illumination="led", triggered_mode=True)
    config = TriggeredCameraConfig(illumination="led", triggered_mode=False)
    assert (
        config.illumination == "led"
    ), "A free-running camera must accept LED illumination."
    assert (
        TriggeredCameraConfig().illumination == "laser"
    ), "Existing configurations must keep the laser by default."


def test_unknown_illumination_is_rejected() -> None:
    """Only the laser and the camera-fired LED are supported."""
    with pytest.raises(ValueError, match="illumination"):
        TriggeredCameraConfig(illumination="torch", triggered_mode=False)


def test_led_pulse_must_be_positive() -> None:
    """A zero-length LED pulse would leave every frame dark."""
    with pytest.raises(ValueError, match="led_pulse_us"):
        TriggeredCameraConfig(
            illumination="led", triggered_mode=False, led_pulse_us=0
        )


def test_gain_is_optional_and_numeric() -> None:
    """Unset leaves the camera's gain alone; a value must be a number."""
    assert (
        TriggeredCameraConfig().gain is None
    ), "Existing configurations must not change the camera's gain."
    assert TriggeredCameraConfig(gain=3).gain == 3, "An int gain is valid."
    with pytest.raises(ValueError, match="gain"):
        TriggeredCameraConfig.from_config({"gain": "high"})
