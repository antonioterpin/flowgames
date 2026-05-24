"""Tests for the Camera base module."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from flowgames.vision.camera import (
    CAMERA_MODELS,
    Camera,
    CameraConfig,
    get_camera,
)


class DummyCamera(Camera):
    """Minimal dummy camera for factory tests."""

    hw = False

    def __init__(self, _: CameraConfig) -> None:
        """Initializes the dummy camera."""
        pass

    def grab_image(self) -> None:
        """Grabs an image."""
        return None

    def _width(self) -> int:
        """Returns the width of the image."""
        return 640

    def _height(self) -> int:
        """Returns the height of the image."""
        return 480

    def close(self) -> None:
        """Closes the camera connection."""
        pass

    def _set_loggers(self) -> None:
        """Refreshes logger references (no-op)."""
        pass

    def stop(self) -> None:
        """Stops the camera (no-op)."""
        pass


def test_camera_config_accepts_supported_models() -> None:
    """CameraConfig should accept supported camera models."""
    for model in CAMERA_MODELS:
        cfg = CameraConfig(camera_model=model)
        assert (
            cfg.camera_model == model
        ), f"CameraConfig rejected supported model: {model}"


def test_camera_config_rejects_unsupported_model() -> None:
    """CameraConfig should reject unsupported camera models."""
    with pytest.raises(ValueError, match="Unsupported camera model"):
        CameraConfig(camera_model="definitely_not_a_camera")


def test_camera_is_abstract() -> None:
    """Camera base class should not be instantiable."""
    with pytest.raises(TypeError):
        _ = Camera()  # type: ignore[abstract]


def test_get_camera_returns_singleton(monkeypatch) -> None:
    """get_camera should return the same instance on multiple calls."""
    monkeypatch.setattr(
        "flowgames.vision.camera.RUN_ON_HARDWARE",
        False,
        raising=False,
    )

    monkeypatch.setattr(
        "flowgames.vision.camera.__camera",
        None,
        raising=False,
    )

    monkeypatch.setattr(
        "flowgames.vision.sim.synthpix.CameraSim",
        DummyCamera,
    )
    monkeypatch.setattr(
        "flowgames.vision.camera.general_logger",
        MagicMock(),
        raising=False,
    )

    cfg = CameraConfig(camera_model="optolution")

    cam1 = get_camera(cfg)
    cam2 = get_camera(cfg)

    assert (
        cam1 is cam2
    ), "get_camera did not return the same instance on multiple calls."


def test_get_camera_returns_camera_instance(monkeypatch) -> None:
    """get_camera should return an instance of Camera."""
    monkeypatch.setattr(
        "flowgames.vision.camera.RUN_ON_HARDWARE",
        False,
        raising=False,
    )

    monkeypatch.setattr(
        "flowgames.vision.camera.__camera",
        None,
        raising=False,
    )

    monkeypatch.setattr(
        "flowgames.vision.sim.synthpix.CameraSim",
        DummyCamera,
    )
    monkeypatch.setattr(
        "flowgames.vision.camera.general_logger",
        MagicMock(),
        raising=False,
    )

    cfg = CameraConfig(camera_model="optolution")
    cam = get_camera(cfg)

    assert isinstance(
        cam, Camera
    ), "get_camera did not return an instance of Camera."


def test_get_camera_uses_sim_camera_class(monkeypatch) -> None:
    """get_camera should use CameraSim when not running on hardware."""
    monkeypatch.setattr(
        "flowgames.vision.camera.RUN_ON_HARDWARE",
        False,
        raising=False,
    )

    monkeypatch.setattr(
        "flowgames.vision.camera.__camera",
        None,
        raising=False,
    )

    monkeypatch.setattr(
        "flowgames.vision.sim.synthpix.CameraSim",
        DummyCamera,
    )
    monkeypatch.setattr(
        "flowgames.vision.camera.general_logger",
        MagicMock(),
        raising=False,
    )

    cfg = CameraConfig(camera_model="optolution")
    cam = get_camera(cfg)

    assert isinstance(
        cam, DummyCamera
    ), "get_camera did not use CameraSim when not running on hardware."
