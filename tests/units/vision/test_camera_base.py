"""Tests for the Camera base module."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import flowgames.vision.camera as camera_module
from flowgames.vision.camera import (
    Camera,
    CameraConfig,
    get_camera,
)
from tests.support.null_logger import NullLogger


class FakeCameraSim(Camera):
    """Minimal ``Camera`` subclass standing in for CameraSim in factory tests.

    Distinct from the duck-typed ``FakeHwCamera`` in test_image_publisher:
    this one implements the ``Camera`` abstract interface so ``get_camera``
    can construct it.
    """

    hw = False

    def __init__(self, _: CameraConfig) -> None:
        """Initializes the fake camera."""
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


class LoggingCamera(Camera):
    """Concrete camera that exercises the base logger initialization."""

    def grab_image(self) -> None:
        """Return no frame for this logger-only test double."""
        return None

    def _width(self) -> int:
        return 1

    def _height(self) -> int:
        return 1

    def close(self) -> None:
        """No hardware needs closing."""

    def _set_loggers(self) -> None:
        """Record that subclass logger propagation ran."""
        self.subclass_loggers_set = True


@pytest.fixture
def sim_camera_factory(
    monkeypatch: pytest.MonkeyPatch, null_logger: NullLogger
) -> None:
    """Route ``get_camera`` to ``FakeCameraSim``.

    Selects the sim path, resets the module's camera singleton, and
    silences the module logger so the factory can run without hardware.
    """
    monkeypatch.setattr(
        "flowgames.vision.camera.RUN_ON_HARDWARE",
        False,
        raising=False,
    )
    monkeypatch.setattr(camera_module._camera_state, "instance", None)
    monkeypatch.setattr(
        "flowgames.vision.sim.synthpix.CameraSim",
        FakeCameraSim,
    )
    monkeypatch.setattr(
        camera_module, "get_loggers", lambda: (null_logger, null_logger)
    )


def test_camera_config_rejects_unsupported_model() -> None:
    """CameraConfig should reject unsupported camera models."""
    with pytest.raises(ValueError, match="Unsupported camera model"):
        CameraConfig(camera_model="definitely_not_a_camera")


def test_get_camera_returns_singleton(sim_camera_factory: None) -> None:
    """get_camera should return the same instance on multiple calls."""
    cfg = CameraConfig(camera_model="optolution")

    cam1 = get_camera(cfg)
    cam2 = get_camera(cfg)

    assert (
        cam1 is cam2
    ), "get_camera did not return the same instance on multiple calls."


def test_get_camera_uses_sim_camera_class(sim_camera_factory: None) -> None:
    """get_camera should use CameraSim when not running on hardware."""
    cfg = CameraConfig(camera_model="optolution")
    cam = get_camera(cfg)

    assert isinstance(
        cam, FakeCameraSim
    ), "get_camera did not use CameraSim when not running on hardware."


def test_get_camera_uses_registered_hardware_class(
    monkeypatch: pytest.MonkeyPatch, null_logger: NullLogger
) -> None:
    """Hardware mode resolves and constructs the configured camera class."""
    monkeypatch.setattr(camera_module, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(camera_module._camera_state, "instance", None)
    monkeypatch.setattr(
        camera_module, "get_loggers", lambda: (null_logger, null_logger)
    )
    monkeypatch.setitem(
        camera_module.CAMERA_MODELS,
        "optolution",
        ("fake.camera", "FakeHardwareCamera"),
    )
    module = SimpleNamespace(FakeHardwareCamera=FakeCameraSim)
    monkeypatch.setattr(
        camera_module.importlib, "import_module", lambda _name: module
    )

    camera = get_camera(CameraConfig(camera_model="optolution"))

    assert isinstance(camera, FakeCameraSim), (
        "Hardware mode must return the instance built by the registered "
        "camera class."
    )


def test_camera_base_uses_registered_component_loggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Base initialization stores both central loggers on the instance."""
    summary = MagicMock()
    episodic = MagicMock()
    monkeypatch.setattr(
        camera_module, "get_loggers", lambda: (summary, episodic)
    )

    camera = LoggingCamera(CameraConfig())

    assert camera.get_loggers() == (
        summary,
        episodic,
    ), "The camera did not retain the registered component loggers."
    assert camera.subclass_loggers_set is True, "Subclass propagation was lost."
    summary.info.assert_called_once()


def test_camera_base_builds_fallback_logger_when_registry_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone cameras share one fallback for summary and episode logs."""
    fallback = MagicMock()
    get_logger = MagicMock(return_value=fallback)
    monkeypatch.setattr(camera_module, "get_loggers", lambda: (None, None))
    monkeypatch.setattr(camera_module.gg, "get_logger", get_logger)

    camera = LoggingCamera(CameraConfig())

    assert camera.get_loggers() == (
        fallback,
        fallback,
    ), "Fallback logger must serve both scopes until central setup exists."
    get_logger.assert_called_once()
