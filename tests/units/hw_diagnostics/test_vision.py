"""Tests for the vision hardware diagnostic's boundaries.

The flow visualizations themselves live in ``flowgames.viewer.transforms``
(covered by ``tests/units/viewer/test_transforms.py``); this module only
tests the diagnostic's matplotlib boundary and its laser teardown.
"""

import argparse

import pytest

from flowgames.vision.camera import TriggeredCameraConfig
from tests.hw_diagnostics import vision


class _NonStoppingShutdown:
    """GracefulShutdown stand-in that never asks the loop to stop."""

    stop = False

    def __enter__(self) -> "_NonStoppingShutdown":
        """Enter the fake shutdown context."""
        return self

    def __exit__(self, *args: object) -> None:
        """Leave the fake shutdown context."""


class _FakeCamera:
    """Camera whose grab fails, recording whether it was closed."""

    def __init__(self) -> None:
        """Start out un-started and un-closed."""
        self.started = False
        self.closed = 0

    def start(self) -> None:
        """Arm the laser."""
        self.started = True

    def grab_image(self):
        """Fail the way a pylon grab timeout does."""
        raise RuntimeError("camera timeout")

    def close(self) -> None:
        """Disable the laser and release the camera."""
        self.closed += 1


@pytest.fixture
def grab_camera(monkeypatch: pytest.MonkeyPatch) -> _FakeCamera:
    """Run ``run_grab`` against a fake camera and a never-stopping loop."""
    camera = _FakeCamera()
    monkeypatch.setattr(vision, "OptolutionCamera", lambda config: camera)
    monkeypatch.setattr(
        vision,
        "get_camera_config_from_dict",
        lambda config: TriggeredCameraConfig(),
    )
    monkeypatch.setattr(vision.gg, "GracefulShutdown", _NonStoppingShutdown)
    return camera


def test_matplotlib_guard_preserves_missing_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plotting reports how to install the unavailable optional dependency."""
    monkeypatch.setattr(vision, "plt", None)

    with pytest.raises(RuntimeError, match="install the 'dev' extra"):
        vision._require_matplotlib()


def test_grab_disables_the_laser_when_the_loop_raises(
    grab_camera: _FakeCamera,
) -> None:
    """A failing grab still closes the camera, which disarms the laser.

    ``grab_image`` raises on a pylon timeout (and when the camera stops
    grabbing), so a grab mode that only closed after the loop would walk
    away with the laser armed.
    """
    with pytest.raises(RuntimeError, match="camera timeout"):
        vision.run_grab({"camera_config": {}}, argparse.Namespace(store_viz=0))

    assert grab_camera.started, "the diagnostic must arm the laser first"
    assert grab_camera.closed == 1, "the laser must be disarmed exactly once"


@pytest.mark.parametrize(
    "dimensions",
    [
        {},
        {"rectified_width": 51, "rectified_height": 43},
    ],
)
def test_publisher_inputs_follow_rectified_dimensions(
    dimensions: dict[str, int],
) -> None:
    """Keep seeding inputs on the returned grid with legacy size fallback."""
    config = vision._build_publisher_config(
        {
            "camera_config": {
                "image_width": 80,
                "image_height": 60,
                **dimensions,
            }
        }
    )
    expected = (51, 43) if dimensions.get("rectified_width") else (80, 60)
    assert (
        config["seeding_input_width"],
        config["seeding_input_height"],
    ) == expected, "Seeding inputs must use the returned image dimensions."
