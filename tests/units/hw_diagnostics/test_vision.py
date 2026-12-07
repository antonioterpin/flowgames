"""Tests for the vision hardware diagnostic's boundaries."""

import argparse
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from flask import Flask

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


def test_preview_compares_rectified_and_preprocessed_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Publish and save both stages, then close the camera on a grab error."""
    frame = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    camera = _FakeCamera()
    monkeypatch.setattr(vision, "OptolutionCamera", lambda config: camera)
    monkeypatch.setattr(
        camera,
        "grab_image",
        Mock(side_effect=[None, frame, RuntimeError("camera timeout")]),
    )
    estimator = tmp_path / "estimator.yaml"
    estimator.write_text(
        "config:\n"
        "  preprocess:\n"
        "    - name: background_suppression\n"
        "      threshold: 5.0\n"
    )
    expected_processed = frame - 5
    apps: list[Flask] = []
    create_app = vision.create_preview_app

    def capture_app(state: vision.PreviewState) -> Flask:
        app = create_app(state)
        apps.append(app)
        return app

    monkeypatch.setattr(vision, "create_preview_app", capture_app)
    args = argparse.Namespace(
        estimator_config=estimator,
        output_dir=tmp_path,
        reference=None,
        display_gain=2.0,
        host="127.0.0.1",
        port=0,
    )
    config = {
        "camera_config": {
            "image_height": 4,
            "image_width": 6,
            "rectified_height": 2,
            "rectified_width": 3,
            "homography": np.eye(3).tolist(),
        }
    }
    with pytest.raises(RuntimeError, match="camera timeout"):
        vision.run_preview(config, args)

    assert camera.started, "Preview must start the camera before grabbing."
    assert camera.closed == 1, "Preview must close the camera on a grab error."
    client = apps[0].test_client()
    assert (
        b"Rectified camera image" in client.get("/").data
    ), "The page must label the rectified image."
    stats = client.get("/stats.json").get_json()
    assert (
        stats["frames"] == stats["dropped_frames"] == 1
    ), "A missing grab must be counted without discarding the next frame."
    for name, expected in {
        "rectified": frame,
        "processed": expected_processed,
    }.items():
        png = client.get(f"/{name}.png").data
        pixels = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), 0)
        np.testing.assert_array_equal(pixels, expected * 2)

    snapshot = client.post("/snapshot")
    assert snapshot.status_code == 200, "The preview must save snapshots."
    prefix = snapshot.get_data(as_text=True)
    np.testing.assert_array_equal(
        cv2.imread(f"{prefix}_rectified.png", 0), frame
    )
    processed = np.load(f"{prefix}_preprocessed.npy")
    assert processed.dtype == np.float32, "Keep processing precision."
    np.testing.assert_array_equal(processed, expected_processed)
