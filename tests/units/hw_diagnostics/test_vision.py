"""Tests for the vision hardware diagnostic's boundaries."""

import argparse
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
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
        "  preprocess: [{name: background_suppression, threshold: 5.0}]\n"
    )
    expected_processed = frame - 5
    create_app = vision.create_preview_app
    clients = []

    def capture_app(state):
        app = create_app(state)
        clients.append(app.test_client())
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

    assert camera.started, "Start the live camera before grabbing"
    assert camera.closed == 1, "Close the live camera on a grab error"
    (client,) = clients
    stats = client.get("/stats.json").get_json()
    assert (
        stats["frames"] == stats["dropped_frames"] == 1
    ), "Recover after a missing grab"
    for name, expected in (
        ("rectified", frame),
        ("processed", expected_processed),
    ):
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


@pytest.mark.parametrize(
    ("argv", "mode", "store_viz"),
    [
        ([], "grab", 0),
        (["--store-viz", "10"], "grab", 10),
        (["--flow"], "flow", 0),
        (["--preview", "--estimator-config", "estimator.yaml"], "preview", 0),
        (["--stop"], "stop", 0),
        (["--seeding", "--store-viz"], "seeding", 30),
        (["--seeding", "--pairs", "2", "--store-viz"], "seeding", 2),
        (["--seeding", "--store-viz", "1"], "seeding", 1),
    ],
)
def test_diagnostic_dispatch(monkeypatch, argv, mode, store_viz):
    """Check dispatch and visualization counts for each diagnostic mode.

    Args:
        monkeypatch: Fixture used to replace CLI and hardware entry points.
        argv: Command-line options for the selected mode.
        mode: Expected mode to dispatch.
        store_viz: Expected resolved visualization count.
    """
    monkeypatch.setattr(
        "sys.argv", ["flowgames-vision", *argv, "--detect-port"]
    )
    monkeypatch.setattr(vision, "attach_console", Mock())
    monkeypatch.setattr(vision, "track_current_process", Mock())
    config = {"camera_config": {}}
    monkeypatch.setattr(vision, "load_local_config", Mock(return_value=config))
    monkeypatch.setattr(vision, "detect_laser_port", Mock())
    modes = ("grab", "flow", "preview", "stop", "seeding")
    for name in modes:
        monkeypatch.setattr(vision, f"run_{name}", Mock())

    vision.main()

    for name in modes:
        assert getattr(vision, f"run_{name}").call_count == (
            name == mode
        ), "Dispatch exactly one selected mode."
    vision.detect_laser_port.assert_called_once_with(config)
    if mode in ("grab", "preview", "seeding"):
        args = getattr(vision, f"run_{mode}").call_args.args[1]
        assert args.store_viz == store_viz, "Preserve the visualization option."
    if mode == "seeding":
        expected_pairs = 2 if "--pairs" in argv else 30
        assert args.pairs == expected_pairs, "Preserve the requested count."
        assert args.background_sigma == 8, "Default background sigma changed."
        assert args.peak_window == 5, "Default local maxima window changed."
        assert args.threshold == 10, "Default minimum contrast changed."


def test_seeding_reports_density_and_saves_overlays(
    monkeypatch, grab_camera, tmp_path
):
    """Measure both frames, close the camera, and save highlighted images.

    Args:
        monkeypatch: Fixture used to replace acquisition and reporting.
        grab_camera: Fake camera recording start and close calls.
        tmp_path: Directory for the saved image overlays.
    """
    frame = np.zeros((20, 25), dtype=np.uint8)
    frame[6, 6] = 100
    second = frame.copy()
    second[15, 15] = 100
    monkeypatch.setattr(
        grab_camera, "grab_image", Mock(side_effect=[frame, second])
    )
    monkeypatch.setattr(vision, "SEEDING_STORE_DIR", tmp_path)
    monkeypatch.setattr(vision, "logger", Mock())
    args = argparse.Namespace(
        pairs=1, store_viz=1, background_sigma=8, peak_window=5, threshold=10
    )

    vision.run_seeding({"camera_config": {}}, args)

    assert grab_camera.started, "Start acquisition before measuring."
    assert grab_camera.closed == 1, "Release the camera after capture."
    messages = [call.args[0] for call in vision.logger.info.call_args_list]
    assert any(
        "median 0.003000 particles/pixel, IQR 0.003000-0.003000" in message
        for message in messages
    ), "Average the two frame densities before summarizing pairs."
    images = sorted(tmp_path.glob("*/*.png"))
    assert len(images) == 2, "Save both frames."
    overlay = cv2.imread(str(images[0]))
    np.testing.assert_array_equal(overlay[6, 9], [0, 255, 0])


def test_seeding_closes_camera_on_grab_error(grab_camera):
    """Release hardware even when a frame cannot be captured.

    Args:
        grab_camera: Fake camera that raises on image acquisition.
    """
    with pytest.raises(RuntimeError, match="camera timeout"):
        vision.run_seeding(
            {"camera_config": {}}, argparse.Namespace(pairs=1, store_viz=0)
        )

    assert grab_camera.closed == 1, "Close the camera after a failed grab."


@pytest.mark.parametrize(
    "argv",
    [
        ["--seeding", "--store-viz", "-1"],
        ["--seeding", "--pairs", "0"],
        ["--seeding", "--background-sigma", "0"],
        ["--seeding", "--peak-window", "4"],
        ["--seeding", "--threshold", "-1"],
        ["--store-viz"],
    ],
)
def test_invalid_diagnostic_options(monkeypatch, argv):
    """Reject invalid options before creating the camera.

    Args:
        monkeypatch: Fixture for replacing command-line arguments.
        argv: Invalid command-line options.
    """
    monkeypatch.setattr("sys.argv", ["flowgames-vision", *argv])

    with pytest.raises(SystemExit) as error:
        vision._parse_args()

    assert error.value.code == 2, "Invalid options must report a usage error."


def test_seeding_accepts_custom_detector_parameters(monkeypatch):
    """Preserve explicitly configured detector parameters.

    Args:
        monkeypatch: Fixture for replacing command-line arguments.
    """
    monkeypatch.setattr(
        "sys.argv",
        [
            "flowgames-vision",
            "--seeding",
            "--background-sigma",
            "3",
            "--peak-window",
            "7",
            "--threshold",
            "12",
        ],
    )

    args = vision._parse_args()

    assert args.background_sigma == 3, "Preserve background sigma."
    assert args.peak_window == 7, "Preserve peak window size."
    assert args.threshold == 12, "Preserve minimum contrast."


def test_seeding_discards_incomplete_pair_on_shutdown(monkeypatch, grab_camera):
    """Stop acquisition without waiting for a second frame after shutdown.

    Args:
        monkeypatch: Fixture for replacing the shutdown context and grab.
        grab_camera: Fake camera recording its close call.
    """
    shutdown = _NonStoppingShutdown()
    monkeypatch.setattr(vision.gg, "GracefulShutdown", lambda: shutdown)

    def grab_and_stop():
        """Request shutdown and return the first frame.

        Returns:
            The first grayscale image in the interrupted pair.
        """
        shutdown.stop = True
        return np.zeros((20, 25), dtype=np.uint8)

    grab = Mock(side_effect=grab_and_stop)
    monkeypatch.setattr(grab_camera, "grab_image", grab)

    pairs = vision._capture_seeding_pairs({"camera_config": {}}, 1)

    grab.assert_called_once()
    assert not pairs, "Discard the incomplete pair."
    assert grab_camera.closed == 1, "Close the camera on shutdown."
