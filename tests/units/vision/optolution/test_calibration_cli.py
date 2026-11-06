"""Calibration CLI behavior with synthetic captures and no physical devices."""

import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import yaml

from flowgames.vision.camera import TriggeredCameraConfig
from flowgames.vision.optolution.calibration import calibration


@pytest.fixture
def capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, MagicMock]]:
    """Provide a disposable config and a camera returning a synthetic frame."""
    monkeypatch.chdir(tmp_path)
    config = (
        tmp_path / "src/flowgames/vision/optolution/calibration/vision.yaml"
    )
    config.parent.mkdir(parents=True)
    config.write_text("camera_config:\n  triggered_mode: false\n")
    camera = MagicMock()
    camera.grab_image.return_value = np.zeros((96, 96), dtype=np.uint8)
    monkeypatch.setattr(calibration, "OptolutionCamera", lambda **_: camera)
    monkeypatch.setattr(
        calibration,
        "get_camera_config_from_dict",
        lambda _: TriggeredCameraConfig(triggered_mode=False),
    )
    monkeypatch.setattr(calibration, "attach_console", lambda: None)
    monkeypatch.setattr(calibration, "track_current_process", lambda _: None)
    tags = {
        "top-left": [[8, 8], [20, 8], [20, 20], [8, 20]],
        "top-right": [[76, 8], [88, 8], [88, 20], [76, 20]],
        "bottom-left": [[8, 76], [20, 76], [20, 88], [8, 88]],
        "bottom-right": [[76, 76], [88, 76], [88, 88], [76, 88]],
    }
    monkeypatch.setattr(
        calibration,
        "detect_apriltags",
        lambda _: {key: np.asarray(value) for key, value in tags.items()},
    )
    yield config, camera
    calibration.plt.close("all")


def test_help_does_not_start_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Help exits before opening a camera, attaching logs, or writing files."""
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", "--help"])
    camera = MagicMock()
    attach = MagicMock()
    load = MagicMock()
    monkeypatch.setattr(calibration, "OptolutionCamera", camera)
    monkeypatch.setattr(calibration, "attach_console", attach)
    monkeypatch.setattr(calibration.gg, "load_configuration", load)

    with pytest.raises(SystemExit, match=r"^0$"):
        calibration.main()

    camera.assert_not_called()
    attach.assert_not_called()
    load.assert_not_called()


@pytest.mark.parametrize("flags", [[], ["--store-viz"], ["--visualize"]])
def test_calibration_saves_geometry_and_optional_plot(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
) -> None:
    """A capture saves crop geometry and honors visualization flags."""
    config, camera = capture
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", *flags])
    show = MagicMock()
    monkeypatch.setattr(calibration.plt, "show", show)

    calibration.main()

    camera.grab_image.assert_called_once()
    camera.close.assert_called_once()
    saved = yaml.safe_load(config.read_text())
    expected_config = {"triggered_mode": False}
    assert saved["camera_config"] == expected_config, "Capture config changed."
    assert (saved["offset_x"], saved["offset_y"]) == (
        20,
        20,
    ), "The crop must start at the inner target corners."
    assert (saved["image_width"], saved["image_height"]) == (
        56,
        56,
    ), "The crop must cover the target's inner rectangle."
    corners = np.array([[[0, 0], [56, 0], [56, 56], [0, 56]]], np.float32)
    transformed = cv2.perspectiveTransform(
        corners, np.asarray(saved["homography"])
    )
    np.testing.assert_allclose(
        transformed,
        [[[0, 0], [55, 0], [55, 55], [0, 55]]],
        atol=1e-5,
        err_msg="Saved homography must map the cropped target to the output.",
    )
    plots = list(Path("results/calibration").glob("success_*.png"))
    assert bool(plots) == ("--store-viz" in flags), "Plot storage flag ignored."
    assert show.called == ("--visualize" in flags), "Display flag ignored."


def test_missing_target_leaves_calibration_unchanged(
    capture: tuple[Path, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unusable capture fails after closing the camera without saving."""
    config, camera = capture
    original = config.read_bytes()
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate"])
    monkeypatch.setattr(
        calibration,
        "detect_apriltags",
        MagicMock(side_effect=ValueError("Calibration target missing")),
    )

    with pytest.raises(SystemExit, match=r"^1$"):
        calibration.main()

    camera.close.assert_called_once()
    assert config.read_bytes() == original, "Failed calibration changed YAML."
