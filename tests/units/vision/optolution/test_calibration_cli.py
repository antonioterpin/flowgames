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
    camera.roi_constraints = {
        "Width": (4, 96, 4),
        "Height": (4, 96, 4),
        "OffsetX": (0, 92, 4),
        "OffsetY": (0, 92, 4),
    }
    camera.grab_image.return_value = np.zeros((96, 96), dtype=np.uint8)
    monkeypatch.setattr(calibration, "OptolutionCamera", lambda **_: camera)
    monkeypatch.setattr(
        calibration,
        "get_camera_config_from_dict",
        lambda _: TriggeredCameraConfig(
            triggered_mode=False, image_width=None, image_height=None
        ),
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
    assert saved["camera_config"] == {
        "triggered_mode": False
    }, "Capture settings must survive calibration."
    assert (saved["offset_x"], saved["offset_y"]) == (
        16,
        16,
    ), "The ROI must include the interpolation margin."
    assert (saved["image_width"], saved["image_height"]) == (
        64,
        64,
    ), "The aligned ROI must cover the target."
    corners = np.array([[[4, 4], [60, 4], [60, 60], [4, 60]]], np.float32)
    transformed = cv2.perspectiveTransform(
        corners, np.asarray(saved["homography"])
    )
    np.testing.assert_allclose(
        transformed,
        [[[0, 0], [55, 0], [55, 55], [0, 55]]],
        atol=1e-5,
        err_msg="The homography must map ROI-local corners to the output.",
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


def test_extra_crop_preserves_output_scale(
    capture: tuple[Path, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crop output margins while retaining a larger aligned sensor ROI."""
    config, _ = capture
    monkeypatch.setattr(
        sys, "argv", ["flowgames-calibrate", "--crop-x", "4", "--crop-y", "8"]
    )
    calibration.main()
    saved = yaml.safe_load(config.read_text())
    assert (saved["rectified_width"], saved["rectified_height"]) == (
        48,
        40,
    ), "Rectified margins must shrink the output without rescaling it."
    assert (saved["image_width"], saved["image_height"]) == (
        56,
        48,
    ), "Acquisition must retain source pixels needed for interpolation."


def test_calibration_retries_missing_frames(
    capture: tuple[Path, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save a complete capture after an unsuccessful acquisition."""
    config, camera = capture
    frame = camera.grab_image.return_value
    camera.grab_image.side_effect = [None, frame]
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", "--attempts", "2"])
    calibration.main()
    assert camera.grab_image.call_count == 2, "A missing frame must be retried."
    camera.close.assert_called_once()
    assert (
        yaml.safe_load(config.read_text())["rectified_width"] == 56
    ), "A successful retry must save the fitted output dimensions."


@pytest.mark.parametrize("margin", [0, 16])
def test_sensor_roi_preserves_rectified_pixels(margin: int) -> None:
    """An aligned ROI must preserve full-frame perspective rectification."""
    image = np.random.default_rng(1).integers(
        0, 256, (192, 208), dtype=np.uint8
    )
    corners = np.array(
        [[20.3, 10.4], [180.2, 40.1], [150.6, 170.2], [40.1, 150.7]],
        dtype=np.float32,
    )
    transform = calibration.compute_rectification_transform(corners, (160, 160))
    transform = (
        np.array([[1, 0, -margin], [0, 1, -margin], [0, 0, 1]]) @ transform
    )
    size = (160 - 2 * margin, 160 - 2 * margin)
    constraints = {
        "Width": (8, 208, 8),
        "Height": (4, 192, 4),
        "OffsetX": (0, 200, 4),
        "OffsetY": (0, 188, 2),
    }
    x, y, width, height = calibration._sensor_roi(
        transform, size, (208, 192), constraints
    )
    assert (x % 4, y % 2, width % 8, height % 4) == (
        0,
        0,
        0,
        0,
    ), "ROI offsets and dimensions must respect their individual increments."
    assert (
        width * height < image.size
    ), "The hardware ROI must reduce acquired pixels."
    translation = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]])
    actual = calibration.rectify_image(
        image[y : y + height, x : x + width], transform @ translation, size
    )
    expected = calibration.rectify_image(image, transform, size)
    np.testing.assert_allclose(
        actual,
        expected,
        atol=1,
        err_msg="Hardware cropping must retain full-frame samples.",
    )


def test_sensor_roi_respects_sensor_boundaries() -> None:
    """Keep an edge-touching output and reject unavailable source pixels."""
    constraints = {
        "Width": (4, 96, 4),
        "Height": (4, 96, 4),
        "OffsetX": (0, 92, 4),
        "OffsetY": (0, 92, 4),
    }
    assert calibration._sensor_roi(
        np.eye(3), (96, 96), (96, 96), constraints
    ) == (
        0,
        0,
        96,
        96,
    ), "A full-sensor output must keep zero offsets and the full extent."
    with pytest.raises(ValueError, match="outside"):
        calibration._sensor_roi(np.eye(3), (97, 96), (96, 96), constraints)
    constraints["Width"] = (4, 4, 4)
    with pytest.raises(ValueError, match="No aligned"):
        calibration._sensor_roi(np.eye(3), (96, 96), (96, 96), constraints)


def test_apply_local_preserves_other_settings(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Apply fitted geometry without replacing unrelated machine settings."""
    config, _ = capture
    local = tmp_path / "local.yaml"
    local.write_text(
        "# Machine settings\ncamera_optolution:\n  camera_config:\n"
        "    laser_port: /dev/laser\nother: {enabled: true}\n"
    )
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", "--apply-local"])
    calibration.main()
    geometry = yaml.safe_load(config.read_text())
    geometry.pop("camera_config")
    result = yaml.safe_load(local.read_text())
    assert result == {
        "camera_optolution": {
            "camera_config": {"laser_port": "/dev/laser", **geometry}
        },
        "other": {"enabled": True},
    }, "Applying calibration must copy geometry and preserve unrelated values."
    assert (
        "# Machine settings" in local.read_text()
    ), "Existing comments must survive."


@pytest.mark.parametrize("name", ["missing.yaml", "."])
def test_apply_local_requires_existing_overlay(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
) -> None:
    """Require an existing regular overlay file before acquiring frames."""
    _, camera = capture
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(tmp_path / name))
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", "--apply-local"])
    with pytest.raises(SystemExit, match=r"^2$"):
        calibration.main()
    camera.grab_image.assert_not_called()


@pytest.mark.parametrize(
    "flags",
    [
        ["--attempts", "0"],
        ["--crop-x", "-1"],
        ["--crop-x", "28"],
    ],
)
def test_invalid_arguments_preserve_calibration(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
) -> None:
    """Reject invalid limits and margins without replacing calibration."""
    config, _ = capture
    original = config.read_bytes()
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", *flags])
    with pytest.raises(SystemExit, match=r"^2$"):
        calibration.main()
    assert (
        config.read_bytes() == original
    ), "Invalid input must preserve calibration."


def test_calibration_requires_full_sensor_capture(
    capture: tuple[Path, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject cropped capture settings before opening the camera."""
    _, camera = capture
    monkeypatch.setattr(
        calibration,
        "get_camera_config_from_dict",
        lambda _: TriggeredCameraConfig(image_width=80),
    )
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate"])
    with pytest.raises(SystemExit, match=r"^2$"):
        calibration.main()
    camera.grab_image.assert_not_called()


@pytest.mark.parametrize(
    ("transform", "reason"),
    [
        (np.zeros((3, 3)), "Singular"),
        (np.array([[1.0, 0, 0], [0, 1, 0], [1, 0, -10]]), "horizon"),
    ],
)
def test_sensor_roi_rejects_invalid_transform(
    transform: np.ndarray, reason: str
) -> None:
    """Reject transforms with no finite, invertible source coverage."""
    constraints = {
        "Width": (4, 96, 4),
        "Height": (4, 96, 4),
        "OffsetX": (0, 92, 4),
        "OffsetY": (0, 92, 4),
    }
    with pytest.raises(ValueError, match=reason):
        calibration._sensor_roi(transform, (96, 96), (96, 96), constraints)


@pytest.mark.parametrize("contents", ["[]", "camera_optolution: {}"])
def test_apply_local_rejects_invalid_structure(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contents: str,
) -> None:
    """Preserve malformed overlays without acquiring any frames."""
    _, camera = capture
    local = tmp_path / "local.yaml"
    local.write_text(contents)
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", "--apply-local"])
    with pytest.raises(SystemExit, match=r"^2$"):
        calibration.main()
    camera.grab_image.assert_not_called()
    assert (
        local.read_text() == contents
    ), "Invalid overlays must remain unchanged."


def test_apply_local_preserves_file_after_write_failure(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep the original overlay when saving the new geometry fails."""
    local = tmp_path / "local.yaml"
    original = "camera_optolution: {camera_config: {laser_port: keep}}\n"
    local.write_text(original)
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    monkeypatch.setattr(
        calibration.os,
        "replace",
        MagicMock(side_effect=OSError("Write failed")),
    )
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate", "--apply-local"])
    with pytest.raises(SystemExit, match=r"^2$"):
        calibration.main()
    assert (
        local.read_text() == original
    ), "A failed write must preserve machine settings."


@pytest.mark.parametrize("crop_x", [0, 4])
def test_outer_horizontal_corners_widen_output(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    crop_x: int,
) -> None:
    """Extend horizontally across tags while retaining inner vertical bounds."""
    config, _ = capture
    monkeypatch.setattr(
        sys,
        "argv",
        ["flowgames-calibrate", "--outer-x", "--crop-x", str(crop_x)],
    )
    calibration.main()
    saved = yaml.safe_load(config.read_text())
    assert (saved["rectified_width"], saved["rectified_height"]) == (
        80 - 2 * crop_x,
        56,
    ), "Outer corners must widen only the horizontal output."
    x, y = saved["offset_x"], saved["offset_y"]
    corners = np.array(
        [
            [
                [8 - x, 20 - y],
                [88 - x, 20 - y],
                [88 - x, 76 - y],
                [8 - x, 76 - y],
            ]
        ],
        dtype=np.float32,
    )
    actual = cv2.perspectiveTransform(corners, np.asarray(saved["homography"]))
    np.testing.assert_allclose(
        actual,
        [[[-crop_x, 0], [79 - crop_x, 0], [79 - crop_x, 55], [-crop_x, 55]]],
        atol=1e-5,
        err_msg="Rectification must use outer x corners and inner y edges.",
    )


@pytest.mark.parametrize("plot_flag", ["--visualize", "--store-viz"])
@pytest.mark.parametrize("outer_x", [False, True])
def test_base_and_final_crop_outlines(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    plot_flag: str,
    outer_x: bool,
) -> None:
    """Show the base before margins and the final output in every plot."""
    config, _ = capture
    flags = ["--outer-x"] if outer_x else []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flowgames-calibrate",
            plot_flag,
            "--crop-x",
            "4",
            "--crop-y",
            "8",
            *flags,
        ],
    )
    monkeypatch.setattr(calibration.plt, "show", lambda: None)
    calibration.main()
    lines = calibration.plt.gcf().axes[1].lines
    assert len(lines) == 2, "Every plot must show base and crop outlines."
    base, crop = lines
    assert base.get_color() == "lime", "The base must use green."
    assert crop.get_color() == "orange", "The final crop must use orange."
    left, right = (8, 88) if outer_x else (20, 76)
    np.testing.assert_allclose(
        np.column_stack([base.get_xdata(), base.get_ydata()]),
        [[left, 20], [right, 20], [right, 76], [left, 76], [left, 20]],
        err_msg="Base bounds must precede extra crop margins.",
    )
    saved = yaml.safe_load(config.read_text())
    points = np.column_stack([crop.get_xdata(), crop.get_ydata()])
    local = points - [saved["offset_x"], saved["offset_y"]]
    actual = cv2.perspectiveTransform(
        local.astype(np.float32)[None], np.asarray(saved["homography"])
    )
    w, h = saved["rectified_width"], saved["rectified_height"]
    np.testing.assert_allclose(
        actual,
        [[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1], [0, 0]]],
        atol=1e-5,
        err_msg="Crop outline must map to the final output boundary.",
    )


def test_calibration_opens_the_local_camera(
    capture: tuple[Path, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The machine's camera_id in local.yaml picks the camera to calibrate."""
    config, _ = capture
    local = tmp_path / "local.yaml"
    local.write_text(
        "camera_optolution:\n  camera_config:\n    camera_id: '40666719'\n"
    )
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    seen: list[dict] = []

    def parse(camera: dict) -> TriggeredCameraConfig:
        seen.append(camera)
        return TriggeredCameraConfig(
            triggered_mode=False, image_width=None, image_height=None
        )

    monkeypatch.setattr(calibration, "get_camera_config_from_dict", parse)
    monkeypatch.setattr(sys, "argv", ["flowgames-calibrate"])
    monkeypatch.setattr(calibration.plt, "show", MagicMock())

    calibration.main()

    assert (
        seen[0]["camera_id"] == "40666719"
    ), f"The local camera_id must reach the camera, got {seen}"
    assert (
        "camera_id" not in yaml.safe_load(config.read_text())["camera_config"]
    ), "The machine's camera must not be written into the shared config."
