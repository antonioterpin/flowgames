"""Calibrate the camera by detecting AprilTags and rectifying the image."""

import argparse
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import goggles as gg
import matplotlib.pyplot as plt
import numpy as np
import yaml
from numpy.typing import NDArray
from pupil_apriltags import Detector
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from flowgames.local_config import local_config_path, overlay_section
from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from flowgames.vision.camera import (
    TriggeredCameraConfig,
    get_camera_config_from_dict,
)
from flowgames.vision.optolution.hw.camera import OptolutionCamera
from flowgames.vision.utils import rectify_image, round_up_to_multiple

logger = gg.get_logger(
    "flowgames.vision.optolution.hw",
    scope="flowgames.vision.optolution.hw",
    with_metrics=True,
)


class _AprilTagDetection(Protocol):
    """Fields populated on detections returned by ``Detector.detect``."""

    center: NDArray[np.float64]
    corners: NDArray[np.float64]


@dataclass
class _TagGeometry:
    """Tag coordinates in the original capture."""

    center: NDArray[np.float64]
    corners: NDArray[np.float64]


def _detect_with_white_margin(
    gray: NDArray[np.uint8], results: list[_AprilTagDetection]
) -> list[_AprilTagDetection]:
    """Recover narrow-border tags without changing their source coordinates."""
    recovered = list(results)
    detector = Detector(families="tag36h11", quad_decimate=1.0)
    for low, gap in ((20, 5), (20, 7), (10, 5), (10, 7)):
        edges = cv2.Canny(gray, low, low * 3)
        closed = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, np.ones((gap, gap), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 100 < area < gray.size * 0.1:
                continue
            quad = cv2.approxPolyDP(
                contour, 0.025 * cv2.arcLength(contour, True), True
            )
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            x, y, width, height = cv2.boundingRect(quad)
            if not 0.5 < width / height < 2 or area < width * height * 0.6:
                continue
            crop = gray[y : y + height, x : x + width].copy()
            mask = np.zeros_like(crop)
            cv2.fillConvexPoly(mask, quad.reshape(4, 2) - [x, y], 255)
            mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
            crop = cv2.normalize(crop, crop, 0, 255, cv2.NORM_MINMAX)
            crop[mask == 0] = 255
            padding = max(10, round(max(width, height) * 0.25))
            padded = cv2.copyMakeBorder(
                crop,
                padding,
                padding,
                padding,
                padding,
                cv2.BORDER_CONSTANT,
                value=255,
            )
            detections = cast(
                list[_AprilTagDetection],
                detector.detect(np.ascontiguousarray(padded, dtype=np.uint8)),
            )
            for detection in detections:
                shift = np.array([x - padding, y - padding])
                tag = _TagGeometry(
                    center=detection.center + shift,
                    corners=detection.corners + shift,
                )
                size = np.linalg.norm(tag.corners[1] - tag.corners[0])
                if any(
                    np.linalg.norm(tag.center - previous.center) < size * 0.25
                    for previous in recovered
                ):
                    continue
                recovered.append(tag)
    return recovered


def get_extreme_point(points: np.ndarray, position: str) -> tuple:
    """Get the extreme coordinates of the corners of an April tag.

    Args:
        points (np.ndarray): The corners of the April tag.
        position (str): The position of the April tag.

    Returns:
        tuple: The extreme point of the April tag.
    """
    assert points.ndim == 2, "Points must be a 2D array."
    assert points.shape[1] == 2, "Points must be 2D coordinates (x, y)."
    assert points.shape[0] == 4, "Points must specify exactly 4 corners."

    sorted_points = points[
        np.argsort(points[:, 0])
    ]  # Sort by x-coordinate (ascending)

    # Select leftmost or rightmost two points
    if position in ["top-left", "bottom-left"]:
        candidates = sorted_points[-2:]  # Take two largest x values
    elif position in ["top-right", "bottom-right"]:
        candidates = sorted_points[:2]  # Take two smallest x values
    else:
        raise ValueError(
            "Valid positions are: 'top-left', 'top-right', 'bottom-left',"
            " 'bottom-right'."
        )

    # Determine whether to pick the point with the lowest or highest y
    if position.startswith("top"):
        return tuple(
            min(candidates, key=lambda p: p[1])
        )  # Pick the point with the smallest y
    else:
        return tuple(
            max(candidates, key=lambda p: p[1])
        )  # Pick the point with the largest y


def detect_apriltags(image: np.ndarray) -> dict:
    """Detect AprilTags and classify them based on position.

    Args:
        image (np.ndarray): The image to detect AprilTags in.

    Returns:
        dict: A dictionary containing the corners of the detected AprilTags.
    """
    # Convert the image to grayscale
    gray: NDArray[np.uint8] = np.ascontiguousarray(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8
    )
    if gray.ndim != 2:
        raise ValueError("AprilTag detection requires a 2-D grayscale image.")

    # Create an AprilTag detector
    detector = Detector(families="tag36h11")

    # Detect the tags in the image
    # The stub declares one optionally populated Detection, but detect()
    # returns a list whose center and corners fields are always populated.
    results = cast(list[_AprilTagDetection], detector.detect(gray))

    if len(results) < 4:
        results = _detect_with_white_margin(gray, results)

    if len(results) != 4:
        logger.error(f"Detected corners: {results}")
        # Save image for debugging
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        os.makedirs("results/calibration", exist_ok=True)
        filename = f"results/calibration/error{timestamp}.png"
        cv2.imwrite(filename, image)
        logger.error(f"Debug image saved to: {filename}")
        raise ValueError("Could not detect exactly 4 AprilTags.")

    # Compute the centroid of each detected tag
    centroids = np.array([result.center for result in results])

    # Calculate the overall centroid of the four detected tags
    global_centroid = centroids.mean(axis=0)

    # Classify each detected tag relative to the global centroid
    corner_map = {}
    for result in results:
        centroid = result.center
        if (
            centroid[0] < global_centroid[0]
            and centroid[1] < global_centroid[1]
        ):
            corner_map["top-left"] = result.corners
        elif (
            centroid[0] > global_centroid[0]
            and centroid[1] < global_centroid[1]
        ):
            corner_map["top-right"] = result.corners
        elif (
            centroid[0] < global_centroid[0]
            and centroid[1] > global_centroid[1]
        ):
            corner_map["bottom-left"] = result.corners
        elif (
            centroid[0] > global_centroid[0]
            and centroid[1] > global_centroid[1]
        ):
            corner_map["bottom-right"] = result.corners

    if len(corner_map) != 4:
        raise ValueError(
            "Classification failed, likely due to incorrect tag positions."
        )

    return corner_map


def compute_rectification_transform(
    corners: np.ndarray, output_size: tuple
) -> np.ndarray:
    """Computes the homography to rectify the image.

    Args:
        corners (np.ndarray): The corners of the April tag.
        output_size (tuple): The size of the output image.

    Returns:
        np.ndarray: The homography matrix.
    """
    rectified_corners = np.array(
        [
            [0, 0],  # Top-left
            [output_size[0] - 1, 0],  # Top-right
            [output_size[0] - 1, output_size[1] - 1],  # Bottom-right
            [0, output_size[1] - 1],  # Bottom-left
        ],
        dtype="float32",
    )

    H = cv2.getPerspectiveTransform(corners, rectified_corners)
    return H


def _sensor_roi(
    transform: np.ndarray,
    output_size: tuple[int, int],
    sensor_size: tuple[int, int],
    constraints: dict[str, tuple[int, int, int]],
) -> tuple[int, int, int, int]:
    """Cover inverse-projected pixels with a bilinear interpolation halo."""
    width, height = output_size
    corners = np.array(
        [
            [0, 0, 1],
            [width - 1, 0, 1],
            [width - 1, height - 1, 1],
            [0, height - 1, 1],
        ]
    )
    try:
        projected = corners @ np.linalg.inv(transform).T
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular calibration transform.") from error
    denominator = projected[:, 2]
    if not np.isfinite(projected).all() or not (
        np.all(denominator > 1e-12) or np.all(denominator < -1e-12)
    ):
        raise ValueError("Calibration crosses the perspective horizon.")
    points = projected[:, :2] / denominator[:, None]
    sensor = np.asarray(sensor_size)
    # Allow only floating-point noise outside the physical pixel centers.
    if np.any(points < -1e-6) or np.any(points > sensor - 1 + 1e-6):
        raise ValueError("Rectified output extends outside the sensor.")
    lower = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - 1)
    upper = np.minimum(sensor, np.ceil(points.max(axis=0)).astype(int) + 2)
    offsets, sizes = [], []
    for axis, (size_name, offset_name) in enumerate(
        (("Width", "OffsetX"), ("Height", "OffsetY"))
    ):
        omin, omax, oinc = constraints[offset_name]
        smin, smax, sinc = constraints[size_name]
        # Move the origin back if alignment would exceed the sensor boundary.
        origin = omin + ((min(int(lower[axis]), omax) - omin) // oinc) * oinc
        while origin >= omin:
            required = max(smin, int(upper[axis]) - origin)
            size = smin + ((required - smin + sinc - 1) // sinc) * sinc
            if size <= smax and origin + size <= sensor[axis]:
                break
            origin -= oinc
        else:
            raise ValueError(
                "No aligned camera ROI covers the rectified output."
            )
        offsets.append(origin)
        sizes.append(size)
    return (*offsets, *sizes)


def _capture_calibration_target(
    camera: OptolutionCamera, attempts: int
) -> tuple[np.ndarray, dict]:
    """Capture a complete target in one frame and always close the camera."""
    try:
        for attempt in range(1, attempts + 1):
            frame = camera.grab_image()
            if frame is None:
                logger.warning(f"Capture {attempt}/{attempts}: no image.")
                continue
            image = cv2.cvtColor(frame, cv2.COLOR_BAYER_BG2BGR)
            try:
                april_tags = detect_apriltags(image)
            except ValueError as error:
                logger.warning(
                    f"Calibration attempt {attempt}/{attempts} failed: {error}"
                )
                continue
            return image, april_tags
        logger.error(
            f"Calibration failed after {attempts} attempts. "
            "Check tag visibility, white borders, and lighting."
        )
        sys.exit(1)
    finally:
        camera.close()


# Preserve the existing linear capture, fit, save, and visualize workflow.
_CALIBRATION_FIELDS = (
    "homography",
    "offset_x",
    "offset_y",
    "image_width",
    "image_height",
    "rectified_width",
    "rectified_height",
)


def _read_local_calibration(path: Path) -> tuple[YAML, dict, bytes]:
    """Reject malformed or ambiguous YAML before changing any values."""
    original = path.read_bytes()
    loader = YAML()
    loader.preserve_quotes = True
    data = loader.load(original)
    if not isinstance(data, dict):
        raise ValueError(f"Local configuration must be a mapping: {path}")
    section = data.get("camera_optolution")
    if not isinstance(section, dict) or not isinstance(
        section.get("camera_config"), dict
    ):
        raise ValueError(
            f"camera_optolution.camera_config must be a mapping in {path}"
        )
    return loader, data, original


def _local_calibration_target() -> Path:
    """Resolve the existing overlay and validate its camera mappings."""
    location = local_config_path()
    if not location:
        raise ValueError("FLOWGAMES_LOCAL_CONFIG must name an existing file.")
    path = Path(location).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Local configuration is not a file: {path}")
    _read_local_calibration(path)
    return path


def _apply_local_calibration(path: Path, geometry: dict) -> None:
    """Replace only calibration fields using an atomic file replacement."""
    loader, data, original = _read_local_calibration(path)
    # Copy mappings so YAML aliases cannot change another section.
    camera = data["camera_optolution"]["camera_config"].copy()
    camera.update({key: geometry[key] for key in _CALIBRATION_FIELDS})
    section = data["camera_optolution"].copy()
    section["camera_config"] = camera
    data["camera_optolution"] = section
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            loader.dump(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(path.stat().st_mode & 0o777)
        if path.read_bytes() != original:
            raise ValueError(
                f"Local configuration changed during update: {path}"
            )
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# Keep capture, fitting, and persistence together in the calibration CLI.
def main() -> None:  # noqa: PLR0912, PLR0915
    """Capture the calibration target and save the fitted camera geometry."""
    args = argparse.ArgumentParser()
    args.add_argument(
        "--apply-local",
        action="store_true",
        help="Copy successful calibration geometry into local.yaml.",
    )
    args.add_argument(
        "--visualize", action="store_true", help="Visualize the calibration."
    )
    args.add_argument(
        "--store-viz", action="store_true", help="Store the visualization."
    )
    args.add_argument(
        "--outer-x",
        action="store_true",
        help="Use outer horizontal tag corners and inner vertical edges.",
    )
    args.add_argument(
        "--attempts",
        type=int,
        default=3,
        metavar="COUNT",
        help="Maximum frames to try for all four tags (default: 3).",
    )
    for axis in ("x", "y"):
        args.add_argument(
            f"--crop-{axis}",
            type=int,
            default=0,
            metavar="PIXELS",
            help=(
                f"Extra crop from each {axis}-axis edge in pixels "
                "(rounded up to a multiple of 4)."
            ),
        )
    parser = args
    args = parser.parse_args()
    if args.crop_x < 0 or args.crop_y < 0:
        parser.error("Extra crop values must be nonnegative pixels.")

    if args.attempts < 1:
        parser.error("Attempts must be a positive integer.")

    local_path = None
    if args.apply_local:
        try:
            local_path = _local_calibration_target()
        except (OSError, ValueError, YAMLError) as error:
            parser.error(
                f"Cannot apply calibration to local configuration: {error}"
            )

    # Only the CLI attaches logging and registers for process recovery.
    attach_console()
    track_current_process("vision_calibration")

    # Load a calibration image
    config = gg.load_configuration(
        "src/flowgames/vision/optolution/calibration/vision.yaml"
    )

    # Start receiving images, from this machine's PIV camera when local.yaml
    # names one among several attached.
    camera_settings = dict(config["camera_config"])
    local_camera = overlay_section("camera_optolution").get("camera_config")
    if isinstance(local_camera, dict) and "camera_id" in local_camera:
        camera_settings["camera_id"] = local_camera["camera_id"]
    camera_config = get_camera_config_from_dict(camera_settings)
    expected_config = "OptolutionCamera requires a TriggeredCameraConfig."
    assert isinstance(camera_config, TriggeredCameraConfig), expected_config
    if (
        camera_config.image_width is not None
        or camera_config.image_height is not None
        or camera_config.offset_x not in (None, 0)
        or camera_config.offset_y not in (None, 0)
        or camera_config.homography is not None
    ):
        parser.error("Calibration requires an unrectified full-sensor capture.")
    camera = OptolutionCamera(config=camera_config)

    constraints = camera.roi_constraints
    image, april_tags = _capture_calibration_target(camera, args.attempts)
    orig_image = image.copy()

    # Keep the inner vertical bounds, optionally extending across each tag.
    board_centre = np.concatenate(list(april_tags.values())).mean(axis=0)

    def _target_corner(tag_corners: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(tag_corners - board_centre, axis=1)
        inner = int(np.argmin(distances))
        if not args.outer_x:
            return tag_corners[inner]
        # Adjacent corners preserve the tag's edge under camera perspective.
        adjacent = [(inner - 1) % 4, (inner + 1) % 4]
        outer = max(
            adjacent,
            key=lambda index: abs(
                tag_corners[index, 0] - tag_corners[inner, 0]
            ),
        )
        return tag_corners[outer]

    top_left = _target_corner(april_tags["top-left"])
    top_right = _target_corner(april_tags["top-right"])
    bottom_left = _target_corner(april_tags["bottom-left"])
    bottom_right = _target_corner(april_tags["bottom-right"])
    corners_cropped_roi = np.array(
        [top_left, top_right, bottom_right, bottom_left], dtype="float32"
    )

    # Find min/max along the axis
    min_x = int(min(corners_cropped_roi[:, 0]))
    max_x = int(max(corners_cropped_roi[:, 0]))
    min_y = int(min(corners_cropped_roi[:, 1]))
    max_y = int(max(corners_cropped_roi[:, 1]))

    width = max_x - min_x
    height = max_y - min_y
    width = round_up_to_multiple(width, 4)
    height = round_up_to_multiple(height, 4)
    H = compute_rectification_transform(corners_cropped_roi, (width, height))

    crop_x = round_up_to_multiple(args.crop_x, 4)
    crop_y = round_up_to_multiple(args.crop_y, 4)
    if 2 * crop_x >= width or 2 * crop_y >= height:
        parser.error("Extra crop must leave a positive image width and height.")
    output_shift = np.array([[1, 0, -crop_x], [0, 1, -crop_y], [0, 0, 1]])
    H = output_shift @ H
    width -= 2 * crop_x
    height -= 2 * crop_y
    try:
        offset_x, offset_y, sensor_width, sensor_height = _sensor_roi(
            H, (width, height), (image.shape[1], image.shape[0]), constraints
        )
    except ValueError as error:
        parser.error(str(error))
    source_shift = np.array([[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]])
    h_cropped = H @ source_shift
    # Color the corners with thick red dots in the image
    for corner in corners_cropped_roi:
        cv2.circle(image, tuple(map(int, corner)), 10, (0, 0, 255), -1)

    # Rectify the image
    rectified_image = rectify_image(orig_image, H, (width, height))

    # Rectify the cropped image
    cropped_image = orig_image[
        offset_y : offset_y + sensor_height, offset_x : offset_x + sensor_width
    ]
    rectified_cropped_image = rectify_image(
        cropped_image, h_cropped, (width, height)
    )

    # Log the calibration
    logger.info(
        f"""Calibration successful.
                Rectified size: {width}x{height}
                Sensor ROI size: {sensor_width}x{sensor_height}
                Offset: ({offset_x}, {offset_y})
                Homography matrix: {h_cropped}"""
    )

    # Load as a plain dict (gg.load_configuration returns a PrettyConfig;
    # dumping that object writes a !!python/object tag that cannot be reloaded).
    data = gg.load_configuration(
        "src/flowgames/vision/optolution/calibration/vision.yaml"
    ).to_dict()

    # Update values
    data["offset_x"] = offset_x
    data["offset_y"] = offset_y
    data["image_width"] = sensor_width
    data["image_height"] = sensor_height
    data["rectified_width"] = width
    data["rectified_height"] = height

    # Update HOMOGRAPHY as a 3x3 matrix
    data["homography"] = h_cropped.tolist()

    # Save changes back as plain YAML (safe_dump rejects non-basic objects).
    with open(
        "src/flowgames/vision/optolution/calibration/vision.yaml", "w"
    ) as file:
        yaml.safe_dump(data, file)

    if local_path is not None:
        try:
            _apply_local_calibration(local_path, data)
        except (OSError, ValueError, YAMLError) as error:
            parser.error(f"Cannot apply calibration to {local_path}: {error}")

    if args.visualize or args.store_viz:
        _, axes = plt.subplots(5, 1, figsize=(8, 12))

        # Original image
        axes[0].imshow(cv2.cvtColor(orig_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # Image with detected calibration pattern
        axes[1].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        base_outline = np.vstack([corners_cropped_roi, corners_cropped_roi[0]])
        axes[1].plot(
            base_outline[:, 0],
            base_outline[:, 1],
            color="lime",
            linewidth=2,
        )
        pattern_title = "Calibration (green: base, orange: final crop)"
        output_corners = np.array(
            [
                [
                    [0, 0],
                    [width - 1, 0],
                    [width - 1, height - 1],
                    [0, height - 1],
                ]
            ],
            dtype=np.float32,
        )
        crop_outline = cv2.perspectiveTransform(
            output_corners, np.linalg.inv(H)
        )[0]
        closed_outline = np.vstack([crop_outline, crop_outline[0]])
        axes[1].plot(
            closed_outline[:, 0],
            closed_outline[:, 1],
            color="orange",
            linewidth=2,
        )
        axes[1].set_title(pattern_title)
        axes[1].axis("off")

        # Rectified image
        axes[2].imshow(cv2.cvtColor(rectified_image, cv2.COLOR_BGR2RGB))
        axes[2].set_title("Rectified Image")
        axes[2].axis("off")

        # Cropped image
        axes[3].imshow(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
        axes[3].set_title("Cropped Image")
        axes[3].axis("off")

        # Rectified cropped image
        axes[4].imshow(cv2.cvtColor(rectified_cropped_image, cv2.COLOR_BGR2RGB))
        axes[4].set_title("Rectified Cropped Image")
        axes[4].axis("off")

        # Show the plots
        plt.tight_layout()
        if args.store_viz:
            os.makedirs("results/calibration", exist_ok=True)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"results/calibration/success_{timestamp}.png"
            plt.savefig(filename)
            logger.info(f"Calibration visualization saved to: {filename}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
