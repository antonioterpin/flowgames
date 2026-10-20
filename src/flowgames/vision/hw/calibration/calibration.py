"""Calibrate the camera by detecting AprilTags and rectifying the image."""

import argparse
import os
import sys
import time
from typing import Protocol, cast

import cv2
import goggles as gg
import matplotlib.pyplot as plt
import numpy as np
import yaml
from numpy.typing import NDArray
from pupil_apriltags import Detector

from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from flowgames.vision.camera import (
    TriggeredCameraConfig,
    get_camera_config_from_dict,
)
from flowgames.vision.hw.optolution import OptolutionCamera
from flowgames.vision.utils import rectify_image, round_up_to_multiple

logger = gg.get_logger(
    "flowgames.vision.hw",
    scope="flowgames.vision.hw",
    with_metrics=True,
)


class _AprilTagDetection(Protocol):
    """Fields populated on detections returned by ``Detector.detect``."""

    center: NDArray[np.float64]
    corners: NDArray[np.float64]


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


if __name__ == "__main__":
    # Only the CLI attaches the console handler: importing this module for its
    # detection helpers must not mutate global logging state.
    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`); the
    # atexit hook removes the record on every clean exit.
    track_current_process("vision_calibration")

    args = argparse.ArgumentParser()
    args.add_argument(
        "--visualize", action="store_true", help="Visualize the calibration."
    )
    args.add_argument(
        "--store-viz", action="store_true", help="Store the visualization."
    )
    args = args.parse_args()

    # Load a calibration image
    config = gg.load_configuration(
        "src/flowgames/vision/hw/calibration/vision.yaml"
    )

    # Start receiving images
    camera_config = get_camera_config_from_dict(config["camera_config"])
    assert isinstance(
        camera_config, TriggeredCameraConfig
    ), "OptolutionCamera requires a TriggeredCameraConfig."
    camera = OptolutionCamera(config=camera_config)

    # Capture an image
    image = camera.grab_image()
    image = cv2.cvtColor(image, cv2.COLOR_BAYER_BG2BGR)  # type: ignore[arg-type]

    orig_image = image.copy()

    # Close the camera
    camera.close()

    # Detect AprilTags
    try:
        april_tags = detect_apriltags(image)
    except ValueError:
        sys.exit(1)

    # Crop to the inner rectangle bounded by the tags: take each tag's
    # innermost corner (the one closest to the board centre).
    board_centre = np.concatenate(list(april_tags.values())).mean(axis=0)

    def _innermost(tag_corners: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(tag_corners - board_centre, axis=1)
        return tag_corners[int(np.argmin(distances))]

    top_left = _innermost(april_tags["top-left"])
    top_right = _innermost(april_tags["top-right"])
    bottom_left = _innermost(april_tags["bottom-left"])
    bottom_right = _innermost(april_tags["bottom-right"])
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
    offset_x = min_x
    offset_y = min_y
    offset_x = round_up_to_multiple(offset_x, 4)
    offset_y = round_up_to_multiple(offset_y, 4)

    # Draw a rectangle beginning at offset_x, offset_y with width and height
    cv2.rectangle(
        image,
        (offset_x, offset_y),
        (offset_x + width, offset_y + height),
        (0, 255, 0),
        2,
    )

    # Color the corners with thick red dots in the image
    colors = {
        "top-left": (0, 0, 255),  # Red
        "top-right": (0, 255, 0),  # Green
        "bottom-left": (255, 0, 0),  # Blue
        "bottom-right": (0, 255, 255),  # Yellow
    }

    for corner in corners_cropped_roi:
        cv2.circle(image, tuple(map(int, corner)), 10, (0, 0, 255), -1)

    # Compute the perspective transform
    H = compute_rectification_transform(corners_cropped_roi, (width, height))
    adjusted_corners = np.round(
        corners_cropped_roi - np.asarray([offset_x, offset_y])
    ).astype(np.float32)
    H_cropped = compute_rectification_transform(
        adjusted_corners, (width, height)
    )

    # Rectify the image
    rectified_image = rectify_image(orig_image, H, (width, height))

    # Rectify the cropped image
    cropped_image = orig_image[
        offset_y : offset_y + height, offset_x : offset_x + width
    ]
    rectified_cropped_image = rectify_image(
        cropped_image, H_cropped, (width, height)
    )

    # Log the calibration
    logger.info(
        f"""Calibration successful.
                Image size: {width}x{height}
                Offset: ({offset_x}, {offset_y})
                Homography matrix: {H_cropped}"""
    )

    # Load as a plain dict (gg.load_configuration returns a PrettyConfig;
    # dumping that object writes a !!python/object tag that cannot be reloaded).
    data = gg.load_configuration(
        "src/flowgames/vision/hw/calibration/vision.yaml"
    ).to_dict()

    # Update values
    data["offset_x"] = offset_x
    data["offset_y"] = offset_y
    data["image_width"] = width
    data["image_height"] = height

    # Update HOMOGRAPHY as a 3x3 matrix
    data["homography"] = H_cropped.tolist()

    # Save changes back as plain YAML (safe_dump rejects non-basic objects).
    with open("src/flowgames/vision/hw/calibration/vision.yaml", "w") as file:
        yaml.safe_dump(data, file)

    if args.visualize or args.store_viz:
        fig, axes = plt.subplots(5, 1, figsize=(8, 12))

        # Original image
        axes[0].imshow(cv2.cvtColor(orig_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # Image with detected calibration pattern
        axes[1].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[1].set_title("Image with Calibration Pattern")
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
