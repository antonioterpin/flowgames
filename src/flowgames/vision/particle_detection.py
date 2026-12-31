"""Visible particle detection on 8-bit grayscale images."""

import cv2
import numpy as np


def detect_visible_particles(
    image: np.ndarray,
    *,
    background_sigma: float = 8.0,
    peak_window: int = 5,
    threshold: float = 10.0,
) -> np.ndarray:
    """Detect local intensity maxima above a Gaussian-smoothed background.

    Candidate contrast must exceed the greater of the configured minimum
    and five times the robust noise estimate (1.4826 times the median
    absolute deviation of image intensities). Each 8-connected component
    of qualifying peak pixels counts as one detection.

    Args:
        image: Nonempty two-dimensional 8-bit unsigned grayscale image.
        background_sigma: Gaussian background standard deviation in pixels
            (finite and positive).
        peak_window: Side length of the square local maxima window in pixels
            (positive and odd).
        threshold: Minimum contrast above the background in grayscale levels
            (finite and nonnegative).

    Returns:
        Array of shape (n, 2) containing component centroids as (x, y)
        pixel coordinates. An empty result has shape (0, 2).

    Raises:
        ValueError: If the image or detector parameters are invalid.
    """
    if image.ndim != 2 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty 2D uint8 grayscale image.")
    if not np.isfinite(background_sigma) or background_sigma <= 0:
        raise ValueError("Background sigma must be finite and positive.")
    if peak_window < 1 or peak_window % 2 == 0:
        raise ValueError("Peak window must be positive and odd.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and nonnegative.")

    intensities = image.astype(np.float32)
    background = cv2.GaussianBlur(
        intensities, (0, 0), background_sigma, borderType=cv2.BORDER_REFLECT_101
    )
    median = float(np.median(image))
    noise_sigma = 1.4826 * float(np.median(np.abs(intensities - median)))
    contrast_threshold = max(threshold, 5 * noise_sigma)
    kernel = np.ones((peak_window, peak_window), dtype=np.uint8)
    maxima = image == cv2.dilate(image, kernel)
    mask = (maxima & (intensities - background > contrast_threshold)).astype(
        np.uint8
    )
    _, _, _, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return centers[1:]
