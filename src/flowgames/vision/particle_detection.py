"""Visible particle detection on uncapped grayscale images."""

import cv2
import numpy as np


def detect_visible_particles(
    image: np.ndarray,
    *,
    background_sigma: float = 8.0,
    peak_window: int = 5,
    threshold: float = 10.0,
) -> np.ndarray:
    """Return particle centroids as (x, y) coordinates in a Mono8 image.

    Consolidate 8-connected local maxima above the smoothed background,
    using a contrast floor of five robust noise standard deviations.
    """
    if image.ndim != 2 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty Mono8 image.")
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
