"""Visible particle detection on synthetic camera images."""

import numpy as np
import pytest

from flowgames.vision.particle_detection import detect_visible_particles


def test_detect_visible_particles_consolidates_peak_plateaus():
    """Count separated bright peaks and a connected plateau once each."""
    image = np.full((31, 41), 20, dtype=np.uint8)
    image[5, 6] = 80
    image[20:22, 25:27] = 100
    image[12, 12] = 25

    centers = detect_visible_particles(image)

    np.testing.assert_array_equal(centers, [[6, 5], [25.5, 20.5]])


def test_detect_visible_particles_applies_robust_noise_floor():
    """Use the image's robust noise estimate when it exceeds the floor."""
    image = np.tile(np.arange(0, 100, 20, dtype=np.uint8), (30, 10))
    centers = detect_visible_particles(image, threshold=0)

    assert centers.shape == (0, 2), "Noise peaks must be suppressed."


@pytest.mark.parametrize(
    "kwargs",
    [
        {"background_sigma": 0},
        {"peak_window": 4},
        {"threshold": -1},
    ],
)
def test_detect_visible_particles_rejects_invalid_parameters(kwargs):
    """Reject parameters outside the detector's supported range."""
    with pytest.raises(ValueError, match="must be"):
        detect_visible_particles(np.zeros((10, 10), dtype=np.uint8), **kwargs)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((0, 10), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
    ],
)
def test_detect_visible_particles_rejects_invalid_images(image):
    """Require nonempty grayscale images on the native intensity scale."""
    with pytest.raises(ValueError, match="Mono8"):
        detect_visible_particles(image)
