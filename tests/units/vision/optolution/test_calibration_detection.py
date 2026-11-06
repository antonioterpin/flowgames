"""Tag recovery with narrow white margins on dark mounts."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from flowgames.vision.optolution.calibration.calibration import detect_apriltags


def _target(count: int, background: int = 20) -> np.ndarray:
    """Place known tags at fixed capture coordinates."""
    image = np.full((600, 800), background, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_APRILTAG_36h11
    )
    for tag_id, (x, y) in enumerate(
        [(80, 60), (580, 60), (80, 420), (580, 420), (330, 240)][:count]
    ):
        tag = cv2.aruco.generateImageMarker(dictionary, tag_id, 96)
        image[y - 1 : y + 97, x - 1 : x + 97] = 255
        image[y : y + 96, x : x + 96] = tag
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def test_narrow_margins_retain_capture_coordinates() -> None:
    """Recover dim tags at their original positions in the capture."""
    image = (_target(4).astype(float) * 0.35).astype(np.uint8)
    recovered = detect_apriltags(image)
    expected = {
        "top-left": (80, 60),
        "top-right": (580, 60),
        "bottom-left": (80, 420),
        "bottom-right": (580, 420),
    }
    assert (
        recovered.keys() == expected.keys()
    ), "All four tag positions must recover."
    for position, (x, y) in expected.items():
        corners = recovered[position]
        np.testing.assert_allclose(
            [corners.min(axis=0), corners.max(axis=0)],
            [[x, y], [x + 96, y + 96]],
            atol=1,
            err_msg="Recovered corners must retain capture coordinates.",
        )


@pytest.mark.parametrize("count", [3, 5])
def test_incomplete_or_extra_tags_are_rejected(
    count: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery must not invent missing tags or discard additional tags."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="exactly 4 AprilTags"):
        detect_apriltags(_target(count))
