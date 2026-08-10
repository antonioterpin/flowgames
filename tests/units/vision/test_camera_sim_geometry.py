"""Tests for the sim camera's acquisition geometry.

The synthetic generator renders a particle field of ``position_bounds`` and
cuts an ``image_shape`` window out of it at ``img_offset``. A cut that runs
past the field is clamped by the slice, so the frame would come back smaller
than the camera advertises and be resized back up downstream -- the scaling
sweeps would then measure a resize instead of the resolution they asked for.
"""

from __future__ import annotations

import pytest

from flowgames.vision.camera import CameraConfig
from flowgames.vision.sim.synthpix import CameraSim

_SHAPE = 64


def _sim_camera(
    *, position_bounds: list[int], img_offset: list[int]
) -> CameraSim:
    """A 64x64 CameraSim reading its window at the given field geometry."""
    return CameraSim(
        CameraConfig(
            image_width=_SHAPE,
            image_height=_SHAPE,
            triggered_mode=False,
            sim_config={
                "image_shape": [_SHAPE, _SHAPE],
                "position_bounds": position_bounds,
                "img_offset": img_offset,
                "initial_flow": {"kind": "uniform", "shift": 2.0},
            },
        )
    )


@pytest.mark.parametrize(
    ("position_bounds", "img_offset"),
    [([128, 128], [32, 32]), ([96, 96], [32, 32])],
    ids=["room-to-spare", "exact-fit"],
)
def test_grabbed_frame_matches_the_advertised_shape(
    position_bounds: list[int], img_offset: list[int]
) -> None:
    """A window inside the particle field acquires at its full size."""
    camera = _sim_camera(position_bounds=position_bounds, img_offset=img_offset)

    image = camera.grab_image()

    assert image.shape == (
        _SHAPE,
        _SHAPE,
    ), f"the camera must acquire at its configured shape, got {image.shape}"


@pytest.mark.parametrize(
    ("position_bounds", "img_offset", "axis"),
    [([64, 128], [32, 32], "height"), ([128, 64], [32, 32], "width")],
)
def test_window_outside_the_particle_field_is_rejected(
    position_bounds: list[int], img_offset: list[int], axis: str
) -> None:
    """A window the generator would clamp fails at construction."""
    with pytest.raises(ValueError, match=f"Simulated camera {axis}"):
        _sim_camera(position_bounds=position_bounds, img_offset=img_offset)
