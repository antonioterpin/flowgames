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


@pytest.mark.parametrize(
    ("image_shape", "scene_scale"),
    [([64, 64], None), ([48, 96], None), ([64, 64], 3)],
    ids=["square", "non-square", "explicit-scale"],
)
def test_camera_derives_a_centred_particle_field(
    image_shape: list[int], scene_scale: int | None
) -> None:
    """Without explicit geometry the camera scales and centres the field."""
    sim_config: dict = {
        "image_shape": image_shape,
        "initial_flow": {"kind": "uniform", "shift": 2.0},
    }
    if scene_scale is not None:
        sim_config["scene_scale"] = scene_scale
    camera = CameraSim(
        CameraConfig(
            image_width=image_shape[1],
            image_height=image_shape[0],
            triggered_mode=False,
            sim_config=sim_config,
        )
    )
    scale = scene_scale if scene_scale is not None else 2

    assert camera._cfg["position_bounds"] == [
        scale * image_shape[0],
        scale * image_shape[1],
    ], "the particle field must scale with the frame"
    assert camera._cfg["img_offset"] == [
        (scale - 1) * image_shape[0] // 2,
        (scale - 1) * image_shape[1] // 2,
    ], "the frame must sit at the centre of the particle field"
    assert camera.grab_image().shape == tuple(
        image_shape
    ), "the derived geometry must deliver the configured frame"
