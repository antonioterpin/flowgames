"""Material particle exposures through the standard simulated camera."""

import gc
import weakref
from functools import partial

import numpy as np
import pytest

from flowgames.vision import synthetic as synthpix
from flowgames.vision.camera import CameraConfig
from flowgames.vision.synthetic import CameraSim


def _camera(shape: tuple[int, int] = (32, 48), pad: int = 16) -> CameraSim:
    return CameraSim(
        CameraConfig(
            image_width=shape[1],
            image_height=shape[0],
            sim_config={
                "image_shape": shape,
                "position_bounds": [side + 2 * pad for side in shape],
                "img_offset": [pad, pad],
            },
        )
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_particle_exposures(periodic: bool) -> None:
    """Exposures preserve geometry and follow supplied x/y pixel motion."""
    camera = _camera()
    positions = np.array([[10.0, 14.0], [24.0, 22.0]], dtype=np.float32)
    expose = partial(
        camera.set_particles, diameter=1.5, intensity=65.0, periodic=periodic
    )
    expose(positions)
    first = camera.grab_image()
    assert (
        first.shape == (camera.height, camera.width) == (32, 48)
    ), "Camera dimensions describe its exposure"
    assert first.dtype == np.uint8, "Exposures contain raw eight-bit pixels"
    assert first[14, 10] > 0, "The first coordinate maps to image columns"
    expose(positions + np.array([1.0, 0.0]))
    np.testing.assert_array_equal(
        camera.grab_image(), np.roll(first, 1, axis=1)
    )
    expose(positions)
    np.testing.assert_array_equal(first, camera.grab_image())
    camera.close()
    with pytest.raises(RuntimeError, match="closed"):
        camera.grab_image()
    with pytest.raises(RuntimeError, match="closed"):
        expose(positions)


def test_periodic_particles_wrap_at_frame_edges() -> None:
    """Edge particles illuminate both sides and wrap without reseeding."""
    camera = _camera()
    positions = np.array([[47.5, 0.5]], dtype=np.float32)
    expose = partial(
        camera.set_particles, diameter=2.5, intensity=100.0, periodic=True
    )
    expose(positions)
    first = camera.grab_image()
    assert first[0, 0] > 0, "Periodic copies illuminate the top-left corner"
    assert (
        first[-1, -1] > 0
    ), "Periodic copies illuminate the bottom-right corner"
    expose(positions + np.array([48.0, -32.0]))
    np.testing.assert_array_equal(first, camera.grab_image())
    expose(positions + np.array([1.0, 1.0]))
    np.testing.assert_array_equal(
        camera.grab_image(), np.roll(first, (1, 1), axis=(0, 1))
    )


def test_particle_input_replaces_pending_flow_pair() -> None:
    """Switching input discards stale frames and generating flow labels."""
    camera = _camera()
    flow = np.ones((32, 48, 2), dtype=np.float32)
    camera.set_flow_field(flow)
    camera.grab_image()
    camera.set_particles(np.array([[10.0, 14.0]]), diameter=1.5, intensity=65.0)
    frame = camera.grab_image()
    assert frame[14, 10] > 0, "The supplied particle illuminates its location"
    assert np.count_nonzero(frame) < 30, "The pending flow frame is discarded"
    with pytest.raises(RuntimeError, match="No flow field"):
        camera.ground_truth_flow()
    camera.set_flow_field(flow)
    np.testing.assert_array_equal(camera.ground_truth_flow(), flow)
    assert not np.array_equal(
        camera.grab_image(), frame
    ), "Flow input resumes synthetic pair generation"


@pytest.mark.parametrize(
    ("positions", "diameter", "intensity", "pad", "message"),
    [
        (np.zeros((2, 3)), 1.5, 65.0, 16, "shape"),
        (np.zeros((2, 2)), 0.0, 65.0, 16, "positive"),
        (np.zeros((2, 2)), 1.5, np.nan, 16, "positive"),
        (np.zeros((2, 2)), 1.5, 65.0, 2, "halo"),
    ],
)
def test_invalid_particle_exposure(
    positions: np.ndarray,
    diameter: float,
    intensity: float,
    pad: int,
    message: str,
) -> None:
    """Malformed particles and insufficient periodic halos fail explicitly."""
    with pytest.raises(ValueError, match=message):
        _camera(pad=pad).set_particles(
            positions, diameter=diameter, intensity=intensity, periodic=True
        )


@pytest.mark.parametrize("periodic", [False, True])
def test_closed_particle_cameras_are_collectible(periodic: bool) -> None:
    """Rendering must not root closed cameras through static JIT arguments."""
    refs = []
    for _ in range(3):
        camera = _camera()
        refs.append(weakref.ref(camera))
        camera.set_particles(
            np.array([[10.0, 14.0]], dtype=np.float32),
            diameter=1.5,
            intensity=65.0,
            periodic=periodic,
        )
        camera.close()
        del camera
    gc.collect()
    assert all(
        ref() is None for ref in refs
    ), "Closed cameras must be collectible without clearing global JAX caches"


def test_live_camera_reuses_particle_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different exposures with one static configuration trace only once."""
    traces = []
    original = synthpix.img_gen_from_data

    def render(*args, **kwargs):
        traces.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(synthpix, "img_gen_from_data", render)
    camera = _camera()
    for offset in range(3):
        camera.set_particles(
            np.array([[10.0 + offset, 14.0]], dtype=np.float32),
            diameter=1.5,
            intensity=65.0,
        )
    assert (
        len(traces) == 1
    ), "Reuse compilation when only particle positions change"
    camera.close()
