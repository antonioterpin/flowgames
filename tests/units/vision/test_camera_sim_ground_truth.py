"""Tests for the sim camera's ground-truth flow accessor.

The zero-latency ``ground_truth`` flow estimator (used by sim rate-stress
runs, e.g. the viewer demo at 100 Hz) serves the flow the sim camera
generates its frames from -- so the camera must expose that field.
"""

from __future__ import annotations

import numpy as np
import pytest

from flowgames.vision.camera import CameraConfig
from flowgames.vision.sim.synthpix import CameraSim, _make_initial_flow


def _sim_camera(sim_config: dict) -> CameraSim:
    """A tiny CameraSim (16x16, no pre-generated pool, no pacing)."""
    return CameraSim(
        CameraConfig(
            image_width=16,
            image_height=16,
            triggered_mode=False,
            sim_config={"image_shape": [16, 16], **sim_config},
        )
    )


def test_ground_truth_flow_returns_the_initial_flow() -> None:
    """The accessor returns the field the frames are generated from."""
    camera = _sim_camera({"initial_flow": {"kind": "uniform", "shift": 2.0}})

    flow = camera.ground_truth_flow()

    np.testing.assert_array_equal(
        flow,
        _make_initial_flow("uniform", 2.0, 16, 16),
        err_msg="ground_truth_flow must return the generating flow field",
    )


def test_ground_truth_flow_is_a_stable_object() -> None:
    """Repeated calls return the same object until the field changes.

    The publisher's zero-latency cache keys on object identity, so the
    camera must not rebuild the array per call.
    """
    camera = _sim_camera({"initial_flow": {"kind": "vortex", "shift": 4.0}})

    first = camera.ground_truth_flow()
    assert (
        camera.ground_truth_flow() is first
    ), "an unchanged field must be returned as the same object"

    camera.set_flow_field(np.zeros((16, 16, 2), dtype=np.float32))
    assert (
        camera.ground_truth_flow() is not first
    ), "a new field must produce a new object"


def test_ground_truth_flow_without_a_field_raises() -> None:
    """Before any flow field is set there is no ground truth to serve."""
    camera = _sim_camera({})

    with pytest.raises(RuntimeError, match="flow field"):
        camera.ground_truth_flow()
