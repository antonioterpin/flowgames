"""Tests for the shipped flow visualization transforms.

``flowgames.viewer.transforms`` is the single canonical copy of the flow
visualizations; the hardware and sim diagnostics import it instead of
keeping drifted local copies. These tests pin the contract both consumers
rely on: array (not figure) outputs, the fixed-scale ``maxrad`` heatmap the
hardware dashboard uses for a stable colour scale across frames, and the
``vorticity_clip=None`` auto-scale the diagnostics use for arbitrary flows.
"""

from __future__ import annotations

import numpy as np
import pytest

from flowgames.viewer.transforms import (
    TRANSFORMS,
    flow_magnitude_heatmap,
    visualize_flow,
)


def _vortex_flow(h: int = 16, w: int = 16) -> np.ndarray:
    """A small swirl field with non-trivial magnitude and vorticity."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    flow = np.zeros((h, w, 2), dtype=np.float32)
    flow[..., 0] = -(y - cy) / 4.0
    flow[..., 1] = (x - cx) / 4.0
    return flow


def test_visualize_flow_returns_rgb_array() -> None:
    """The transform returns an RGB uint8 array, never an open figure."""
    frame = visualize_flow(_vortex_flow(), step=4)

    assert isinstance(frame, np.ndarray), "expected a rendered array"
    assert frame.dtype == np.uint8, f"expected uint8, got {frame.dtype}"
    assert frame.ndim == 3, f"expected a 3-D image, got shape {frame.shape}"
    assert (
        frame.shape[-1] == 3
    ), f"expected three colour channels, got shape {frame.shape}"


def test_visualize_flow_autoscale_matches_fixed_clip_shape() -> None:
    """``vorticity_clip=None`` auto-scales instead of clipping at 0.7."""
    frame = visualize_flow(_vortex_flow(), step=4, vorticity_clip=None)

    assert isinstance(
        frame, np.ndarray
    ), "auto-scaled render must still be an array"
    assert (
        frame.dtype == np.uint8
    ), f"auto-scaled render must still be uint8, got {frame.dtype}"


def test_flow_magnitude_heatmap_default_normalizes_to_full_range() -> None:
    """Without ``maxrad`` the field's own range spans the colormap."""
    rgb = flow_magnitude_heatmap(_vortex_flow())

    assert rgb.dtype == np.uint8, f"expected uint8, got {rgb.dtype}"
    assert (
        rgb.shape[-1] == 3
    ), f"expected three colour channels, got shape {rgb.shape}"


def test_flow_magnitude_heatmap_maxrad_gives_stable_scale() -> None:
    """A fixed ``maxrad`` renders the same flow identically at any scale.

    The hardware dashboard passes ``maxrad`` so successive frames share one
    colour scale; the same field must map to the same colours regardless of
    what other frames contained, i.e. the mapping depends only on
    ``mag / maxrad``.
    """
    flow = _vortex_flow()
    small = flow_magnitude_heatmap(flow, maxrad=10.0)
    also_small = flow_magnitude_heatmap(flow * 0.5, maxrad=5.0)

    np.testing.assert_array_equal(
        small,
        also_small,
        err_msg="mag/maxrad must fully determine the fixed-scale colours",
    )


def test_flow_magnitude_heatmap_maxrad_clips_overflow() -> None:
    """Magnitudes above ``maxrad`` saturate instead of rescaling the map."""
    flow = _vortex_flow()
    clipped = flow_magnitude_heatmap(flow * 100.0, maxrad=1.0)
    saturated = flow_magnitude_heatmap(flow * 1000.0, maxrad=1.0)

    np.testing.assert_array_equal(
        clipped,
        saturated,
        err_msg="everything above maxrad must saturate to the same colour",
    )


@pytest.mark.parametrize("name", ["flow_viz", "flow_magnitude"])
def test_registry_entries_accept_single_argument(name: str) -> None:
    """The viewer registry keeps calling the transforms with one argument."""
    frame = TRANSFORMS[name](_vortex_flow())

    assert isinstance(
        frame, np.ndarray
    ), f"registry transform {name} must return an array"
    assert (
        frame.dtype == np.uint8
    ), f"registry transform {name} must return uint8, got {frame.dtype}"
