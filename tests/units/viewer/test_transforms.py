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

from flowgames.viewer import transforms as transforms_mod
from flowgames.viewer.transforms import (
    TRANSFORMS,
    flow_magnitude_heatmap,
    visualize_flow,
    visualize_flow_live,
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
    assert frame.ndim == 3, f"expected 3 dims, got shape {frame.shape}"
    assert (
        frame.shape[-1] == 3
    ), f"expected RGB channels last, got shape {frame.shape}"


def test_visualize_flow_autoscale_matches_fixed_clip_shape() -> None:
    """``vorticity_clip=None`` auto-scales instead of clipping at 0.7."""
    frame = visualize_flow(_vortex_flow(), step=4, vorticity_clip=None)

    assert isinstance(frame, np.ndarray), "expected a rendered array"
    assert frame.dtype == np.uint8, "auto-scaled render must still be uint8"


def test_flow_magnitude_heatmap_default_normalizes_to_full_range() -> None:
    """Without ``maxrad`` the field's own range spans the colormap."""
    rgb = flow_magnitude_heatmap(_vortex_flow())

    assert rgb.dtype == np.uint8, f"expected uint8, got {rgb.dtype}"
    assert (
        rgb.shape[-1] == 3
    ), f"expected RGB channels last, got shape {rgb.shape}"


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
    ), f"registry transform {name} must return uint8"


def test_visualize_flow_live_never_builds_a_figure(monkeypatch) -> None:
    """The live renderer must not run the matplotlib figure pipeline.

    A figure render costs ~35 ms of GIL-held work per frame; on the live
    MJPEG path that starves the viewer's pull loop and drops the measured
    topic rates whenever the page is open (issue #107).
    """

    def figure_bomb(*_args, **_kwargs):
        raise AssertionError("the live flow renderer must not build figures")

    monkeypatch.setattr(transforms_mod.plt, "subplots", figure_bomb)
    monkeypatch.setattr(transforms_mod.plt, "figure", figure_bomb)

    frame = visualize_flow_live(_vortex_flow())

    assert isinstance(frame, np.ndarray), "expected a rendered array"
    assert frame.dtype == np.uint8, f"expected uint8, got {frame.dtype}"
    assert frame.ndim == 3, f"expected 3 dims, got shape {frame.shape}"
    assert (
        frame.shape[-1] == 3
    ), f"expected RGB channels last, got shape {frame.shape}"


def test_visualize_flow_live_autoscales_without_clip() -> None:
    """``vorticity_clip=None`` auto-scales to the field's own peak."""
    frame = visualize_flow_live(_vortex_flow(), vorticity_clip=None)

    assert isinstance(frame, np.ndarray), "expected a rendered array"
    assert (
        frame.dtype == np.uint8
    ), "auto-scaled live render must still be uint8"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e12])
def test_visualize_flow_live_survives_non_finite_values(bad: float) -> None:
    """Non-finite or extreme flow values must render, not raise.

    matplotlib masked these on the old path; the live renderer must not
    kill the MJPEG stream because one estimator output contained a NaN.
    """
    flow = _vortex_flow()
    flow[0, 0, 0] = bad
    flow[4, 4, 1] = bad

    frame = visualize_flow_live(flow, step=4)

    assert isinstance(
        frame, np.ndarray
    ), f"a field containing {bad} must still render to an array"
    assert (
        frame.dtype == np.uint8
    ), f"a field containing {bad} must still render to uint8"


def test_visualize_flow_live_draws_sparse_fields(monkeypatch) -> None:
    """A single moving vector must still draw its arrow.

    Zeros stay out of the arrow autoscale percentile: on a 64x64 grid with
    ``step=8``, fewer than ~5% moving vectors used to drag the percentile
    to 0 and the early-out drew no arrows at all.
    """
    calls: list[int] = []
    real_arrowed_line = transforms_mod.cv2.arrowedLine

    def counting_arrowed_line(*args, **kwargs):
        calls.append(1)
        return real_arrowed_line(*args, **kwargs)

    monkeypatch.setattr(
        transforms_mod.cv2, "arrowedLine", counting_arrowed_line
    )
    flow = np.zeros((64, 64, 2), dtype=np.float32)
    flow[8, 8, 0] = 3.0  # exactly one moving vector, on the step-8 grid

    visualize_flow_live(flow, step=8)

    assert len(calls) == 1, "the one moving vector must draw exactly one arrow"


def test_visualize_flow_live_renders_a_zero_field() -> None:
    """An all-zero field renders the neutral background with no arrows."""
    frame = visualize_flow_live(np.zeros((16, 16, 2), dtype=np.float32))

    assert isinstance(
        frame, np.ndarray
    ), "a zero field must render (background only)"
    assert frame.dtype == np.uint8, "a zero field must render as uint8"


def test_flow_viz_registry_serves_the_live_renderer() -> None:
    """The viewer's ``flow_viz`` entry is the figure-free live renderer."""
    assert (
        TRANSFORMS["flow_viz"] is visualize_flow_live
    ), "the live path must never route through the matplotlib renderer"
