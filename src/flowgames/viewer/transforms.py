"""Frame transforms for the viewer.

Each transform maps a raw bus message (numpy array) to an RGB/grayscale image
the browser can show. They are deliberately dependency-light (numpy +
matplotlib, headless) so the viewer process never needs JAX or a GPU.

The registry is keyed by the ``transform`` name used in a viewer config; a
stream with no ``transform`` is served as-is.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import cv2
import matplotlib

matplotlib.use("Agg")  # headless: render to buffers, never to a display

import matplotlib.pyplot as plt
import numpy as np

from flowgames.utils import EPS, figure_to_numpy

# None uses each frame's full symmetric vorticity range without clipping.
VORTICITY_CLIP: float | None = None

# RdBu colour table sampled once at import; the live renderer maps vorticity
# through this LUT instead of building a matplotlib figure per frame.
_RDBU_LUT = (
    plt.get_cmap("RdBu")(np.linspace(0.0, 1.0, 256))[:, :3] * 255
).astype(np.uint8)

# Output size (pixels, longest side) and arrow styling for the live renderer.
# Arrows autoscale per frame (like quiver's default): a typical arrow spans
# about one grid cell, and no arrow exceeds _ARROW_MAX_CELLS cells.
_LIVE_DISPLAY_SIZE = 480
_ARROW_COLOR = (0, 0, 0)
_ARROW_TIP_LENGTH = 0.3
_ARROW_TYPICAL_PERCENTILE = 95.0
_ARROW_MAX_CELLS = 2.0


def visualize_flow(
    flow_field: np.ndarray,
    step: int = 8,
    cmap: str = "RdBu",
    vorticity_clip: float | None = VORTICITY_CLIP,
) -> np.ndarray:
    """Render a flow field as a vorticity heatmap with a quiver overlay.

    Args:
        flow_field: Flow field of shape (H, W, 2) with u and v components.
        step: Stride for the quiver overlay (larger = sparser arrows).
        cmap: Colormap for the vorticity background.
        vorticity_clip: Symmetric clip for the vorticity colour scale. None
            auto-scales to the field's own peak vorticity -- what the
            diagnostics use for arbitrary flows, where a fixed clip would
            saturate.

    Returns:
        RGB image (H, W, 3), dtype uint8.
    """
    flow = np.asarray(flow_field)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected flow shape (H, W, 2), got {flow.shape}")

    u = flow[..., 0]
    v = flow[..., 1]
    height, width = u.shape
    vorticity = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    if vorticity_clip is None:
        vorticity_clip = float(np.max(np.abs(vorticity))) + EPS
    else:
        vorticity = np.clip(vorticity, -vorticity_clip, vorticity_clip)
    y, x = np.mgrid[0:height, 0:width]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(
        vorticity,
        origin="lower",
        cmap=cmap,
        vmin=-vorticity_clip,
        vmax=vorticity_clip,
        interpolation="bilinear",
    )
    ax.quiver(
        x[::step, ::step],
        y[::step, ::step],
        u[::step, ::step],
        v[::step, ::step],
        pivot="mid",
        color="black",
        angles="xy",
        scale_units="xy",
        width=0.002,
    )
    ax.set_aspect("equal")
    ax.set_xlim(0, width - 1)
    ax.set_ylim(0, height - 1)
    ax.set_title("Flow field + vorticity")
    plt.tight_layout()
    frame = figure_to_numpy(fig)
    plt.close(fig)
    return frame


def visualize_flow_live(
    flow_field: np.ndarray,
    step: int = 2,
    vorticity_clip: float | None = VORTICITY_CLIP,
) -> np.ndarray:
    """Render a flow field as a vorticity heatmap with arrows, figure-free.

    The live counterpart of :func:`visualize_flow` for the viewer's MJPEG
    path: the same vorticity colour scale (RdBu, symmetric clip) and arrow
    grid, rendered with a colour LUT plus ``cv2`` arrows; arrow lengths
    autoscale per frame like quiver's default. Non-finite flow values are
    treated as zero. The diagnostics keep :func:`visualize_flow` for
    annotated offline snapshots.

    Args:
        flow_field: Flow field of shape (H, W, 2) with u and v components.
        step: Stride for the arrow overlay (larger = sparser arrows).
        vorticity_clip: Symmetric clip for the vorticity colour scale. None
            auto-scales to the field's own peak vorticity.

    Returns:
        RGB image (H, W, 3) upscaled so the longest side is
        ``_LIVE_DISPLAY_SIZE`` pixels, dtype uint8.
    """
    flow = np.asarray(flow_field, dtype=np.float32)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected flow shape (H, W, 2), got {flow.shape}")
    flow = np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)

    u = flow[..., 0]
    v = flow[..., 1]
    height, width = u.shape
    vorticity = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    if vorticity_clip is None:
        vorticity_clip = float(np.max(np.abs(vorticity))) + EPS
    # Same mapping as imshow(vmin=-clip, vmax=clip): clip, then normalize the
    # symmetric range onto the 256-entry RdBu table.
    norm = (
        np.clip(vorticity, -vorticity_clip, vorticity_clip) + vorticity_clip
    ) / (2.0 * vorticity_clip)
    frame = _RDBU_LUT[np.rint(norm * 255.0).astype(np.uint8)]

    scale = _LIVE_DISPLAY_SIZE / max(height, width)
    out_w, out_h = round(width * scale), round(height * scale)
    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    # Match visualize_flow's origin="lower": row 0 at the bottom of the image.
    frame = np.ascontiguousarray(frame[::-1])

    # Arrows sit on the same strided grid as the quiver overlay, centred in
    # their cells (pivot="mid"), with y flipped for the image's top-left
    # origin. Lengths autoscale per frame like quiver's default: a typical
    # (percentile) magnitude spans about one grid cell, and outliers are
    # clamped so no arrow dwarfs the plot.
    grid_u = u[::step, ::step]
    grid_v = v[::step, ::step]
    magnitudes = np.hypot(grid_u, grid_v)
    # Scale by the typical MOVING vector: a sparse field (few nonzero
    # vectors) must still draw its arrows, so zeros stay out of the
    # percentile instead of dragging it to 0.
    moving = magnitudes[magnitudes > EPS]
    if moving.size == 0:
        return frame  # nothing to draw: the field is (numerically) still
    typical = float(np.percentile(moving, _ARROW_TYPICAL_PERCENTILE))
    cell_px = step * scale
    arrow_scale = cell_px / typical
    max_len = _ARROW_MAX_CELLS * cell_px
    for gy in range(0, height, step):
        for gx in range(0, width, step):
            dx = u[gy, gx] * arrow_scale
            dy = -v[gy, gx] * arrow_scale
            length = float(np.hypot(dx, dy))
            if length > max_len:
                dx *= max_len / length
                dy *= max_len / length
            if round(dx) == 0 and round(dy) == 0:
                continue  # quiver draws nothing for a zero vector
            xm = (gx + 0.5) * scale - 0.5
            ym = out_h - 1 - ((gy + 0.5) * scale - 0.5)
            cv2.arrowedLine(
                frame,
                (round(xm - dx / 2), round(ym - dy / 2)),
                (round(xm + dx / 2), round(ym + dy / 2)),
                _ARROW_COLOR,
                thickness=1,
                line_type=cv2.LINE_AA,
                tipLength=_ARROW_TIP_LENGTH,
            )
    return frame


def flow_magnitude_heatmap(
    flow_field: np.ndarray, maxrad: float | None = None
) -> np.ndarray:
    """Render flow magnitude as a jet heatmap (blue low -> red high).

    Args:
        flow_field: Flow field of shape (H, W, 2).
        maxrad: Fixed magnitude mapped to the top of the colour scale
            (larger magnitudes saturate). Lets successive frames share one
            scale -- what the hardware diagnostics use for a live view.
            None normalizes to the field's own magnitude range.

    Returns:
        RGB image (H, W, 3), dtype uint8.
    """
    flow = np.asarray(flow_field)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected flow shape (H, W, 2), got {flow.shape}")
    mag = np.linalg.norm(flow, axis=-1)
    if maxrad is None:
        norm = (mag - mag.min()) / ((mag.max() - mag.min()) + EPS)
    else:
        norm = np.clip(mag / (maxrad + EPS), 0.0, 1.0)
    rgb = plt.get_cmap("jet")(norm)[..., :3]
    return (rgb * 255).astype(np.uint8)


def estimator_image_pair(msg: np.ndarray, *, cap: bool = True) -> np.ndarray:
    """Preview the V1 demo's 512x512 resize and optional intensity capping.

    Reproduces intensity_capping(n=1.1) with NumPy for display, without
    running the estimator. Each stage is peak-normalized by image_pair.
    """
    pair = cv2.resize(msg, (512, 512), interpolation=cv2.INTER_LINEAR)
    pair = pair.astype(np.float32)
    if cap:
        limit = np.median(pair, axis=(0, 1), keepdims=True) + 1.1 * np.std(
            pair, axis=(0, 1), keepdims=True
        )
        pair = np.minimum(pair, limit)
    return image_pair(pair)


def image_pair(msg: np.ndarray) -> np.ndarray:
    """Lay a PIV image pair (H, W, 2) side by side as one grayscale frame.

    A single (H, W) image is returned unchanged. Output is normalised to
    uint8 so the browser shows it regardless of the source dtype/range.

    Args:
        msg: Either a single image (H, W) or an image pair (H, W, 2).

    Returns:
        Grayscale image, dtype uint8.
    """
    arr = np.asarray(msg)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = np.concatenate([arr[..., 0], arr[..., 1]], axis=1)
    elif arr.ndim != 2:
        raise ValueError(
            f"Expected image (H, W) or pair (H, W, 2), got {arr.shape}"
        )

    arr = np.maximum(arr.astype(np.float32), 0.0)
    peak = float(arr.max())
    if peak <= 0.0:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.rint((arr / peak) * 255.0).astype(np.uint8)


# Built-in transform registry. Viewer configs reference these by name; callers
# may add custom transforms by mutating this dict before launching the server.
# ``flow_viz`` serves the figure-free renderer: registry transforms run on the
# live serving path, where a matplotlib render would starve the pull loop.
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "image_pair": image_pair,
    "estimator_resize": partial(estimator_image_pair, cap=False),
    "estimator_capping": estimator_image_pair,
    "flow_viz": visualize_flow_live,
    "flow_magnitude": flow_magnitude_heatmap,
}
