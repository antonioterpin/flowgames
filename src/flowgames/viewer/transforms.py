"""Frame transforms for the viewer.

Each transform maps a raw bus message (numpy array) to an RGB/grayscale image
the browser can show. They are deliberately dependency-light (numpy +
matplotlib, headless) so the viewer process never needs JAX or a GPU.

The registry is keyed by the ``transform`` name used in a viewer config; a
stream with no ``transform`` is served as-is.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")  # headless: render to buffers, never to a display

import matplotlib.pyplot as plt
import numpy as np

from flowgames.utils import EPS, figure_to_numpy

# Vorticity is clipped to this symmetric range before colour-mapping so a few
# high-shear pixels don't wash out the rest of the field.
VORTICITY_CLIP = 0.7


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
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "image_pair": image_pair,
    "flow_viz": visualize_flow,
    "flow_magnitude": flow_magnitude_heatmap,
}
