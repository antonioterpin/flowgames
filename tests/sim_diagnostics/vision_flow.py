"""Sim-mode PIV verification (headless, file-based output).

Generates a synthetic particle-image pair from a *known* flow field with the
simulated camera (synthpix), reconstructs the flow with the flowgym
estimator, and writes every artifact to ``results/`` so it can be inspected
remotely (no GUI / display needed):

- ``image1.png`` / ``image2.png`` -- the generated PIV pair
- ``flow_known.npy`` / ``flow_estimated.npy`` -- raw flow fields
- ``flow_estimated_viz.png`` -- vorticity + quiver overlay
- ``flow_estimated_mag.png`` -- flow-magnitude heatmap
- ``metrics.json`` -- known-vs-estimated comparison

The image size and the estimator output flow shape are both read from the
config (``--config``); the flow shape follows the estimator's ``resize_flow``
postprocess (else the full image resolution). Flow visualization reuses the
feat-canbus ``visualize_flow`` / ``flow_magnitude_heatmap`` helpers, rendered
to arrays via ``flowgames.utils.figure_to_numpy`` and saved with OpenCV.

Example:
    GOGGLES_SOCKET=/run/user/$UID/gg-8300.sock \
        uv run python -m tests.sim_diagnostics.vision_flow \
        --config tests/sim_diagnostics/configs/vision_sim.yaml
"""

from __future__ import annotations

import os

# Disable jax GPU memory pre-allocation BEFORE importing anything that imports
# jax (goggles, flowgym, synthpix, ...). Otherwise jax grabs ~75% of VRAM on
# first use and the GPU cannot be shared with other clients / processes.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json

import cv2
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")  # headless: render to buffers, never to a display

import goggles as gg
import matplotlib.pyplot as plt
import numpy as np
from flowgym.make import make_estimator
from matplotlib.figure import Figure

from flowgames.logging import (
    create_component_loggers,
    set_loggers,
)
from flowgames.utils import EPS, figure_to_numpy
from flowgames.vision.camera import CameraConfig
from flowgames.vision.sim.synthpix import CameraSim

DEFAULT_CONFIG = "tests/sim_diagnostics/configs/vision_sim.yaml"


def flow_shape_from_config(
    image_shape: tuple[int, int], estimator_config: dict
) -> tuple[int, int]:
    """Derive the estimator's output flow (H, W) from its config.

    Mirrors the publisher: the final grid is set by a ``resize_flow``
    postprocess if present (it has precedence), else a ``resize_image``
    preprocess, else the full image resolution.

    Args:
        image_shape: Input image (H, W).
        estimator_config: The estimator config block.

    Returns:
        The output flow shape (H, W).
    """
    cfg = estimator_config.get("config", {})
    for step in cfg.get("postprocess", []):
        if step.get("name") == "resize_flow":
            return int(step["target_height"]), int(step["target_width"])
    for step in cfg.get("preprocess", []):
        if step.get("name") == "resize_image":
            return int(step["target_height"]), int(step["target_width"])
    return image_shape


def build_flow_estimator(
    image_shape: tuple[int, int],
    flow_shape: tuple[int, int],
    estimator_config: dict,
    *,
    seed: int = 0,
):
    """Build the flowgym flow estimator at the configured shapes.

    Args:
        image_shape: Input image (H, W).
        flow_shape: Output flow (H, W).
        estimator_config: The flowgym estimator config.
        seed: PRNG seed for state initialization.

    Returns:
        ``(step_fn, make_state)`` where ``make_state(img1)`` creates the
        estimator state and ``step_fn(img1, img2, state)`` returns the flow of
        shape (flow_H, flow_W, 2). Both images are jax arrays (1, H, W).
    """
    h, w = image_shape
    fh, fw = flow_shape
    trained_state, create_state_fn, compute_estimate_fn, model = make_estimator(
        estimator_config,
        image_shape=(1, h, w),
        estimate_shape=(1, fh, fw, 2),
    )
    if create_state_fn is None:
        raise RuntimeError("flowgym failed to build the estimator.")
    key = jax.random.PRNGKey(seed)
    jit = bool(estimator_config.get("config", {}).get("jit", True))

    def make_state(img1: jnp.ndarray) -> dict:
        return create_state_fn(img1, key)

    def _step(img1: jnp.ndarray, img2: jnp.ndarray, state: dict):
        for preprocess in model.preprocessing_steps:
            img1 = preprocess(img1)
        state = {**state, "images": state["images"].at[:, -1, ...].set(img1)}
        next_state, _ = compute_estimate_fn(img2, state, trained_state)
        return next_state["estimates"][:, -1][0]

    return (jax.jit(_step) if jit else _step), make_state


def make_known_flow(
    shape: tuple[int, int], kind: str, shift: float
) -> np.ndarray:
    """Build a known flow field of shape (H, W, 2).

    Args:
        shape: Flow field (H, W).
        kind: ``"uniform"`` (constant shift in x) or ``"vortex"``.
        shift: Displacement magnitude in pixels.

    Returns:
        Flow field (H, W, 2), dtype float32.
    """
    h, w = shape
    flow = np.zeros((h, w, 2), dtype=np.float32)
    if kind == "uniform":
        flow[..., 0] = shift
        return flow
    if kind == "vortex":
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = h / 2.0, w / 2.0
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) + EPS
        envelope = shift * np.exp(-(r**2) / (2 * (min(h, w) / 6.0) ** 2))
        flow[..., 0] = -(y - cy) / r * envelope
        flow[..., 1] = (x - cx) / r * envelope
        return flow
    raise ValueError(f"Unknown flow kind: {kind}")


def visualize_flow(
    flow_field: np.ndarray, step: int = 8, cmap: str = "RdBu"
) -> Figure:
    """Visualize a flow field with a vorticity background and quiver overlay.

    Args:
        flow_field: Flow field (H, W, 2) with u and v components.
        step: Step size for the quiver overlay.
        cmap: Colormap for the vorticity background.

    Returns:
        The matplotlib figure containing the plot.
    """
    u = flow_field[..., 0]
    v = flow_field[..., 1]
    height, width = u.shape
    vorticity = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    mag = float(np.max(np.abs(vorticity))) + EPS
    y, x = np.mgrid[0:height, 0:width]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(
        vorticity,
        origin="lower",
        cmap=cmap,
        vmin=-mag,
        vmax=mag,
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
    ax.set_title("Estimated flow + vorticity")
    plt.tight_layout()
    return fig


def flow_magnitude_heatmap(flow: np.ndarray) -> np.ndarray:
    """Convert flow magnitude to an RGB heatmap (blue low -> red high).

    Args:
        flow: Optical flow field (H, W, 2).

    Returns:
        RGB image (H, W, 3), dtype uint8.
    """
    mag = np.linalg.norm(flow, axis=-1)
    norm = (mag - mag.min()) / ((mag.max() - mag.min()) + EPS)
    rgb = plt.get_cmap("jet")(norm)[..., :3]
    return (rgb * 255).astype(np.uint8)


def _save_gray(path: str, image: np.ndarray) -> None:
    """Save a grayscale image as an 8-bit PNG."""
    cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))


def _save_rgb(path: str, rgb: np.ndarray) -> None:
    """Save an RGB uint8 image as PNG (converting to OpenCV's BGR)."""
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _resize_flow(flow: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a flow field to the target (H, W) grid."""
    h, w = shape
    return cv2.resize(flow, (w, h), interpolation=cv2.INTER_AREA)


def _metrics(known: np.ndarray, estimated: np.ndarray) -> dict:
    """Compare known and estimated flow fields at the estimated grid."""
    known_r = _resize_flow(known, estimated.shape[:2])
    epe = float(np.mean(np.linalg.norm(estimated - known_r, axis=-1)))
    corr = float(np.corrcoef(known_r.ravel(), estimated.ravel())[0, 1])
    return {
        "endpoint_error_px": epe,
        "correlation": corr,
        "known_mean_uv": [
            float(known_r[..., 0].mean()),
            float(known_r[..., 1].mean()),
        ],
        "estimated_mean_uv": [
            float(estimated[..., 0].mean()),
            float(estimated[..., 1].mean()),
        ],
    }


def main() -> None:
    """Run the sim PIV + flow-reconstruction verification."""
    parser = argparse.ArgumentParser(
        description="Sim PIV flow reconstruction (saves to results/)."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default="results/sim_vision_flow")
    args = parser.parse_args()

    logger = gg.get_logger(
        "flowgames.sim_diagnostics.vision_flow",
        scope="flowgames.sim_diagnostics.vision_flow",
        with_metrics=True,
    )
    gg.attach(
        gg.ConsoleHandler(name="flowgames.console", level=gg.INFO),
        scopes=["flowgames"],
    )
    general, episodic = create_component_loggers(
        name="sim_vision_flow", first_episode_number=0
    )
    set_loggers(general, episodic)

    cfg = gg.load_configuration(args.config)
    camera_cfg = cfg["camera"]
    image_shape = tuple(camera_cfg["image_shape"])
    estimator_config = cfg["ff_estimator_config"]
    flow_shape = flow_shape_from_config(image_shape, estimator_config)
    logger.info(f"image_shape={image_shape}, flow_shape={flow_shape}")

    os.makedirs(args.out, exist_ok=True)

    # 1. Simulated camera: known flow -> PIV image pair.
    camera = CameraSim(
        CameraConfig(
            camera_model="optolution",
            image_width=image_shape[1],
            image_height=image_shape[0],
            sim_config=dict(camera_cfg),
        )
    )
    known_flow = make_known_flow(
        image_shape, cfg["known_flow"]["kind"], cfg["known_flow"]["shift"]
    )
    camera.set_flow_field(known_flow)
    img1 = camera.grab_image()
    img2 = camera.grab_image()
    camera.close()
    _save_gray(os.path.join(args.out, "image1.png"), img1)
    _save_gray(os.path.join(args.out, "image2.png"), img2)
    logger.info(f"Saved PIV pair ({img1.shape}) to {args.out}")

    # 2. Reconstruct the flow with the estimator.
    step_fn, make_state = build_flow_estimator(
        image_shape,
        flow_shape,
        estimator_config,
        seed=int(camera_cfg.get("seed", 0)),
    )
    i1 = jnp.asarray(img1, dtype=jnp.float32)[jnp.newaxis, ...]
    i2 = jnp.asarray(img2, dtype=jnp.float32)[jnp.newaxis, ...]
    state = make_state(i1)
    estimated_flow = np.asarray(step_fn(i1, i2, state))

    # 3. Save flow artifacts for remote inspection.
    np.save(os.path.join(args.out, "flow_known.npy"), known_flow)
    np.save(os.path.join(args.out, "flow_estimated.npy"), estimated_flow)
    fig = visualize_flow(estimated_flow)
    _save_rgb(
        os.path.join(args.out, "flow_estimated_viz.png"), figure_to_numpy(fig)
    )
    plt.close(fig)
    _save_rgb(
        os.path.join(args.out, "flow_estimated_mag.png"),
        flow_magnitude_heatmap(estimated_flow),
    )

    # 4. Metrics.
    metrics = _metrics(known_flow, estimated_flow)
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info(f"Flow reconstruction metrics: {metrics}")
    logger.info(f"All artifacts written to {args.out}")
    gg.finish()


if __name__ == "__main__":
    main()
