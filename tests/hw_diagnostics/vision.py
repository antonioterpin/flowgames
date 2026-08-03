"""Camera (Basler) + laser PIV diagnostic.

Modes:
  default   : grab image pairs and drive the laser; optionally store frames
              (lightweight, cv2-only -- good for focusing).
  --flow    : live flow + seeding dashboard via ImagePublisher; overwrites a
              labeled composite in results/ for headless/remote viewing.
  --stop    : stop the laser and exit.

Use --detect-port to auto-detect the laser (Silicon Labs CP2104) regardless of
which /dev/ttyUSB it enumerated as; the detected port is used by both the
plain grab mode and the --flow publisher.

Example usage:
    GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock \
        uv run python -m tests.hw_diagnostics.vision \
        --store-viz 10 --detect-port
    GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock \
        uv run --extra dev python -m tests.hw_diagnostics.vision \
        --flow --save-files --detect-port
    GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock \
        uv run python -m tests.hw_diagnostics.vision --stop \
        --detect-port
"""

from __future__ import annotations

import os

# Disable jax GPU pre-allocation before importing jax (via the publisher in
# --flow mode) so the GPU can be shared with other clients.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import goggles as gg
import numpy as np

from flowgames.logging import attach_console
from flowgames.utils import EPS, figure_to_numpy
from flowgames.vision.camera import (
    TriggeredCameraConfig,
    get_camera_config_from_dict,
)
from flowgames.vision.hw import Laser, LaserStatus, OptolutionCamera

try:  # matplotlib only needed for --flow / --visualize (the `dev` extra)
    import matplotlib

    matplotlib.use("Agg")  # headless: write files, never open a display
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

logger = gg.get_logger(
    "flowgames.hw_diagnostics.vision",
    scope="flowgames.hw_diagnostics.vision",
    with_metrics=True,
)

CONFIG_PATH = "tests/hw_diagnostics/configs/vision.yaml"
STORE_DIR = Path("results/viz/hw_vision_flow_debug")
GRAB_STORE_DIR = "results/viz/debug_vision"
MAX_RADIUS = 2.5
LOOP_PERIOD_S = 0.5


def _require_matplotlib():
    """Return pyplot or fail if the optional dependency is unavailable."""
    if plt is None:
        raise RuntimeError(
            "This mode needs matplotlib; install the 'dev' extra "
            "(uv run --extra dev ...)."
        )
    return plt


def detect_laser_port(config: dict[str, Any]) -> None:
    """Auto-detect the laser port and pin it in the camera config."""
    ports = Laser.detect_port()
    if not ports:
        logger.error("No responding laser detected on any USB port.")
        raise SystemExit(1)
    cam = config["camera_config"]
    cam["laser_port"] = ports[0]
    cam["detect_laser_port"] = False  # already resolved
    logger.info(f"Detected laser on port: {ports[0]}")


def visualize_flow(
    flow_field: np.ndarray, step: int = 8, cmap: str = "RdBu"
) -> Any:
    """Render a flow field as vorticity + quiver; returns a figure."""
    plot = _require_matplotlib()
    u = flow_field[..., 0]
    v = flow_field[..., 1]
    height, width = u.shape
    vorticity = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    mag = float(np.max(np.abs(vorticity))) + EPS
    y, x = np.mgrid[0:height, 0:width]

    fig, ax = plot.subplots(figsize=(7, 7))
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
    ax.set_title("Flow field and vorticity")
    plot.tight_layout()
    return fig


def flow_magnitude_heatmap(
    flow: np.ndarray, maxrad: float | None = None
) -> np.ndarray:
    """Convert flow magnitude to an RGB heatmap (blue low -> red high)."""
    plot = _require_matplotlib()
    mag = np.linalg.norm(flow, axis=-1)
    maxrad = float(np.max(mag) + EPS) if maxrad is None else maxrad
    norm = np.clip(mag / (maxrad + EPS), 0.0, 1.0)
    rgb = plot.get_cmap("jet")(norm)[..., :3]
    return (rgb * 255).astype(np.uint8)


def _save_gray(path: str, image: np.ndarray) -> None:
    """Save a grayscale image as 8-bit PNG (headless, no display)."""
    cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))


def run_stop(config: dict[str, Any]) -> None:
    """Send a single DISABLE command to the laser and exit (no camera)."""
    cam = config["camera_config"]
    laser = Laser(
        cam["laser_port"],
        cam["laser_name"],
        cam["laser_baud_rate"],
    )
    laser.send_command(
        freq=cam["laser_freq"],
        ener_percent=cam["laser_ener_percent"],
        interf=cam["laser_interf"],
        status=LaserStatus.DISABLE,
    )
    laser.close()
    logger.info("Laser stopped.")


def run_grab(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Grab image pairs with the laser on; optionally store frames to disk."""
    # The camera owns its laser: creating it and calling start() resolves the
    # port, opens it, and enables illumination.
    camera_config = get_camera_config_from_dict(config["camera_config"])
    assert isinstance(
        camera_config, TriggeredCameraConfig
    ), "OptolutionCamera requires a TriggeredCameraConfig."
    camera = OptolutionCamera(config=camera_config)
    camera.start()

    if args.store_viz > 0:
        os.makedirs(GRAB_STORE_DIR, exist_ok=True)

    frame_count = 0
    n_viz = 0
    start = time.perf_counter()
    with gg.GracefulShutdown() as g:
        while not g.stop:
            img, img2 = camera.grab_image(), camera.grab_image()
            if img is None or img2 is None:
                logger.warning(
                    "Received None image -- the camera could not deliver a "
                    "frame in time (USB3 cable bandwidth or the loop is too "
                    "slow). This should not happen."
                )
                continue

            frame_count += 1
            if time.perf_counter() - start > 1:
                logger.info(f"FPS: {frame_count}")
                start = time.perf_counter()
                frame_count = 0

            if n_viz < args.store_viz:
                _save_gray(f"{GRAB_STORE_DIR}/{n_viz}_1.png", img)
                _save_gray(f"{GRAB_STORE_DIR}/{n_viz}_2.png", img2)
                n_viz += 1

    logger.info("Shutting down PIV system.")
    camera.close()


def _build_network_config():
    """Build a minimal TinyROS config required by ImagePublisher."""
    from tinyros import TinyNetworkConfig

    return TinyNetworkConfig.load_from_config(
        config={
            "nodes": {"vision_hw_debug": {"port": 9781, "host": "localhost"}},
            "connections": {},
        }
    )


def _build_publisher_config(config: dict[str, Any]) -> dict[str, Any]:
    """Augment the camera config with the fields ImagePublisher needs."""
    camera_cfg = config["camera_config"]
    config["name"] = "vision_hw_debug"
    config["command_topic"] = "/vision/command"
    config["info_topic"] = "/info"
    config["first_episode_number"] = 0
    config["flow_width"] = 64
    config["flow_height"] = 64
    config["ff_estimator_config"] = (
        "tests/hw_diagnostics/configs/flow_estimator.yaml"
    )
    config["seeding_estimator_config"] = (
        "tests/hw_diagnostics/configs/seeding_estimator.yaml"
    )
    config["seeding_input_width"] = int(camera_cfg["image_width"])
    config["seeding_input_height"] = int(camera_cfg["image_height"])
    return config


def _save_dashboard(
    *,
    image1: np.ndarray,
    flow_heatmap: np.ndarray,
    flow_viz: np.ndarray,
    seeding_density: float,
    max_flow: float,
) -> None:
    """Overwrite a labeled composite dashboard for headless/remote viewing."""
    plot = _require_matplotlib()
    os.makedirs(STORE_DIR, exist_ok=True)
    _save_gray(str(STORE_DIR / "image_latest.png"), image1)
    fig, axes = plot.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(image1, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Image")
    axes[1].imshow(flow_heatmap)
    axes[1].set_title(f"Flow heatmap (maxrad={MAX_RADIUS:.2f})")
    axes[2].imshow(flow_viz)
    axes[2].set_title("Flow viz (vorticity + quiver)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"seeding_density={seeding_density:.5f} max_flow={max_flow:.5f}"
    )
    fig.tight_layout()
    fig.savefig(STORE_DIR / "dashboard_latest.png", dpi=120)
    plot.close(fig)


def run_flow(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Run the live flow + seeding dashboard via ImagePublisher."""
    plot = _require_matplotlib()
    import jax

    from flowgames.vision.publisher import ImagePublisher

    config = _build_publisher_config(config)
    publisher = ImagePublisher(
        name=config["name"],
        network_config=_build_network_config(),
        config=config,
        pub_images=False,
        pub_flow=True,
        pub_seeding_density=True,
        autostart=True,
        key=jax.random.PRNGKey(0),
    )

    logger.info(f"Live flow dashboard; writing to {STORE_DIR.resolve()}")
    time.sleep(2)  # let the publisher initialize and grab first images
    try:
        with gg.GracefulShutdown() as g:
            while not g.stop:
                loop_start = time.perf_counter()
                image1, image2 = publisher.get_images()
                if image1 is None or image2 is None:
                    logger.warning(
                        "Received None image (USB3 cable or processing too "
                        "slow); skipping loop -- this should not happen."
                    )
                    time.sleep(LOOP_PERIOD_S)
                    continue

                img1 = np.asarray(image1)
                i1 = jax.device_put(img1.astype(np.float32))
                i2 = jax.device_put(np.asarray(image2).astype(np.float32))

                flow = np.asarray(publisher.compute_flow(i1, i2))
                seeding = float(
                    np.asarray(
                        publisher.compute_seeding_density(i1, i2)
                    ).reshape(-1)[0]
                )
                max_flow = float(np.max(np.linalg.norm(flow, axis=-1)))
                logger.info(
                    f"seeding_density={seeding:.6f} max_flow={max_flow:.6f}"
                )

                heatmap = flow_magnitude_heatmap(flow, maxrad=MAX_RADIUS)
                fig = visualize_flow(flow)
                viz = figure_to_numpy(fig)
                plot.close(fig)
                _save_dashboard(
                    image1=img1,
                    flow_heatmap=heatmap,
                    flow_viz=viz,
                    seeding_density=seeding,
                    max_flow=max_flow,
                )

                sleep_s = LOOP_PERIOD_S - (time.perf_counter() - loop_start)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        publisher.stop()
        logger.info("Live flow dashboard stopped.")
        gg.finish()


def main() -> None:
    """Parse arguments and dispatch to the selected camera mode."""
    # Attached here, not at import: the unit tests import this module for its
    # plotting helpers and must not spin up the goggles transport.
    attach_console()

    parser = argparse.ArgumentParser(
        description="Camera (Basler) + laser PIV diagnostic."
    )
    parser.add_argument(
        "--flow",
        action="store_true",
        help="Run the live flow + seeding dashboard (saves to results/).",
    )
    parser.add_argument(
        "--stop", action="store_true", help="Stop the laser and exit."
    )
    parser.add_argument(
        "--store-viz",
        type=int,
        default=0,
        help="Grab mode: store this many image pairs to results/.",
    )
    parser.add_argument(
        "--save-files",
        action="store_true",
        help="Flow mode: overwrite the dashboard composite (headless).",
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Auto-detect the laser serial port (overrides config).",
    )
    args = parser.parse_args()

    config = gg.load_configuration(CONFIG_PATH)
    if args.detect_port:
        detect_laser_port(config)

    if args.stop:
        run_stop(config)
    elif args.flow:
        run_flow(config, args)
    else:
        run_grab(config, args)


if __name__ == "__main__":
    main()
