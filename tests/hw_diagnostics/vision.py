"""Module to test the PIV system.

When visualization is enabled, it's normal to occasionally receive None images.
This occurs due to buffering delays as the image buffer fills up.

Example Usage:
    >>>  GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m tests.hw_diagnostics.vision --visualize
    >>>  GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m tests.hw_diagnostics.vision --store-viz 10
"""

import argparse
import os
import time

import cv2
import goggles as gg
import numpy as np

try:  # live --visualize is optional (needs a display + the `dev` extra)
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from flowgames.vision.camera import CameraConfig
from flowgames.vision.hw import Laser, LaserStatus, OptolutionCamera

logger = gg.get_logger(
    "flowgames.hw_diagnostics.vision",
    scope="flowgames.hw_diagnostics.vision",
    with_metrics=True,
)

gg.attach(
    gg.ConsoleHandler(
        name="flowgames.console",
        level=gg.INFO,
    ),
    scopes=["flowgames"],
)


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop the laser.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize the captured images.",
    )
    parser.add_argument(
        "--store-viz",
        type=int,
        default=0,
        help="Store a number of visualizations.",
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Auto-detect the laser serial port (overrides config).",
    )
    args = parser.parse_args()

    config = gg.load_configuration("tests/hw_diagnostics/configs/vision.yaml")

    if args.detect_port:
        ports = Laser.detect_port()
        if not ports:
            logger.error("No responding laser detected on any USB port.")
            raise SystemExit(1)
        config["laser_port"] = ports[0]
        logger.info(f"Detected laser on port: {ports[0]}")

    # Create a new instance of the laser class
    laser = Laser(
        config["laser_port"],
        config["laser_name"],
        config["laser_baud_rate"],
    )

    # Send the command to the laser
    laser.send_command(
        freq=config["laser_freq"],
        ener_percent=config["laser_ener_percent"],
        interf=config["laser_interf"],
        status=LaserStatus.DISABLE if args.stop else LaserStatus.ENABLE,
    )

    if args.stop:
        laser.close()
        logger.info("Laser stopped.")
        exit()

    camera_config = config["camera_config"]

    # Start receiving images
    camera = OptolutionCamera(config=CameraConfig.from_config(camera_config))

    # Set up Matplotlib
    if args.visualize:
        if plt is None:
            raise RuntimeError(
                "--visualize requires matplotlib; install the 'dev' extra "
                "(uv sync --extra dev)."
            )
        plt.ion()
        fig, axes = plt.subplots(figsize=(10, 5))
        img_plot = axes.imshow(
            np.zeros(
                (camera_config["image_height"], camera_config["image_width"])
            ),
            cmap="gray",
        )
        axes.set_title("Image")
        plt.tight_layout()

    frame_count: int = 0
    n_viz = 0
    if args.store_viz > 0:
        store_viz_folder = "results/viz/debug_vision"
        os.makedirs(store_viz_folder, exist_ok=True)
    start = time.time()
    with gg.GracefulShutdown() as g:
        while not g.stop:
            # Fetch images from the camera
            img, img2 = camera.grab_image(), camera.grab_image()

            # Handle case where images are None
            if img is None or img2 is None:
                logger.warning("Received None image from camera.")
                continue

            frame_count += 1
            if time.time() - start > 1:
                logger.info(f"FPS: {frame_count}")
                start = time.time()
                frame_count = 0

            if args.visualize:
                # Update plot with new images
                img_plot.set_data(img)
                img_plot.set_clim(vmin=0, vmax=255)

                # Force a redraw
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(0.01)  # Allow visualization to update

            if n_viz < args.store_viz:
                # Save the pair headlessly (no display needed) for remote
                # inspection.
                cv2.imwrite(
                    f"{store_viz_folder}/{n_viz}_1.png",
                    np.clip(img, 0, 255).astype(np.uint8),
                )
                cv2.imwrite(
                    f"{store_viz_folder}/{n_viz}_2.png",
                    np.clip(img2, 0, 255).astype(np.uint8),
                )
                n_viz += 1

    if args.visualize:
        plt.ioff()
        plt.close()

    logger.info("Shutting down PIV system.")
    laser.close()
    camera.close()
    logger.info("PIV system shut down.")
