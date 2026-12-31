"""Camera (Basler) + laser PIV diagnostic.

Modes:
  default   : grab image pairs and drive the laser; optionally store frames
              (lightweight, cv2-only -- good for focusing).
  --flow    : live flow + seeding dashboard via ImagePublisher; overwrites a
              labeled composite in results/ for headless/remote viewing.
  --seeding : estimate visible particle density from a finite set of pairs.
  --preview : compare rectified and preprocessed images in a browser.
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
        --flow --detect-port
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
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import goggles as gg
import jax
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template
from tinyros import TinyNetworkConfig
from werkzeug.serving import make_server

from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from flowgames.vision.camera import (
    TriggeredCameraConfig,
    get_camera_config_from_dict,
)
from flowgames.vision.optolution.hw.camera import OptolutionCamera
from flowgames.vision.optolution.hw.laser import Laser, LaserStatus
from flowgames.vision.particle_detection import detect_visible_particles
from tests.hw_diagnostics._harness import (
    default_config_path,
    load_local_config,
    save_gray,
)

try:  # matplotlib only needed for --flow / --visualize (the `dev` extra)
    import matplotlib

    matplotlib.use("Agg")  # headless: write files, never open a display
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

logger = gg.get_logger(
    "flowgames.hw_diagnostics.vision",
    scope="flowgames.hw_diagnostics",
    with_metrics=True,
)

DEFAULT_CONFIG = default_config_path(
    __file__,
    "..",
    "..",
    "src",
    "experiments",
    "shared",
    "configs",
    "camera_optolution.yaml",
)
STORE_DIR = Path("results/viz/hw_vision_flow_debug")
GRAB_STORE_DIR = "results/viz/debug_vision"
SEEDING_STORE_DIR = Path("results/viz/hw_vision_seeding_debug")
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


def _camera_config(config: dict[str, Any]) -> TriggeredCameraConfig:
    """Resolve the hardware camera settings for direct acquisition."""
    camera_config = get_camera_config_from_dict(config["camera_config"])
    assert isinstance(
        camera_config, TriggeredCameraConfig
    ), "OptolutionCamera requires a TriggeredCameraConfig."
    return camera_config


def run_grab(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Grab image pairs with the laser on; optionally store frames to disk."""
    camera = OptolutionCamera(config=_camera_config(config))

    # close() is what disarms the laser, so it must run on every exit path:
    # grab_image raises on a pylon timeout (and when the camera stops
    # grabbing), and that must not leave the laser on.
    try:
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
                        "Received None image -- the camera could not deliver "
                        "a frame in time (USB3 cable bandwidth or the loop is "
                        "too slow). This should not happen."
                    )
                    continue

                frame_count += 1
                if time.perf_counter() - start > 1:
                    logger.info(f"FPS: {frame_count}")
                    start = time.perf_counter()
                    frame_count = 0

                if n_viz < args.store_viz:
                    save_gray(f"{GRAB_STORE_DIR}/{n_viz}_1.png", img)
                    save_gray(f"{GRAB_STORE_DIR}/{n_viz}_2.png", img2)
                    n_viz += 1
    finally:
        logger.info("Shutting down PIV system.")
        camera.close()


def _capture_seeding_pairs(
    config: dict[str, Any], count: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Capture consecutive pairs of camera images and close the camera.

    Args:
        config: Resolved configuration containing the Mono8 camera settings.
        count: Maximum number of image pairs to capture.

    Returns:
        Captured pairs in acquisition order, using the configured camera
        geometry. Each frame is rectified if a homography is configured.
        Fewer pairs may be returned if shutdown is requested.

    Raises:
        ValueError: If the camera pixel format is incompatible.
        RuntimeError: If the camera fails to deliver a frame.
    """
    settings = _camera_config(config)
    if settings.pixel_format != "Mono8":
        raise ValueError("Seeding diagnostic requires Mono8 acquisition.")
    pairs = []
    with gg.GracefulShutdown() as shutdown:
        camera = OptolutionCamera(config=settings)
        try:
            camera.start()
            for _ in range(count):
                if shutdown.stop:
                    break
                first = camera.grab_image()
                if first is None:
                    raise RuntimeError("Camera did not deliver a frame.")
                if shutdown.stop:
                    break
                second = camera.grab_image()
                if second is None:
                    raise RuntimeError("Camera did not deliver a frame.")
                pairs.append((first, second))
        finally:
            logger.info("Shutting down PIV system.")
            camera.close()
    return pairs


def run_seeding(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Report visible particle density and optionally save particle overlays.

    Average the two frame densities within each pair and report the median
    and 25th and 75th percentiles across pairs in particles per pixel.

    Args:
        config: Resolved camera and illumination configuration.
        args: Validated seeding options, including the maximum pair count,
            detector parameters and number of pairs to visualize.

    Raises:
        ValueError: If the camera format or detector parameters are invalid.
        RuntimeError: If the camera fails to deliver a frame.
        OSError: If an overlay cannot be saved.
    """
    pairs = _capture_seeding_pairs(config, args.pairs)
    if not pairs:
        logger.warning("No image pairs captured.")
        return

    output = None
    if args.store_viz:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = SEEDING_STORE_DIR / stamp
        output.mkdir(parents=True)
    densities = []
    for index, pair in enumerate(pairs):
        frame_densities = []
        for frame, image in enumerate(pair, start=1):
            centers = detect_visible_particles(
                image,
                background_sigma=args.background_sigma,
                peak_window=args.peak_window,
                threshold=args.threshold,
            )
            frame_densities.append(len(centers) / image.size)
            if output is not None and index < args.store_viz:
                overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                for x, y in np.rint(centers).astype(int):
                    cv2.circle(overlay, (int(x), int(y)), 3, (0, 255, 0), 1)
                path = output / f"{index:03d}_{frame}.png"
                if not cv2.imwrite(str(path), overlay):
                    raise OSError(f"Could not save {path}")
        densities.append(np.mean(frame_densities))

    q25, median, q75 = np.quantile(densities, [0.25, 0.5, 0.75])
    logger.info(
        f"Visible particle density ({len(pairs)} pairs): "
        f"median {median:.6f} particles/pixel, "
        f"IQR {q25:.6f}-{q75:.6f} particles/pixel."
    )
    if output is not None:
        logger.info(f"Particle visualizations saved to {output}")


def _build_network_config():
    """Build a minimal TinyROS config required by ImagePublisher."""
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
    config["ff_estimator_config"] = default_config_path(
        __file__, "configs", "flow_estimator.yaml"
    )
    config["seeding_estimator_config"] = default_config_path(
        __file__, "configs", "seeding_estimator.yaml"
    )
    config["seeding_input_width"] = int(
        camera_cfg.get("rectified_width") or camera_cfg["image_width"]
    )
    config["seeding_input_height"] = int(
        camera_cfg.get("rectified_height") or camera_cfg["image_height"]
    )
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
    save_gray(str(STORE_DIR / "image_latest.png"), image1)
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


def run_flow(config: dict[str, Any]) -> None:
    """Run the live flow + seeding dashboard via ImagePublisher."""
    _require_matplotlib()
    # jax reads XLA_PYTHON_CLIENT_PREALLOCATE at import, which this module
    # sets above its own imports, so it cannot be imported at module scope.
    import jax  # noqa: PLC0415

    # The transforms import matplotlib at module scope; loading them only for
    # --flow keeps the grab/stop modes usable without the dev extra.
    from flowgames.viewer.transforms import (  # noqa: PLC0415
        flow_magnitude_heatmap,
        visualize_flow,
    )

    # ImagePublisher imports JAX, so it loads on the --flow path only.
    from flowgames.vision.publisher import ImagePublisher  # noqa: PLC0415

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
                viz = visualize_flow(flow, vorticity_clip=None)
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


def load_preprocess(
    path: Path,
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Build configured image transforms on CPU, without an estimator."""
    config = gg.load_configuration(str(path))
    inner = config.get("config", {})
    if not isinstance(inner, dict):
        raise ValueError("Estimator config must contain a config mapping.")
    steps = inner.get("preprocess", [])
    if not isinstance(steps, list) or any(
        not isinstance(step, dict) or "name" not in step for step in steps
    ):
        raise ValueError("config.preprocess must be a list of named stages.")
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        # FlowGym creates JAX arrays at import time. Place them on CPU.
        from flowgym.common.preprocess import (  # noqa: PLC0415
            build_preprocessing_steps,
        )

        transforms = build_preprocessing_steps(steps)
    pipeline = (
        " -> ".join(
            step["name"]
            + "("
            + ", ".join(
                f"{key}={value}" for key, value in step.items() if key != "name"
            )
            + ")"
            for step in steps
        )
        or "none"
    )

    def process(rectified: np.ndarray) -> np.ndarray:
        with jax.default_device(cpu):
            data = jax.numpy.asarray(rectified, dtype=jax.numpy.float32)[None]
            for transform in transforms:
                data = transform(data)
            output = np.asarray(data[0])
        if output.ndim != 2 or not output.size or not np.isfinite(output).all():
            raise ValueError(
                "Preprocessing must return a finite grayscale image."
            )
        return output

    return process, "homography -> " + pipeline


def image_for_display(data: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """Map pixels to display bytes without changing processing values."""
    img = np.asarray(data, dtype=np.float32)
    return np.clip(np.rint(img * gain), 0, 255).astype(np.uint8)


def encode_png(array: np.ndarray) -> bytes:
    """Encode one preview image, rejecting failed writes."""
    success, buffer = cv2.imencode(".png", array)
    if not success:
        raise RuntimeError("Could not encode preview PNG.")
    return buffer.tobytes()


def statistics(data: np.ndarray) -> dict[str, Any]:
    """Summarize unscaled pixel values."""
    return {
        "shape": list(data.shape),
        "mean": round(float(np.mean(data)), 3),
        "positive_pct": round(float(100 * np.mean(data > 0)), 3),
        "p99": round(float(np.percentile(data, 99)), 3),
        "max": round(float(np.max(data)), 3),
    }


def histogram_png(rectified: np.ndarray, processed: np.ndarray) -> bytes:
    """Draw separate log-count intensity curves on a common pixel scale."""
    width, height = 850, 270
    canvas = np.full((height, width, 3), 245, np.uint8)
    axes_x, axes_y = 48, 225
    plot_w, plot_h = 780, 183
    cv2.rectangle(
        canvas,
        (axes_x, axes_y - plot_h),
        (axes_x + plot_w, axes_y),
        (150, 150, 150),
        1,
    )
    for label, image, color in (
        ("RECTIFIED", rectified, (220, 120, 30)),
        ("PREPROCESSED", processed, (30, 100, 205)),
    ):
        buckets = np.bincount(
            np.clip(np.rint(image), 0, 255).astype(np.uint8).ravel(),
            minlength=256,
        )
        values = np.log1p(buckets.astype(float))
        scale = max(1.0, float(values.max()))
        # Individual histogram axes on same normalized log-count height.
        coords = np.stack(
            (
                axes_x + np.arange(256) * (plot_w / 255.0),
                axes_y - np.rint(values / scale * plot_h),
            ),
            axis=1,
        ).astype(np.int32)
        cv2.polylines(canvas, [coords], False, color, 2, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (430 if label == "RECTIFIED" else 570, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    for text, position, size in [
        ("0", (axes_x - 5, 245), 0.45),
        ("255", (axes_x + plot_w - 27, 245), 0.45),
        ("Intensity (0-255), log counts / image", (48, 18), 0.52),
    ]:
        cv2.putText(
            canvas,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            (40, 40, 40),
            1,
        )
    return encode_png(canvas)


class PreviewState:
    """Share frame results between acquisition and browser requests."""

    def __init__(
        self,
        output_dir: Path,
        reference: Path | None,
        gain: float,
        pipeline: str,
    ) -> None:
        """Initialize storage, display settings, and the optional reference."""
        self.lock = threading.Lock()
        self.images: dict[str, bytes] = {}
        self.stats: dict[str, Any] = {"frames": 0, "dropped_frames": 0}
        self.latest: tuple[np.ndarray, np.ndarray] | None = None
        self.output_dir, self.gain, self.pipeline = output_dir, gain, pipeline
        if reference is not None:
            original = cv2.imread(str(reference), cv2.IMREAD_UNCHANGED)
            if original is None or original.ndim != 2:
                raise ValueError("Reference must be a grayscale image file.")
            self.images["reference"] = encode_png(
                image_for_display(original, gain)
            )

    def update(self, rectified: np.ndarray, processed: np.ndarray) -> None:
        """Publish a complete preview without holding locks during encoding."""
        images = {
            "rectified": encode_png(image_for_display(rectified, self.gain)),
            "processed": encode_png(image_for_display(processed, self.gain)),
            "hist": histogram_png(rectified, processed),
        }
        stats = {
            "rectified": statistics(rectified),
            "processed": statistics(processed),
        }
        with self.lock:
            self.images.update(images)
            self.stats.update(stats, frames=self.stats["frames"] + 1)
            self.latest = (rectified, processed)

    def save(self) -> str:
        """Save original pixels and a display image; report failed writes."""
        with self.lock:
            latest = self.latest
        if latest is None:
            return "No frame received yet."
        rectified, processed = latest
        prefix = self.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix, image in [
            ("rectified", rectified),
            ("preprocessed_display", image_for_display(processed)),
        ]:
            if not cv2.imwrite(f"{prefix}_{suffix}.png", image):
                raise OSError("Could not save snapshot image.")
        np.save(f"{prefix}_preprocessed.npy", processed)
        return str(prefix)


def create_preview_app(state: PreviewState) -> Flask:
    """Serve the preview, snapshots, and statistics using shared frame state."""
    app = Flask(__name__)

    @app.after_request
    def headers(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    def home() -> str:
        return render_template(
            "vision_preview.html",
            gain=state.gain,
            pipeline=state.pipeline,
            reference="reference" in state.images,
        )

    @app.get("/stats.json")
    def stats() -> Response:
        with state.lock:
            return jsonify(state.stats)

    @app.get("/<name>.png")
    def image(name: str) -> Response:
        if name not in {"rectified", "processed", "hist", "reference"}:
            abort(404)
        with state.lock:
            data = state.images.get(name)
        if data is None:
            abort(503, "Waiting for frames")
        return Response(data, mimetype="image/png")

    @app.post("/snapshot")
    def snapshot() -> str:
        return state.save()

    return app


def run_preview(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Serve a comparison of rectified and preprocessed camera frames."""
    settings = _camera_config(config)
    if not settings.triggered_mode or settings.pixel_format != "Mono8":
        raise ValueError("Preview requires triggered Mono8 acquisition.")
    homography = np.asarray(settings.homography, dtype=np.float64)
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("Preview requires a finite 3x3 camera homography.")
    height = settings.rectified_height or settings.image_height
    width = settings.rectified_width or settings.image_width
    if height is None or width is None:
        raise ValueError("Preview requires configured image dimensions.")
    process, pipeline = load_preprocess(args.estimator_config)
    process(np.zeros((height, width), dtype=np.uint8))
    state = PreviewState(
        args.output_dir, args.reference, args.display_gain, pipeline
    )

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("Preview has no authentication. Prefer loopback.")
    with make_server(
        args.host, args.port, create_preview_app(state), threaded=True
    ) as server:
        threading.Thread(
            target=server.serve_forever, name="vision-preview-http", daemon=True
        ).start()
        try:
            logger.info(f"Preview: http://{args.host}:{server.server_port}")
            logger.info(f"Preprocess: {pipeline}")
            with gg.GracefulShutdown() as shutdown:
                camera = OptolutionCamera(config=settings)
                try:
                    camera.start()
                    next_preview = 0.0
                    while not shutdown.stop:
                        image = camera.grab_image()
                        if image is None:
                            with state.lock:
                                state.stats["dropped_frames"] += 1
                            logger.warning("Camera did not deliver a frame.")
                            continue
                        now = time.perf_counter()
                        if now >= next_preview:
                            state.update(image, process(image))
                            next_preview = now + 0.25
                finally:
                    logger.info("Shutting down PIV system.")
                    camera.close()
        finally:
            server.shutdown()


def _parse_args() -> argparse.Namespace:
    """Parse and validate the command-line options.

    Returns:
        Diagnostic options, with the visualization count resolved for
        the selected mode.
    """
    parser = argparse.ArgumentParser(
        description="Camera (Basler) + laser PIV diagnostic."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--preview",
        action="store_true",
        help="Preview preprocessing in a browser.",
    )
    modes.add_argument(
        "--flow",
        action="store_true",
        help="Run the live flow + seeding dashboard (saves to results/).",
    )
    modes.add_argument(
        "--seeding",
        action="store_true",
        help="Measure visible particle density.",
    )
    modes.add_argument(
        "--stop", action="store_true", help="Stop the laser and exit."
    )
    parser.add_argument(
        "--store-viz",
        type=int,
        nargs="?",
        default=0,
        help="Store N image pairs, or omit N in seeding mode to save all.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the vision config YAML (default: the copy next to "
        "this script, so any working directory works).",
    )
    parser.add_argument(
        "--detect-port",
        action="store_true",
        help="Auto-detect the laser serial port (overrides config).",
    )
    seeding_args = parser.add_argument_group("seeding options")
    seeding_args.add_argument(
        "--pairs",
        type=int,
        default=30,
        help="Number of image pairs to capture (default: %(default)s).",
    )
    seeding_args.add_argument(
        "--background-sigma",
        type=float,
        default=8.0,
        help="Gaussian background sigma in pixels (default: %(default)s).",
    )
    seeding_args.add_argument(
        "--peak-window",
        type=int,
        default=5,
        help="Odd side length of the local maxima window in pixels "
        "(default: %(default)s).",
    )
    seeding_args.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="Minimum contrast above the background in grayscale levels "
        "(default: %(default)s); the robust noise floor also applies.",
    )
    preview_args = parser.add_argument_group("preview options")
    preview_args.add_argument(
        "--estimator-config",
        type=Path,
        help="Estimator YAML with config.preprocess",
    )
    preview_args.add_argument("--host", default="127.0.0.1")
    preview_args.add_argument("--port", type=int, default=8797)
    preview_args.add_argument(
        "--reference", type=Path, help="Grayscale reference PNG"
    )
    preview_args.add_argument("--display-gain", type=float, default=1.0)
    preview_args.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/piv_live_filter_preview"),
    )
    args = parser.parse_args()
    _validate_args(parser, args)
    return args


def _validate_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validate mode options and resolve the visualization count.

    Args:
        parser: Parser used to report invalid command-line options.
        args: Parsed options to validate and update in place.

    Raises:
        SystemExit: If the selected mode has invalid options.
    """
    if args.seeding:
        if args.store_viz is None:
            args.store_viz = args.pairs
        if args.store_viz < 0:
            parser.error("--store-viz count must be nonnegative.")
        if args.pairs < 1:
            parser.error("--pairs must be positive.")
        if not np.isfinite(args.background_sigma) or args.background_sigma <= 0:
            parser.error("--background-sigma must be finite and positive.")
        if args.peak_window < 1 or args.peak_window % 2 == 0:
            parser.error("--peak-window must be positive and odd.")
        if not np.isfinite(args.threshold) or args.threshold < 0:
            parser.error("--threshold must be finite and nonnegative.")
    elif args.store_viz is None:
        parser.error("--store-viz requires a count outside seeding mode.")
    if args.preview:
        if args.estimator_config is None:
            parser.error("--preview requires --estimator-config.")
        if not 0 < args.display_gain <= 64 or not 0 <= args.port <= 65535:
            parser.error(
                "Require display gain in (0, 64] and port in [0, 65535]."
            )


def main() -> None:
    """Dispatch to the selected camera mode."""
    args = _parse_args()
    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`);
    # the atexit hook removes the record on every clean exit.
    track_current_process("diag:vision")
    # Flow and preview both require a calibrated homography.
    # A camera-fired LED has no laser port to require or detect.
    led = (
        load_local_config("camera_optolution", path=args.config)[
            "camera_config"
        ].get("illumination")
        == "led"
    )
    require = []
    if not args.detect_port and not led:
        require.append("camera_config.laser_port")
    if args.flow or args.preview:
        require.append("camera_config.homography")
    config = load_local_config(
        "camera_optolution", path=args.config, require=require
    )
    if args.detect_port and not led:
        detect_laser_port(config)

    if args.stop:
        run_stop(config)
    elif args.flow:
        run_flow(config)
    elif args.preview:
        run_preview(config, args)
    elif args.seeding:
        run_seeding(config, args)
    else:
        run_grab(config, args)


if __name__ == "__main__":
    main()
