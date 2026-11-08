#!/usr/bin/env python3
"""Preview raw camera images and configured estimator preprocessing.

Supply --estimator-config PATH and open the printed browser URL. Camera
settings include the machine-local overlay. Processing runs on CPU without
loading estimator weights. Launching enables the camera and laser; Ctrl+C
or SIGTERM closes them. Forward the preview port for remote access.
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import cv2
import goggles as gg
import jax
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template_string
from werkzeug.serving import make_server

from experiments.shared.composition import load_shared_config
from flowgames.vision.optolution.config import TriggeredCameraConfig
from flowgames.vision.utils import rectify_image


def get_camera_config() -> dict[str, Any]:
    """Load calibrated camera settings, requiring triggered Mono8 images."""
    values = load_shared_config("camera_optolution")["camera_config"]
    config = TriggeredCameraConfig.from_config(values)
    if not config.triggered_mode or config.pixel_format != "Mono8":
        raise ValueError("Preview requires triggered Mono8 acquisition.")
    return dict(values)


class CameraInUseError(RuntimeError):
    """Acquisition did not stop; closing its camera would be unsafe."""


@contextmanager
def open_camera(values: dict[str, Any]) -> Iterator[Any]:
    """Use public cleanup, with rollback for incomplete or failed closure."""
    # Hardware bindings are unnecessary for help and preprocessing checks.
    from flowgames.vision.optolution.hw.camera import (  # noqa: PLC0415
        OptolutionCamera,
    )

    # Retain the object because the constructor has no rollback.
    camera = OptolutionCamera.__new__(OptolutionCamera)
    camera.laser = None
    initialized = False
    safe_to_close = True
    try:
        camera.__init__(TriggeredCameraConfig.from_config(values))
        initialized = True
        if camera.laser is not None and camera.laser.ser is not None:
            camera.laser.ser.write_timeout = 2
        yield camera
    except CameraInUseError:
        safe_to_close = False
        raise
    finally:
        if safe_to_close:
            closed = False
            try:
                if initialized:
                    camera.close()
                    closed = True
                elif camera.laser is not None:
                    camera.laser.close()
            finally:
                if not closed:
                    # Public close skips these resources if disabling raises.
                    try:
                        if (
                            camera.laser is not None
                            and camera.laser.ser is not None
                        ):
                            camera.laser.ser.close()
                    finally:
                        if hasattr(camera, "camera"):
                            camera.camera.Close()


class FrameDropError(RuntimeError):
    """A timeout or failed frame result that acquisition can retry."""


def grab_sensor_frame(camera: Any) -> np.ndarray:
    """Copy raw pixels; the public grab_image API already rectifies them."""
    # Import the SDK only for physical acquisition.
    from pypylon import pylon  # noqa: PLC0415

    result = camera.camera.RetrieveResult(3000, pylon.TimeoutHandling_Return)
    if result is None:
        if not camera.camera.IsGrabbing():
            raise RuntimeError("Camera acquisition stopped unexpectedly.")
        raise FrameDropError("Timed out waiting for a camera frame.")
    try:
        if not result.GrabSucceeded():
            raise FrameDropError(
                f"Camera grab failed: {result.ErrorDescription}"
            )
        return np.array(result.Array, copy=True)
    finally:
        result.Release()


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
        # Transform defaults must initialize on CPU, including during import.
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


def rectify(
    raw: np.ndarray,
    values: dict[str, Any],
    *,
    float_rectification: bool = False,
) -> np.ndarray:
    """Rectify the sensor ROI before estimator preprocessing."""
    H = values.get("homography")
    if H is None:
        raise RuntimeError(
            "Camera homography is missing from local camera configuration."
        )
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise RuntimeError("Invalid 3x3 camera homography.")
    target_w = int(values.get("rectified_width") or values["image_width"])
    target_h = int(values.get("rectified_height") or values["image_height"])
    if target_w <= 0 or target_h <= 0:
        raise RuntimeError("Rectified image dimensions must be positive.")
    source = raw.astype(np.float32) if float_rectification else raw
    return rectify_image(source, H, (target_w, target_h))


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


def histogram_png(raw: np.ndarray, processed: np.ndarray) -> bytes:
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
        ("RAW", raw, (220, 120, 30)),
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
            (430 if label == "RAW" else 570, 24),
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


HTML = """<!doctype html>
<html><head><meta charset="utf-8">
<title>Camera preprocessing preview</title>
<style>
body {background:#15191f; color:#e9edf2; font:15px system-ui; margin:20px}
h1 {font-size:24px; margin:0 0 6px}
.small {color:#a9b5c2}
.grid {display:grid; grid-template-columns:1fr 1fr; gap:15px}
.panel {background:#252c34; padding:12px; border-radius:7px; min-width:0}
.viewport {overflow:auto; max-height:65vh; background:#000}
.viewport img {width:100%; image-rendering:pixelated; cursor:zoom-in}
.viewport img.zoom {width:220%; max-width:none; cursor:zoom-out}
.stats {font:13px monospace; color:#c4d9d5; white-space:pre-wrap}
.controls {margin:10px 0 16px}
button {padding:8px 12px; margin-right:10px}
@media(max-width:900px) {.grid {grid-template-columns:1fr}}
</style></head><body>
<h1>Live camera preprocessing preview</h1>
<div class="small">Fixed display range 0-255. Display gain: {{ gain }}.
Images refresh about 4x/second. Click an image to zoom.</div>
<div class="small">{{ pipeline }}</div>
<div class="controls"><button onclick="save()">Save snapshot on server</button>
<span id="status">Waiting for frames</span></div>
<div class="grid">
{% for name, title in [('raw', 'Sensor ROI - raw camera'),
                      ('processed', 'Preprocessed image'),
                      ('reference', 'Reference image (fixed)')] %}
{% if name != 'reference' or reference %}
<section class="panel"><h3>{{ title }}</h3><div class="viewport">
<img id="{{ name }}" onclick="this.classList.toggle('zoom')">
</div><div class="stats" id="{{ name }}Stats"></div></section>
{% endif %}{% endfor %}
<section class="panel"><h3>Pixel histograms</h3>
<img style="width:100%" id="hist">
<div class="small">Per-curve log-scaled counts.
The header statistics provide absolute comparisons.</div></section>
</div><p class="small">Camera and laser close on Ctrl+C or SIGTERM.</p>
<script>
const element = (id) => document.getElementById(id);
{% if reference %}element('reference').src = '/reference.png';{% endif %}
async function refresh() {
    const now = Date.now();
    for (const name of ['raw', 'processed', 'hist']) {
        element(name).src = `/${name}.png?t=${now}`;
    }
    try {
        const response = await fetch(`/stats.json?t=${now}`);
        if (!response.ok) throw Error('Statistics unavailable');
        const stats = await response.json();
        for (const name of ['raw', 'processed']) {
            element(name + 'Stats').textContent =
                JSON.stringify(stats[name] || {}, null, 2);
        }
        element('status').textContent = `Preview frames: ${stats.frames}` +
            ` / Camera drops: ${stats.dropped_frames}` +
            ` / ${stats.rectification || 'waiting for'} warp`;
    } catch (error) {
        element('status').textContent = error.message;
    } finally {
        setTimeout(refresh, 250);
    }
}
async function save() {
    try {
        const response = await fetch('/snapshot', {method: 'POST'});
        if (!response.ok) throw Error('Snapshot failed');
        element('status').textContent = await response.text();
    } catch (error) {
        element('status').textContent = error.message;
    }
}
refresh();
</script></body></html>
"""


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

    def update(
        self, raw: np.ndarray, processed: np.ndarray, rectification: str
    ) -> None:
        """Publish a complete preview without holding locks during encoding."""
        images = {
            "raw": encode_png(image_for_display(raw, self.gain)),
            "processed": encode_png(image_for_display(processed, self.gain)),
            "hist": histogram_png(raw, processed),
        }
        stats = {
            "raw": statistics(raw),
            "processed": statistics(processed),
            "rectification": rectification,
        }
        with self.lock:
            self.images.update(images)
            self.stats.update(stats, frames=self.stats["frames"] + 1)
            self.latest = (raw, processed)

    def save(self) -> str:
        """Save original pixels and a display image; report failed writes."""
        with self.lock:
            latest = self.latest
        if latest is None:
            return "No frame received yet."
        raw, processed = latest
        prefix = self.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix, image in [
            ("sensor", raw),
            ("preprocessed_display", image_for_display(processed)),
        ]:
            if not cv2.imwrite(f"{prefix}_{suffix}.png", image):
                raise OSError("Could not save snapshot image.")
        np.save(f"{prefix}_preprocessed.npy", processed)
        return str(prefix)


def create_app(state: PreviewState) -> Flask:
    """Serve the preview, snapshots, and statistics using shared frame state."""
    app = Flask(__name__)

    @app.after_request
    def headers(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    def home() -> str:
        return render_template_string(
            HTML,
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
        if name not in {"raw", "processed", "hist", "reference"}:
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


def acquire(
    camera: Any,
    values: dict[str, Any],
    frames: Queue[np.ndarray],
    stop: threading.Event,
    state: PreviewState,
    errors: list[BaseException],
) -> None:
    """Drain SDK buffers and keep only the latest unprocessed frame."""
    consecutive_errors = 0
    expected = (int(values["image_height"]), int(values["image_width"]))
    try:
        while not stop.is_set():
            try:
                raw = grab_sensor_frame(camera)
            except FrameDropError:
                consecutive_errors += 1
                with state.lock:
                    state.stats["dropped_frames"] += 1
                if consecutive_errors >= 30:
                    raise
                continue
            consecutive_errors = 0
            if raw.shape != expected or raw.dtype != np.uint8:
                raise ValueError(
                    f"Expected Mono8 sensor ROI {expected}, "
                    f"got {raw.shape} {raw.dtype}"
                )
            try:
                frames.get_nowait()
            except Empty:
                pass
            frames.put_nowait(raw)
    except BaseException as exc:
        errors.append(exc)
        stop.set()


def preprocess_frames(
    values: dict[str, Any],
    process: Callable[[np.ndarray], np.ndarray],
    frames: Queue[np.ndarray],
    stop: threading.Event,
    state: PreviewState,
    errors: list[BaseException],
    *,
    float32_warp: bool = False,
) -> None:
    """Process the latest frame at up to 4 Hz without blocking acquisition."""
    try:
        while not stop.is_set():
            try:
                raw = frames.get(timeout=0.1)
            except Empty:
                continue
            rectified = rectify(raw, values, float_rectification=float32_warp)
            state.update(
                raw, process(rectified), "float32" if float32_warp else "uint8"
            )
            stop.wait(0.25)
    except BaseException as exc:
        errors.append(exc)
        stop.set()


def stop_workers(
    camera: Any, workers: list[threading.Thread], stop: threading.Event
) -> None:
    """Disable illumination, then bound acquisition and processing waits."""
    stop.set()
    acquisition, preprocessing = workers
    try:
        if camera.laser is not None:
            camera.laser.disable_laser()
    finally:
        if preprocessing.ident is not None:
            preprocessing.join(timeout=3.5)
        if acquisition.ident is not None:
            acquisition.join(timeout=3.5)
            if acquisition.is_alive():
                try:
                    # RetrieveResult releases the SDK lock while waiting.
                    camera.camera.StopGrabbing()
                finally:
                    acquisition.join(timeout=3.5)
                    if acquisition.is_alive():
                        raise CameraInUseError(
                            "Acquisition did not stop; camera left open to "
                            "avoid closing resources in use."
                        )
        if preprocessing.is_alive():
            raise RuntimeError("Preprocessing worker did not stop.")


def run_preview(
    values: dict[str, Any],
    process: Callable[[np.ndarray], np.ndarray],
    state: PreviewState,
    host: str,
    port: int,
    *,
    float32_warp: bool = False,
) -> None:
    """Bind HTTP first and join both workers before releasing the camera."""
    stop = threading.Event()
    frames: Queue[np.ndarray] = Queue(maxsize=1)
    errors: list[BaseException] = []
    with make_server(host, port, create_app(state), threaded=True) as server:
        server.timeout = 0.05
        with open_camera(values) as camera:
            workers = [
                threading.Thread(
                    target=acquire,
                    args=(camera, values, frames, stop, state, errors),
                    name="camera-acquisition",
                    daemon=True,
                ),
                threading.Thread(
                    target=preprocess_frames,
                    args=(values, process, frames, stop, state, errors),
                    kwargs={"float32_warp": float32_warp},
                    name="camera-preprocessing",
                    daemon=True,
                ),
            ]
            try:
                camera.start()
                for worker in workers:
                    worker.start()
                print(
                    f"Preview: http://{host}:{server.server_port}", flush=True
                )
                while not stop.is_set():
                    server.handle_request()
                if errors:
                    raise RuntimeError("Preview worker failed.") from errors[0]
            finally:
                # Repeated stop signals must not interrupt joins and close a
                # camera that its acquisition worker is still using.
                previous_handlers = {}
                if threading.current_thread() is threading.main_thread():
                    for signum in (signal.SIGINT, signal.SIGTERM):
                        previous_handlers[signum] = signal.signal(
                            signum, signal.SIG_IGN
                        )
                try:
                    stop_workers(camera, workers, stop)
                finally:
                    for signum, handler in previous_handlers.items():
                        signal.signal(signum, handler)


def main() -> None:
    """Validate processing before opening hardware and serve until stopped."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--estimator-config",
        type=Path,
        required=True,
        help="Estimator YAML; only config.preprocess is applied",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8797)
    parser.add_argument(
        "--reference", type=Path, help="Grayscale reference PNG"
    )
    parser.add_argument(
        "--display-gain",
        type=float,
        default=1.0,
        help="Display-only gain; never alters processing",
    )
    parser.add_argument(
        "--float32-warp",
        action="store_true",
        help="Use float32 rectification instead of uint8",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/piv_live_filter_preview"),
    )
    args = parser.parse_args()
    if not 0 < args.display_gain <= 64 or not 0 <= args.port <= 65535:
        parser.error("Require display gain in (0, 64] and port in [0, 65535].")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "WARNING: Preview has no authentication; prefer loopback.",
            file=sys.stderr,
        )
    values = get_camera_config()
    process, pipeline = load_preprocess(args.estimator_config)
    state = PreviewState(
        args.output_dir, args.reference, args.display_gain, pipeline
    )
    # Validate the exact warp and transforms before enabling illumination.
    process(
        rectify(
            np.zeros(
                (int(values["image_height"]), int(values["image_width"])),
                dtype=np.uint8,
            ),
            values,
            float_rectification=args.float32_warp,
        )
    )
    print("Preprocess:", pipeline)

    def interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        run_preview(
            values,
            process,
            state,
            args.host,
            args.port,
            float32_warp=args.float32_warp,
        )
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
