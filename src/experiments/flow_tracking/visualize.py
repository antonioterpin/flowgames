"""Small local HTTP server for plots, JPEG previews and raw flow vectors."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import threading
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, request
from matplotlib import colormaps
from PIL import Image
from werkzeug.serving import make_server

from ._recording import RunIndex

ROOT = Path(__file__).resolve().parents[3]
PAPER_TIMES = [1, 10, 20, 29, 31, 33, 45, 59]


# Keep routes and their preview cache scoped to this app instance.
def create_app(index: RunIndex) -> Flask:  # noqa: PLR0915
    """Build the read-only API without hardware or experiment imports."""
    app = Flask(
        __name__, static_folder="visualization", static_url_path="/static"
    )
    render_slots = threading.BoundedSemaphore(2)

    @app.after_request
    def headers(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; style-src 'self'; "
            "script-src 'self'; frame-ancestors 'none'"
        )
        return response

    @app.get("/")
    def home() -> Response:
        return app.send_static_file("index.html")

    @app.get("/api/report")
    def report() -> Response | tuple[Response, int]:
        try:
            times = [
                float(value.strip())
                for value in request.args.get(
                    "times", ",".join(map(str, PAPER_TIMES))
                ).split(",")
            ]
            tolerance = float(request.args.get("tolerance", "0.1"))
            if not 1 <= len(times) <= 12 or any(
                not math.isfinite(t) or t < 0 for t in times
            ):
                raise ValueError(
                    "Choose 1-12 nonnegative, finite snapshot times."
                )
            if len(set(times)) != len(times):
                raise ValueError("Snapshot times must be distinct.")
            if not math.isfinite(tolerance) or not 0 < tolerance <= 2:
                raise ValueError(
                    "Matching tolerance must be greater than 0 "
                    "and at most 2 seconds."
                )
            result = index.report(sorted(times), tolerance)
            # Sample the paper palette without importing plotting or GPU code.
            result["palette"] = [
                [
                    round(float(c) * 255)
                    for c in colormaps["viridis"](i / 255)[:3]
                ]
                for i in range(256)
            ]
            return jsonify(result)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except OSError as error:
            return jsonify(error=str(error)), 503

    @lru_cache(maxsize=48)
    def image_bytes(path: str, modified: int, channel: int) -> bytes:
        if Path(path).suffix == ".npy":
            # Shared legacy names can be truncated by the live writer. A
            # regular read raises on incomplete data; mmap could cause SIGBUS.
            pixels = np.load(path, allow_pickle=False)
            if pixels.ndim == 3 and pixels.shape[-1] == 2:
                pixels = pixels[..., channel]
            if pixels.ndim not in (2, 3) or (
                pixels.ndim == 3 and pixels.shape[-1] not in (3, 4)
            ):
                raise ValueError("Unsupported image shape")
            if pixels.dtype != np.uint8:
                pixels = np.clip(np.nan_to_num(pixels), 0, 255).astype(np.uint8)
            image = Image.fromarray(np.asarray(pixels))
        else:
            with Image.open(path) as source:
                image = source.copy()
        image.thumbnail((640, 640))
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if image.mode not in ("L", "RGB"):
            image = image.convert("RGB")
        output = BytesIO()
        image.save(output, format="JPEG", quality=78)
        return output.getvalue()

    @app.get("/api/frames/<int:frame_id>")
    def frame(frame_id: int) -> Response | tuple[Response, int]:
        if not render_slots.acquire(blocking=False):
            return jsonify(error="Preview busy; try again shortly."), 429
        try:
            generation = int(request.args.get("generation", "-1"))
            channel = int(request.args.get("channel", "0"))
            if channel not in (0, 1):
                raise ValueError("Image channel must be 0 or 1")
            record, path, modified = index.frame(frame_id, generation)
            if record.kind == "flow":
                flow = np.load(path, allow_pickle=False)
                if (
                    flow.ndim != 3
                    or flow.shape[-1] != 2
                    or flow.shape[0] * flow.shape[1] > 65536
                ):
                    raise ValueError("Unsupported flow shape")
                if not np.isfinite(flow).all():
                    raise ValueError("Flow contains non-finite values")
                return jsonify(
                    time=record.time,
                    shape=list(flow.shape),
                    vectors=flow.tolist(),
                )
            data = image_bytes(str(path), modified, channel)
            # A live writer may replace a shared filename while it is decoded.
            if path.stat().st_mtime_ns != modified:
                raise ValueError(
                    "Frame changed during reading; try again shortly."
                )
            return Response(data, mimetype="image/jpeg")
        except KeyError:
            return jsonify(error="Frame is no longer available."), 404
        except (OSError, ValueError, EOFError) as error:
            return jsonify(error=str(error)), 409
        finally:
            render_slots.release()

    return app


def main() -> None:
    """Start a refresh-driven report for the latest or selected run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="Run directory (default: latest flow-tracking run)",
    )
    parser.add_argument(
        "--host",
        default="tailscale",
        help="Bind address or 'tailscale' (default)",
    )
    parser.add_argument("--port", default=8791, type=int)
    args = parser.parse_args()
    if args.host == "tailscale":
        try:
            args.host = (
                subprocess.check_output(
                    ["tailscale", "ip", "-4"], text=True, timeout=5
                )
                .strip()
                .splitlines()[0]
            )
        except (OSError, subprocess.SubprocessError, IndexError):
            parser.error(
                "Tailscale IPv4 is unavailable. "
                "Connect Tailscale or use --host 127.0.0.1."
            )
    run = args.run
    if run is None:
        logs = list(
            (ROOT / "results/experiments/flow_tracking").glob("*/log.jsonl")
        )
        if not logs:
            parser.error("No recordings found. Supply --run PATH.")
        run = max(logs, key=lambda path: path.stat().st_mtime).parent
    if not (run / "log.jsonl").is_file():
        parser.error(f"No log.jsonl in {run}")
    try:
        os.nice(10)
    except (AttributeError, OSError):
        pass
    index = RunIndex(run)
    app = create_app(index)
    server = make_server(args.host, args.port, app, threaded=True)
    print(f"Flow tracking: http://{args.host}:{server.server_port}", flush=True)
    print(
        f"Recording: {run.resolve()}\nRead-only; data loads on page refresh. "
        "Ctrl+C stops the dashboard.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
