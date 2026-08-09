"""FlowGames viewer -- an MJPEG + plots view of the live environment.

The viewer runs as an async, non-acting *agent*: it pulls a full observation
from the env via ``get_obs`` at ``pull_hz`` (see :func:`launch_viewer_agent`),
feeds each frame into a :class:`TopicStreamBuffer`, and re-serves the latest of
each as an MJPEG stream / JSON plots behind the same single-page styling as the
hardware dashboard. It never acts, so it never blocks the synchronized agents;
a slow pull just skips frames.
"""

from __future__ import annotations

import os

# jax (pulled in by flow transforms / co-located nodes) must not pre-allocate
# the GPU; set before anything imports jax.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import signal
import threading
import time
from typing import Any

import goggles as gg
import portal
from flask import Flask, Response, jsonify, render_template, request
from tinyros import TinyNetworkConfig
from werkzeug.serving import make_server

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine import ObsFreshness
from flowgames.logging import attach_console
from flowgames.rates import DEFAULT_UI_HZ
from flowgames.utils import POLLING_TIME_S, flag_to_bool
from flowgames.viewer.streams import (
    SeriesSpec,
    StreamConfig,
    StreamSpec,
    TopicStreamBuffer,
)
from flowgames.viewer.transforms import TRANSFORMS

# Line colors for numeric series, cycled per series within a panel. The first
# two match the dashboard (commanded = blue, feedback = amber).
_SERIES_COLORS = ["#2563eb", "#d97706", "#059669", "#db2777"]

# Extra history kept beyond the frontend's plot window; must cover the get_hz
# rate window so the measured-rate badges never run out of samples.
_RETENTION_MARGIN_S = 10.0

logger = gg.get_logger("flowgames.viewer", scope="flowgames.viewer")

app = Flask(__name__)


class _Ctx:
    """Holds the viewer's runtime objects (set once at startup, read-only)."""

    def __init__(self) -> None:
        self.buffer: TopicStreamBuffer | None = None
        self.layout: dict[str, Any] = {}


_ctx = _Ctx()


def build_stream_config(config: dict[str, Any]) -> StreamConfig:
    """Build a StreamConfig from a viewer config, resolving transform names.

    Args:
        config: Viewer config dict with a ``streams`` list.

    Returns:
        The validated StreamConfig.

    Raises:
        ValueError: If a stream references an unknown transform.
    """
    specs: list[StreamSpec] = []
    for stream in config.get("streams", []):
        transform_name = stream.get("transform")
        if transform_name is not None and transform_name not in TRANSFORMS:
            raise ValueError(
                f"Unknown transform '{transform_name}' "
                f"for stream '{stream['name']}'"
            )
        specs.append(
            StreamSpec(
                name=stream["name"],
                topic=stream["topic"],
                kind=stream["kind"],
                shape=tuple(stream["shape"]) if stream.get("shape") else None,
                pixelated=bool(stream.get("pixelated", False)),
                transform=(
                    TRANSFORMS[transform_name]
                    if transform_name is not None
                    else None
                ),
            )
        )
    return StreamConfig(streams=specs, series=_series_specs(config))


def _series_specs(config: dict[str, Any]) -> list[SeriesSpec]:
    """Flatten the viewer config's numeric ``panels`` into series specs."""
    series: list[SeriesSpec] = []
    for panel in config.get("panels", []):
        for s in panel["series"]:
            series.append(
                SeriesSpec(
                    name=f"{panel['name']}/{s['label']}",
                    panel=panel["name"],
                    label=s["label"],
                    topic=s["topic"],
                    kind=s["kind"],
                    index=int(s.get("index", 0)),
                    scale=float(s.get("scale", 1.0)),
                )
            )
    return series


def _build_layout(config: dict[str, Any]) -> dict[str, Any]:
    """Build the JSON-able layout the template + frontend render from."""
    panels = []
    for panel in config.get("panels", []):
        panels.append(
            {
                "name": panel["name"],
                "unit": panel.get("unit", ""),
                "series": [
                    {
                        "key": f"{panel['name']}/{s['label']}",
                        "label": s["label"],
                        "color": _SERIES_COLORS[i % len(_SERIES_COLORS)],
                    }
                    for i, s in enumerate(panel["series"])
                ],
            }
        )
    return {
        "title": config.get("title", "FlowGames viewer"),
        "panels_title": config.get("panels_title", "Motors"),
        "ui_hz": float(config.get("ui_hz", DEFAULT_UI_HZ)),
        "window_seconds": float(config.get("window_seconds", 20)),
        "streams": [
            {
                "name": s["name"],
                "topic": s["topic"],
                "kind": s["kind"],
                "pixelated": bool(s.get("pixelated", False)),
            }
            for s in config.get("streams", [])
        ],
        "panels": panels,
    }


# How long an MJPEG client waits for a new frame before re-checking for
# shutdown, and the ceiling on how fast frames are pushed to a client. The
# cap keeps the page smooth without paying transform/encode for every frame
# of a fast source (a 100 Hz topic renders at ~30 fps; skipped frames are
# simply never served -- latest-frame semantics). The measured-rate badges
# stay truthful: they report ingest arrivals, not served frames.
_MJPEG_WAIT_S = 0.5
_MJPEG_MAX_SERVE_HZ = 30.0


def _mjpeg_generator(buffer: TopicStreamBuffer, name: str):
    """Yield each new frame for one stream as MJPEG until the buffer stops.

    Serving is frame-driven: block in ``next_jpeg`` until the source
    delivers a new frame (encoded once, shared across clients) rather than
    re-encoding the cached frame on a timer -- a timer loop keeps burning
    CPU on unchanged frames, starving the pull loop that fills the buffer.
    """
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    last_seq = 0
    while not buffer.stopping:
        served = buffer.next_jpeg(name, last_seq, timeout_s=_MJPEG_WAIT_S)
        if served is None:
            continue
        last_seq, jpg = served
        yield boundary + jpg + b"\r\n"
        # Cap the push rate for pathologically fast sources; normal sources
        # pace the loop by frame arrival.
        time.sleep(1.0 / _MJPEG_MAX_SERVE_HZ)


@app.route("/")
def index() -> str:
    """Serve the single-page viewer."""
    return render_template("index.html", layout=_ctx.layout)


@app.route("/api/status")
def api_status() -> Response:
    """Report, per stream, first-frame readiness and the measured frame rate."""
    buffer = _ctx.buffer
    assert buffer is not None, "viewer buffer is None in api_status"
    return jsonify(
        {
            "now": time.strftime("%H:%M:%S"),
            "streams": {
                s["name"]: {
                    "ready": buffer.has_frame(s["name"]),
                    "hz": round(buffer.get_hz(s["name"]), 1),
                }
                for s in _ctx.layout["streams"]
            },
        }
    )


@app.route("/api/state")
def api_state() -> Response:
    """Return the sliding-window samples for every numeric series.

    ``now`` and each sample time share a ``time.perf_counter`` clock so the
    frontend can clip to its own window. With ``?since=<t>`` (the ``now`` of
    the caller's previous poll) only newer samples are returned -- the
    frontend keeps a rolling buffer and every poll is a small delta.
    """
    buffer = _ctx.buffer
    assert buffer is not None, "viewer buffer is None in api_state"
    try:
        since = float(request.args["since"])
    except (KeyError, ValueError):
        since = None
    series: dict[str, list[list[float]]] = {}
    hz: dict[str, float] = {}
    for panel in _ctx.layout.get("panels", []):
        for s in panel["series"]:
            series[s["key"]] = buffer.get_series(s["key"], since=since)
            hz[s["key"]] = round(buffer.get_hz(s["key"]), 1)
    return jsonify({"now": time.perf_counter(), "series": series, "hz": hz})


@app.route("/stream/<name>")
def stream(name: str) -> Response:
    """MJPEG stream endpoint for a given stream name."""
    buffer = _ctx.buffer
    assert buffer is not None, "viewer buffer is None in stream"
    if name not in {s["name"] for s in _ctx.layout["streams"]}:
        return Response("Unknown stream name", status=404)
    return Response(
        _mjpeg_generator(buffer, name),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def launch_viewer_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    _: TinyNetworkConfig,
) -> int:
    """Run the viewer as an async, non-acting agent.

    Pulls a full observation from the env via ``get_obs`` at ``pull_hz``, feeds
    each frame into the stream buffer, and serves the Flask UI. It never acts,
    so it never blocks the synchronized agents; a slow pull just skips frames.

    Args:
        config: Viewer-agent config: ``agent_id``, ``viewer_config`` (path or
            dict), and optional ``pull_hz``.
        agents_config: AgentsConfig (provides the env agent RPC port).
        _: TinyNetworkConfig (unused).

    Returns:
        Exit code (0 = clean exit).
    """
    agent_id = str(config["agent_id"])
    viewer_config = config["viewer_config"]
    if isinstance(viewer_config, str):
        viewer_config = gg.load_configuration(viewer_config)
    pull_hz = float(viewer_config.get("pull_hz", 30.0))
    period = 1.0 / pull_hz if pull_hz > 0.0 else 0.0

    attach_console()

    stream_config = build_stream_config(viewer_config)
    _ctx.layout = _build_layout(viewer_config)
    # Retain a little more history than the frontend's plot window so the
    # plots and the get_hz rate window are always fully backed.
    buffer = TopicStreamBuffer(
        stream_config=stream_config,
        retention_s=_ctx.layout["window_seconds"] + _RETENTION_MARGIN_S,
    )
    _ctx.buffer = buffer

    host = viewer_config.get("host", "0.0.0.0")
    port = int(viewer_config.get("port", 9925))
    logger.info(f"Viewer serving on http://{host}:{port}/")
    # Stoppable WSGI server on a daemon thread so the main thread runs the
    # get_obs pull loop and SIGTERM / run_done exit cleanly.
    server = make_server(host, port, app, threaded=True)
    threading.Thread(
        target=server.serve_forever, name="viewer-flask", daemon=True
    ).start()

    # SIGTERM (env teardown) behaves like Ctrl-C so the finally below runs.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    client = portal.Client(
        f"127.0.0.1:{agents_config.env_agent_rpc_port}",
        name=f"viewer-agent-{agent_id}",
        logging=False,
        maxinflight=1,  # one in-flight pull at a time
    )

    next_tick: float | None = None
    try:
        while True:
            # Pace the pull at pull_hz on a steady tick schedule.
            if period > 0.0:
                now = time.perf_counter()
                if next_tick is None:
                    next_tick = now
                elif now < next_tick:
                    time.sleep(next_tick - now)
                next_tick = max(next_tick + period, time.perf_counter())

            feedback = client.get_obs(agent_id).result()
            if feedback is None:
                raise RuntimeError(
                    f"Viewer agent '{agent_id}' received None feedback"
                )
            if flag_to_bool(feedback.get("run_done", False)):
                return 0
            if flag_to_bool(feedback.get("ready", False)):
                obs_freshness = feedback.get("obs_freshness")
                # Ingest only fresh topics; re-polled (pending / stale)
                # values must not masquerade as new samples.
                fresh = ObsFreshness.FRESH.value
                new_topics = (
                    {t for t, s in obs_freshness if s == fresh}
                    if obs_freshness is not None
                    else None
                )
                # Env-side arrival counts: the true per-topic rate, immune
                # to burst coalescing in the freshness protocol.
                obs_counts = feedback.get("obs_counts")
                buffer.ingest(
                    feedback.get("observation") or {},
                    new_topics=new_topics,
                    counts=(
                        dict(obs_counts) if obs_counts is not None else None
                    ),
                )
            elif period <= 0.0:
                time.sleep(POLLING_TIME_S)
    except KeyboardInterrupt:
        return 0
    finally:
        buffer.stop()
        server.shutdown()
        server.server_close()


def _raise_keyboard_interrupt(_signum: int, _frame: Any) -> None:
    """SIGTERM handler: KeyboardInterrupt to unwind the pull loop."""
    raise KeyboardInterrupt
