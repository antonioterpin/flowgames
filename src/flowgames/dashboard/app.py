"""FlowGames dashboard -- Flask web app + worker orchestration.

Runs every enabled node (torque / actuators / camera) in its own background
worker and serves a single-page dashboard: a sliding-window torque plot per
sensor, per-motor sinusoid controls (bias / amplitude / frequency, each
independent) with an overlaid commanded-vs-feedback speed plot, and a live
camera + flow stream.

    uv run --extra dev python -m flowgames.dashboard.app \
        --config tests/hw_diagnostics/configs/dashboard.yaml
"""

from __future__ import annotations

import os

# jax (pulled in by the camera worker) must not pre-allocate the GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

import goggles as gg
from flask import Flask, Response, jsonify, render_template, request

from flowgames import settings
from flowgames.logging import attach_console

from .state import DashboardState
from .workers import (
    SESSION_STAMP,
    ActuatorWorker,
    CameraWorker,
    TorqueWorker,
    Worker,
    actuator_cls,
    load_node_config,
)

app = Flask(__name__)


class _Ctx:
    """Holds the app's runtime objects (set once at startup, then read-only)."""

    def __init__(self) -> None:
        self.state: DashboardState | None = None
        self.layout: dict[str, Any] = {}
        self.workers: list[Worker] = []


_ctx = _Ctx()


def _window_seconds(config: dict[str, Any]) -> float:
    """Sliding-window span shared by all plots (top-level; legacy fallback)."""
    if "window_seconds" in config:
        return float(config["window_seconds"])
    return float(config.get("torque", {}).get("window_seconds", 20))


def _default_motor_label(a: dict[str, Any], motor_id: int) -> str:
    """Label for a detected-but-unconfigured motor: its group's, or generic."""
    for g in a.get("groups", []):
        if int(g["min"]) <= motor_id <= int(g["max"]):
            return f"{g.get('motor_label', 'motor')} {motor_id}"
    return f"motor {motor_id}"


def _group_motors(a: dict[str, Any]) -> list[dict[str, Any]]:
    """Bucket an actuator's motors into its configured id-range groups.

    Each ``groups`` entry ``{label, min, max}`` becomes one display section;
    motors whose id falls outside every range land in a trailing "other"
    section, empty sections are dropped, and motors are sorted by id within
    their section. Without ``groups`` the whole motor list is one unlabeled
    section, i.e. the flat grid actuators always had.
    """
    groups = a.get("groups")
    motors = a.get("motors", [])
    if not groups:
        return [{"label": None, "motors": motors}]
    buckets = [{"label": g["label"], "motors": []} for g in groups]
    other: dict[str, Any] = {"label": "other", "motors": []}
    for m in sorted(motors, key=lambda m: int(m["id"])):
        mid = int(m["id"])
        for g, bucket in zip(groups, buckets):
            if int(g["min"]) <= mid <= int(g["max"]):
                bucket["motors"].append(m)
                break
        else:
            other["motors"].append(m)
    return [b for b in [*buckets, other] if b["motors"]]


def _build_layout(config: dict[str, Any]) -> dict[str, Any]:
    """Build the JSON-able layout the template + frontend render from.

    Actuators whose motor list is empty (nothing configured, or the startup
    scan found nothing) are dropped here so no dead panel is ever rendered;
    nodes that fail later, in their worker's setup, are hidden dynamically
    by the frontend from their ``missing`` status instead.
    """
    torque = config.get("torque", {})
    actuators = [
        a
        for a in config.get("actuators", [])
        if a.get("enabled") and a.get("motors")
    ]
    camera = config.get("camera", {})
    return {
        "title": config.get("title", "FlowGames dashboard"),
        "poll_hz": float(config.get("poll_hz", 10)),
        "window_seconds": _window_seconds(config),
        "torque": {
            "enabled": bool(torque.get("enabled")),
            "sensors": [s["name"] for s in torque.get("sensors", [])],
        },
        "actuators": [
            {
                "name": a["name"],
                "motors": a["motors"],
                "groups": _group_motors(a),
                "hidden_ids": a.get("hidden_ids", []),
                "feedback": bool(a.get("feedback", True)),
            }
            for a in actuators
        ],
        "camera": {"enabled": bool(camera.get("enabled"))},
    }


def _autodetect_motors(config: dict[str, Any]) -> None:
    """Rebuild each ``detect_motors`` actuator's motor list from a bus scan.

    Must run in the main thread before the layout is built and the workers
    start, so the UI and the worker agree on the motor set and the scan's
    CAN traffic never interleaves with a worker's. The scan decides the
    motor set: configured entries label the ids that replied, ids without
    an entry are appended with their id group's label (``motor <id>`` when
    no group matches), and configured ids that did
    not reply are hidden (logged) so the dashboard runs with the motors
    that are actually there. Two probe passes guard against a transient
    miss dropping a live motor. When nothing is detected -- an empty scan
    (bus dead, channel busy, driver missing) or a scan failure -- the
    motor list is emptied so the whole actuator is hidden like any other
    absent node; the reason lands in the log and in the UI's not-detected
    strip. The web server itself always comes up.
    """
    # settings reads the environment at import; deferring keeps the web
    # server importable before the hardware flag is set.
    from flowgames.settings import RUN_ON_HARDWARE  # noqa: PLC0415

    if not RUN_ON_HARDWARE:
        return  # sim backends build their motors from the configured list
    log = gg.get_logger("flowgames.dashboard", scope="flowgames.dashboard")
    for a in config.get("actuators", []):
        if not (a.get("enabled") and a.get("detect_motors")):
            continue
        try:
            cls = actuator_cls(a["name"])
            scan = getattr(cls, "scan_bus", None)
            if scan is None:
                log.warning(
                    f"{a['name']}: detect_motors is set but this actuator "
                    "has no bus scan; keeping the configured motors."
                )
                continue
            # The MyActuator driver needs the Kvaser bindings, which
            # only the hardware branch may require.
            from flowgames.actuation.hw.myactuator import (  # noqa: PLC0415
                CanBitrate,
            )

            acfg = load_node_config(a["config"])
            channel = int(acfg.get("channel", 0))
            if a.get("detect_channel"):
                channels = cls.detect_channel()
                if channels:
                    channel = int(channels[0])
            bitrate = CanBitrate(
                str(acfg.get("bitrate", CanBitrate.RATE_1M.value))
            )
            log.info(
                f"{a['name']}: scanning CAN bus on channel "
                f"{channel} ({bitrate.value})..."
            )
            found = set(scan(channel=channel, bitrate=bitrate))
            found |= set(scan(channel=channel, bitrate=bitrate))
            configured = a.get("motors", [])
            if not found:
                a["motors"] = []
                a["detect_note"] = f"no motors answered on CAN ch {channel}"
                log.warning(
                    f"{a['name']}: no motors answered on channel {channel} -- "
                    "the CAN bus looks dead (check motor power, cabling, the "
                    "120 ohm termination, the bitrate, and that the channel "
                    "is not claimed by another driver or process). Hiding "
                    "the actuator."
                )
                continue
            kept = [m for m in configured if int(m["id"]) in found]
            hidden = sorted(
                int(m["id"]) for m in configured if int(m["id"]) not in found
            )
            extra = sorted(found - {int(m["id"]) for m in kept})
            a["motors"] = kept + [
                {"id": mid, "label": _default_motor_label(a, mid)}
                for mid in extra
            ]
            a["hidden_ids"] = hidden
            if hidden:
                log.warning(
                    f"{a['name']}: configured motors {hidden} did not reply "
                    "on the bus; hiding them."
                )
            log.info(
                f"{a['name']}: bus scan on channel {channel} found motors "
                f"{sorted(found)}; added {extra if extra else 'none'}."
            )
        except Exception as exc:
            a["motors"] = []
            a["detect_note"] = f"motor scan failed ({exc})"
            # The console handler attached in main() already surfaces this
            # warning on the terminal; no duplicate print needed.
            log.warning(
                f"{a['name']}: motor auto-detection failed; hiding the "
                f"actuator. ({exc})"
            )


def _start_workers(config: dict[str, Any], state: DashboardState) -> None:
    """Spawn one worker per enabled node and mark the rest as off/missing."""
    torque = config.get("torque", {})
    if torque.get("enabled"):
        for i, s in enumerate(torque.get("sensors", [])):
            cfg = {**s, "rate_hz": torque.get("rate_hz", 50)}
            _spawn(TorqueWorker(s["name"], state, cfg, index=i))

    for a in config.get("actuators", []):
        if not a.get("enabled"):
            state.set_status(a["name"], "off")
        elif not a.get("motors"):
            # Nothing detected (or configured): no worker, no panel; the
            # not-detected strip shows the reason recorded by the scan.
            note = a.get("detect_note", "no motors configured")
            state.set_status(a["name"], f"missing: {note}")
        else:
            _spawn(ActuatorWorker(a["name"], state, a))

    camera = config.get("camera", {})
    if camera.get("enabled"):
        _spawn(CameraWorker("camera", state, camera))


def _spawn(worker: Worker) -> None:
    """Register, start, and track a worker."""
    worker.state.set_status(worker.node_name, "starting")
    _ctx.workers.append(worker)
    worker.start()


@app.route("/")
def index() -> str:
    """Serve the single-page dashboard."""
    return render_template("index.html", layout=_ctx.layout)


# Shared frontend assets (plotting JS + activefluidcontrol theme) have a single
# canonical copy in the flowgames.viewer package; the dashboard re-serves them
# here rather than duplicating them.
_SHARED_ASSETS = {"plot.js": "application/javascript", "theme.css": "text/css"}


@app.route("/shared/<path:name>")
def shared(name: str) -> Response:
    """Serve a shared asset from the flowgames.viewer package's static dir."""
    mimetype = _SHARED_ASSETS.get(name)
    if mimetype is None:
        return Response("Not found", status=404)
    # Only the static-asset route reads packaged files.
    import importlib.resources as ir  # noqa: PLC0415

    asset = ir.files("flowgames.viewer").joinpath("static", name)
    return Response(asset.read_text(encoding="utf-8"), mimetype=mimetype)


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None.

    ``jsonify`` emits NaN/Infinity as bare tokens that are valid Python json
    but invalid JSON -- the browser's strict ``JSON.parse`` rejects the whole
    response, silently blanking the dashboard. So scrub them to null.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@app.route("/api/state")
def api_state() -> Response:
    """Return torque windows, per-motor command/feedback, and node status."""
    state = _ctx.state
    assert state is not None, "dashboard state is None in api_state"
    return jsonify(
        _json_safe(
            {
                "now": state.now(),
                "torque": state.torque_snapshot(),
                "motors": state.motor_hist_snapshot(),
                "motor_max": state.motor_max_snapshot(),
                "status": state.status_snapshot(),
                "rates": state.rate_snapshot(),
            }
        )
    )


@app.route("/api/actuators/<name>/<int:motor_id>", methods=["POST"])
def api_command(name: str, motor_id: int) -> Response:
    """Set the sinusoid command (bias / amplitude / freq) for one motor."""
    state = _ctx.state
    assert state is not None, "dashboard state is None in api_command"
    body = request.get_json(force=True, silent=True) or {}
    state.set_command(
        name,
        motor_id,
        bias=float(body.get("bias", 0.0)),
        amplitude=float(body.get("amplitude", 0.0)),
        freq_hz=float(body.get("freq_hz", 0.0)),
    )
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop() -> Response:
    """Emergency: zero every motor command immediately."""
    state = _ctx.state
    assert state is not None, "dashboard state is None in api_stop"
    state.zero_all_commands()
    return jsonify({"ok": True})


@app.route("/stream/camera")
def stream_camera() -> Response:
    """MJPEG stream of the latest camera + flow composite."""
    state = _ctx.state
    assert state is not None, "dashboard state is None in stream_camera"

    def gen():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            jpeg = state.get_camera()
            if jpeg:
                yield boundary + jpeg + b"\r\n"
            time.sleep(0.1)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


def _attach_session_storage() -> None:
    """Attach the session's local goggles storage.

    Every dashboard session leaves an inspectable local log under
    ``results/dashboard/<session>/``: metrics as JSONL, the captured PIV
    pairs as images, and the flow estimates as raw ``.npy`` vector
    fields -- the data copy of a manual session, with or without W&B.
    """
    gg.attach(
        gg.LocalStorageHandler(
            path=Path("results/dashboard") / SESSION_STAMP, name="jsonl"
        ),
        scopes=["flowgames"],
    )


def _apply_capture_override(
    config: dict[str, Any], log_full_s: float | None
) -> None:
    """Apply the ``--log-full-s`` capture period to the camera section.

    Sets ``camera.log_full_s`` for both streams (the PIV pair and the
    flow estimate) for this session; ``0`` disables a capture the
    config enables. Per-stream periods stay a config concern
    (``camera.log_full_s`` in the dashboard YAML).

    Args:
        config: Loaded dashboard config, mutated in place.
        log_full_s: Capture period in seconds, or ``None`` to keep the
            config value.
    """
    if log_full_s is None:
        return
    camera = config.get("camera")
    if camera is None:
        return
    camera["log_full_s"] = {"image": log_full_s, "flow": log_full_s}


def _publish_session_artifact() -> None:
    """Register the session's local log as a W&B artifact on shutdown.

    The local storage under ``results/dashboard/<session>/`` holds the
    session's exact data: metrics as JSONL, the captured PIV pairs, the
    flow estimates as raw ``.npy``. With the ``FLOWGAMES_USE_WANDB``
    opt-in that directory is uploaded byte-exact as a
    ``dashboard-session`` artifact of the session's run family, so the
    data can be pulled back from W&B for postprocessing.
    """
    if os.environ.get("FLOWGAMES_USE_WANDB", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        return
    session_dir = Path("results/dashboard") / SESSION_STAMP
    if not session_dir.exists():
        return
    logger = gg.get_logger(
        "flowgames.dashboard",
        scope="flowgames.dashboard",
        with_metrics=True,
        config_wandb={"node_id": "dashboard", "type": "episodes"},
    )
    # A path-mapping payload is the W&B artifact contract: the tree at
    # ``path`` is uploaded recursively. Artifacts are step-less in the
    # W&B integration; the local log stores the mapping as a manifest.
    logger.artifact(
        {
            "path": str(session_dir),
            "name": f"dashboard-{SESSION_STAMP}",
            "type": "dashboard-session",
        },
        step=0,
        format="json",
    )


def _maybe_attach_wandb() -> None:
    """Attach the W&B handler when ``FLOWGAMES_USE_WANDB`` opts in.

    Same flag as the viewer demos: with it set, the workers' metrics and
    hardware-failure logs also land in the ``FLOWGAMES_WANDB_PROJECT``
    project. Off by default -- a diagnostics session is usually judged
    live in the browser.

    A dashboard session is a manual, interactive drive of the tabletop
    water channel, so the run identity is the session itself: the
    experiment is ``dashboard``, the training run is the session's start
    date and time, and ``backend`` records whether the session drove
    hardware or the simulation -- enough to find and compare sessions
    when analyzing the data later.
    """
    if os.environ.get("FLOWGAMES_USE_WANDB", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        return
    gg.attach(
        gg.WandBHandler(
            name="flowgames_wandb_dashboard",
            project=settings.WANDB_PROJECT,
            config={
                "experiment": "dashboard",
                "training_run": SESSION_STAMP,
                "backend": ("hardware" if settings.RUN_ON_HARDWARE else "sim"),
            },
        ),
        scopes=["flowgames"],
    )


def main() -> None:
    """Parse args, load config, start workers, and serve the dashboard."""
    parser = argparse.ArgumentParser(description="FlowGames dashboard server.")
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Base dashboard YAML; defaults to the committed "
            "tests/hw_diagnostics/configs/dashboard.yaml"
        ),
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--log-full-s",
        type=float,
        default=None,
        help=(
            "Capture period (seconds) for the PIV pair and the flow "
            "estimate this session; sets camera.log_full_s for both "
            "streams, 0 disables. Per-stream periods go in the config."
        ),
    )
    args = parser.parse_args()

    # Surface device-level worker logs (sensor/actuator init + errors) in the
    # terminal -- by default they only go to the goggles socket, so the console
    # shows nothing about node startup.
    attach_console()
    _attach_session_storage()
    _maybe_attach_wandb()

    # Checkout-only config layering; imported lazily -- see the package
    # docstring. Deliberately trips PLC0415.
    from tests.hw_diagnostics._harness import (  # noqa: PLC0415
        load_local_config,
    )

    config = load_local_config("dashboard", path=args.config)
    _apply_capture_override(config, args.log_full_s)
    _autodetect_motors(config)
    torque = config.get("torque", {})
    window_s = _window_seconds(config)
    actuator_rates = [
        float(a.get("rate_hz", 30)) for a in config.get("actuators", [])
    ]
    torque_window = int(window_s * float(torque.get("rate_hz", 50)))
    motor_window = int(window_s * max(actuator_rates or [30]))

    _ctx.state = DashboardState(
        torque_window=max(torque_window, 1),
        motor_window=max(motor_window, 1),
    )
    _ctx.layout = _build_layout(config)
    _start_workers(config, _ctx.state)

    # SIGTERM (kill) behaves like Ctrl-C so the finally below always runs --
    # otherwise the daemon workers are killed without their teardown and the
    # hardware (spinning motors, lit laser) is left live.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    try:
        app.run(host=args.host, port=args.port, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        _stop_all()
        _publish_session_artifact()


def _raise_keyboard_interrupt(_signum: int, _frame: Any) -> None:
    """SIGTERM handler: re-raise as KeyboardInterrupt to unwind app.run()."""
    raise KeyboardInterrupt


def _stop_all() -> None:
    """Stop every worker and wait for its teardown (idempotent, safe-off).

    Each worker's teardown puts its node into a safe state (motors zeroed,
    laser disabled, torque stream stopped); we join so those run *before* the
    process exits rather than relying on daemon-thread death.
    """
    if getattr(_stop_all, "_done", False):
        return
    _stop_all._done = True  # type: ignore[attr-defined]
    for w in _ctx.workers:
        w.stop()
    for w in _ctx.workers:
        if w is not threading.current_thread():
            w.join(timeout=5.0)


if __name__ == "__main__":
    main()
