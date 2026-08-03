"""FlowGames dashboard -- Flask web app + worker orchestration.

Runs every enabled node (torque / actuators / camera) in its own background
worker and serves a single-page dashboard: a sliding-window torque plot per
sensor, per-motor sinusoid controls (bias / amplitude / frequency, each
independent) with an overlaid commanded-vs-feedback speed plot, and a live
camera + flow stream.

    uv run --extra dev python -m tests.hw_diagnostics.dashboard.app \
        --config tests/hw_diagnostics/dashboard/configs/dashboard.yaml
"""

from __future__ import annotations

import os

# jax (pulled in by the camera worker) must not pre-allocate the GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import ipaddress
import math
import secrets
import signal
import threading
import time
from typing import Any

import goggles as gg
from flask import Flask, Response, jsonify, render_template, request

from .state import DashboardState
from .workers import (
    ActuatorWorker,
    CameraWorker,
    TorqueWorker,
    Worker,
    actuator_cls,
)

app = Flask(__name__)


class _Ctx:
    """Holds the app's runtime objects (set once at startup, then read-only)."""

    def __init__(self) -> None:
        self.state: DashboardState | None = None
        self.layout: dict[str, Any] = {}
        self.workers: list[Worker] = []
        self.token: str | None = None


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
            from flowgames.actuation.hw.myactuator import (  # noqa: PLC0415
                CanBitrate,
            )

            acfg = gg.load_configuration(a["config"])
            channel = int(acfg.get("channel", 0))
            if a.get("detect_channel"):
                channels = cls.detect_port()
                if channels:
                    channel = int(channels[0])
            bitrate = CanBitrate(
                str(acfg.get("bitrate", CanBitrate.RATE_1M.value))
            )
            print(
                f"[dashboard] {a['name']}: scanning CAN bus on channel "
                f"{channel} ({bitrate.value})...",
                flush=True,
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
            log.warning(
                f"{a['name']}: motor auto-detection failed; hiding the "
                f"actuator. ({exc})"
            )
            print(
                f"[dashboard] {a['name']}: auto-detect failed ({exc}); "
                "hiding the actuator.",
                flush=True,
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


# ---- auth: shared-token guard on the mutating (motor-command) routes -----
# Only the routes that can move hardware are protected; the GET routes
# (page, state, camera stream) stay open. When no token is configured the
# server may only bind loopback (enforced by _validate_bind at startup), so
# the guard-off case is always the local single-user one.
_PROTECTED_ENDPOINTS = {"api_command", "api_stop"}


def _bearer_token(header: str | None) -> str | None:
    """Extract the token from an ``Authorization: Bearer <token>`` header."""
    if not header:
        return None
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip() or None


def _is_loopback(host: str) -> bool:
    """Whether ``host`` is a loopback bind address (127/8, ``::1``, etc.)."""
    name = host.strip().lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _validate_bind(host: str, token: str | None) -> None:
    """Refuse to expose the motor-command routes without a token.

    A loopback bind may run tokenless (the local single-user case). Any
    other bind address makes the mutating routes reachable by whoever can
    reach the port, so it requires a shared token; without one the server
    refuses to start, telling the user the remedy.
    """
    if token is not None or _is_loopback(host):
        return
    raise SystemExit(
        f"Refusing to bind {host} without a token: anyone who can reach "
        "the port could command the motors. Pass --token <secret> (or set "
        "FLOWGAMES_DASHBOARD_TOKEN), or keep the loopback default "
        "(--host 127.0.0.1)."
    )


@app.before_request
def _require_token() -> Response | None:
    """Reject a mutating request that lacks the configured token (401).

    Applies only to ``_PROTECTED_ENDPOINTS``. The token is accepted from
    ``Authorization: Bearer <token>`` or ``X-Dashboard-Token``; with no
    token configured every request passes.
    """
    if request.endpoint not in _PROTECTED_ENDPOINTS or _ctx.token is None:
        return None
    supplied = _bearer_token(request.headers.get("Authorization"))
    if supplied is None:
        supplied = request.headers.get("X-Dashboard-Token")
    if supplied is not None and secrets.compare_digest(supplied, _ctx.token):
        return None
    gg.get_logger("flowgames.dashboard", scope="flowgames.dashboard").warning(
        f"Rejected unauthorized {request.method} {request.path} from "
        f"{request.remote_addr}."
    )
    resp = jsonify({"error": "missing or invalid dashboard token"})
    resp.status_code = 401
    return resp


@app.route("/")
def index() -> str:
    """Serve the single-page dashboard (token inlined for its own JS)."""
    return render_template(
        "index.html", layout=_ctx.layout, token=_ctx.token or ""
    )


# Shared frontend assets (plotting JS + activefluidcontrol theme) have a single
# canonical copy in the shipped flowgames.viewer package; the dashboard (a
# tests/ diagnostic) re-serves them here rather than duplicating them.
_SHARED_ASSETS = {"plot.js": "application/javascript", "theme.css": "text/css"}


@app.route("/shared/<path:name>")
def shared(name: str) -> Response:
    """Serve a shared asset from the flowgames.viewer package's static dir."""
    mimetype = _SHARED_ASSETS.get(name)
    if mimetype is None:
        return Response("Not found", status=404)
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
    assert state is not None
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
    assert state is not None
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
    assert state is not None
    state.zero_all_commands()
    return jsonify({"ok": True})


@app.route("/stream/camera")
def stream_camera() -> Response:
    """MJPEG stream of the latest camera + flow composite."""
    state = _ctx.state
    assert state is not None

    def gen():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            jpeg = state.get_camera()
            if jpeg:
                yield boundary + jpeg + b"\r\n"
            time.sleep(0.1)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main() -> None:
    """Parse args, load config, start workers, and serve the dashboard."""
    parser = argparse.ArgumentParser(description="FlowGames dashboard server.")
    parser.add_argument(
        "--config",
        default="tests/hw_diagnostics/dashboard/configs/dashboard.yaml",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default loopback; a non-loopback bind such as "
        "0.0.0.0 must be explicit and requires a token).",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--token",
        default=None,
        help="Shared token required by the motor-command routes (falls back "
        "to FLOWGAMES_DASHBOARD_TOKEN; required for a non-loopback --host).",
    )
    args = parser.parse_args()

    # CLI flag wins over the environment; empty values mean "no token".
    _ctx.token = (
        args.token or os.environ.get("FLOWGAMES_DASHBOARD_TOKEN") or None
    )
    _validate_bind(args.host, _ctx.token)

    # Surface device-level worker logs (sensor/actuator init + errors) in the
    # terminal -- by default they only go to the goggles socket, so the console
    # shows nothing about node startup.
    gg.attach(
        gg.ConsoleHandler(name="flowgames.dashboard.console", level=gg.INFO),
        scopes=["flowgames"],
    )

    config = gg.load_configuration(args.config)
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
