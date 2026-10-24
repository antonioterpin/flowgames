"""FlowGames dashboard -- Flask web app over the FlowGamesEnvironment.

The dashboard detects what is connected, instantiates the same
``FlowGamesEnvironment`` the demos run (every node in its own process with
the production launcher; in sim, everything), and serves a single-page UI: a
sliding-window torque plot per sensor, per-motor sinusoid controls (bias /
amplitude / frequency, each independent) with an overlaid commanded-vs-
feedback speed plot, and a live camera + flow stream. The page's data comes
from polling the env as an async observer agent (like the browser viewer);
motor commands go to per-actuator agent processes over their command RPC.
Metrics, timing series, and the W&B opt-in all come from the environment,
so a dashboard session has the same properties as a demo run.

    uv run --extra dev python -m flowgames.dashboard.app \
        --config tests/hw_diagnostics/configs/dashboard.yaml
"""

from __future__ import annotations

import os

# jax (pulled in by the camera node) must not pre-allocate the GPU.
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

from flowgames.dashboard import wiring
from flowgames.dashboard.state import DashboardState
from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from flowgames.rates import DEFAULT_UI_HZ

app = Flask(__name__)

logger = gg.get_logger("flowgames.dashboard", scope="flowgames.dashboard")

# One stamp per dashboard process, taken at import: it names the W&B
# training run and the session's on-disk store directory, so a session's
# data and its run correlate.
SESSION_STAMP = time.strftime("%Y-%m-%d_%H-%M-%S")


class _Ctx:
    """Holds the app's runtime objects (set once at startup, then read-only)."""

    def __init__(self) -> None:
        self.state: DashboardState | None = None
        self.layout: dict[str, Any] = {}
        self.plan: wiring.DashboardPlan | None = None
        self.env: Any = None
        self.poller: Any = None
        self.commands: _AgentCommands | None = None


_ctx = _Ctx()


class _AgentCommands:
    """Portal clients to the per-actuator agents' command RPC servers."""

    def __init__(self, command_ports: dict[str, int]) -> None:
        """Remember the ports; clients connect lazily on first use."""
        self._ports = dict(command_ports)
        self._clients: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _client(self, actuator: str) -> Any:
        """The (cached) command client for one actuator's agent."""
        import portal  # noqa: PLC0415 - RPC stack only on first command

        with self._lock:
            client = self._clients.get(actuator)
            if client is None:
                client = portal.Client(
                    f"127.0.0.1:{self._ports[actuator]}",
                    name=f"dashboard-commands-{actuator}",
                    logging=False,
                    maxinflight=1,
                )
                self._clients[actuator] = client
            return client

    def set_command(
        self,
        actuator: str,
        motor_id: int,
        *,
        bias: float,
        amplitude: float,
        freq_hz: float,
    ) -> bool:
        """Push one motor's normalized sinusoid parameters to its agent."""
        if actuator not in self._ports:
            return False
        try:
            return bool(
                self._client(actuator)
                .set_command(
                    {
                        "motor_id": motor_id,
                        "bias": bias,
                        "amplitude": amplitude,
                        "freq_hz": freq_hz,
                    }
                )
                .result()
            )
        except Exception as exc:
            logger.warning(f"{actuator}: command push failed ({exc})")
            return False

    def zero_all(self) -> bool:
        """Emergency: zero every motor of every actuator."""
        ok = True
        for actuator in self._ports:
            try:
                self._client(actuator).zero_all(True).result()
            except Exception as exc:
                ok = False
                logger.warning(f"{actuator}: zero_all failed ({exc})")
        return ok

    def close(self) -> None:
        """Close every connected client."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass


def _window_seconds(config: dict[str, Any]) -> float:
    """Sliding-window span shared by all plots (top-level; legacy fallback)."""
    if "window_seconds" in config:
        return float(config["window_seconds"])
    return float(config.get("torque", {}).get("window_seconds", 20))


def _history_window_size(window_s: float, pull_hz: float) -> int:
    """Number of observer samples needed for the visible plot window."""
    return max(int(window_s * max(pull_hz, 1.0)), 1)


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

    Actuators whose motor list is empty (nothing configured, or detection
    found nothing) are dropped here so no dead panel is ever rendered;
    nodes that fail later are hidden dynamically by the frontend from
    their ``missing`` status instead.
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
        "ui_hz": float(config.get("ui_hz", DEFAULT_UI_HZ)),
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
    """Return retained or cursor-incremental plot state and node status."""
    state = _ctx.state
    assert state is not None, "dashboard state is None in api_state"
    try:
        since = int(request.args["since"])
    except (KeyError, ValueError):
        since = None
    history_id, cursor, torque, motors = state.history_snapshot(since)
    return jsonify(
        _json_safe(
            {
                "now": state.now(),
                "history_id": history_id,
                "cursor": cursor,
                "torque": torque,
                "motors": motors,
                "motor_max": state.motor_max_snapshot(),
                "status": state.status_snapshot(),
                "rates": state.rate_snapshot(),
            }
        )
    )


@app.route("/api/actuators/<name>/<int:motor_id>", methods=["POST"])
def api_command(name: str, motor_id: int) -> Response:
    """Set the sinusoid command (bias / amplitude / freq) for one motor.

    The UI works in the actuator's native units (RPM for the speed motors,
    throttle for an ESC); the push to the actuator's agent is normalized by
    the motor's native max -- the same convention every agent on the env's
    action plane uses. The agent clamps the instantaneous value to the
    safety/UI cap, so an out-of-range value clamps, never silently scales.
    """
    plan = _ctx.plan
    commands = _ctx.commands
    assert plan is not None, "dashboard plan is None in api_command"
    assert commands is not None, "agent commands are None in api_command"
    body = request.get_json(force=True, silent=True) or {}
    norm_max = plan.norm_max.get(name, {}).get(motor_id)
    if norm_max is None:
        return jsonify({"ok": False, "error": "unknown motor"})
    ok = commands.set_command(
        name,
        motor_id,
        bias=float(body.get("bias", 0.0)) / norm_max,
        amplitude=float(body.get("amplitude", 0.0)) / norm_max,
        freq_hz=float(body.get("freq_hz", 0.0)),
    )
    return jsonify({"ok": ok})


@app.route("/api/stop", methods=["POST"])
def api_stop() -> Response:
    """Emergency: zero every motor command immediately."""
    commands = _ctx.commands
    assert commands is not None, "agent commands are None in api_stop"
    return jsonify({"ok": commands.zero_all()})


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


def _apply_topic_hz_override(
    config: dict[str, Any], topic_hz: float | None
) -> None:
    """Override every dashboard publisher and command loop rate."""
    if topic_hz is None:
        return
    if topic_hz <= 0.0:
        raise ValueError("--topic-hz must be positive")
    rate_hz = float(topic_hz)
    torque = config.get("torque")
    if torque is not None:
        torque["sampling_hz"] = rate_hz
    for actuator in config.get("actuators", []):
        actuator["sampling_hz"] = rate_hz
    camera = config.get("camera")
    if camera is not None:
        camera["sampling_hz"] = rate_hz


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
    period = None if log_full_s == 0.0 else log_full_s
    camera["log_full_s"] = {"image": period, "flow": period}


def _use_wandb() -> bool:
    """The ``FLOWGAMES_USE_WANDB`` opt-in (same flag as the viewer demos)."""
    return os.environ.get("FLOWGAMES_USE_WANDB", "").lower() in (
        "1",
        "true",
        "yes",
    )


def _publish_session_artifact() -> None:
    """Register the session's local log as a W&B artifact on shutdown.

    The local storage under ``results/dashboard/<session>/`` holds the
    session's exact data: metrics as JSONL, the captured PIV pairs, the
    flow estimates as raw ``.npy``. With the ``FLOWGAMES_USE_WANDB``
    opt-in that directory is uploaded byte-exact as a
    ``dashboard-session`` artifact of the session's run family, so the
    data can be pulled back from W&B for postprocessing. Runs before the
    env teardown so the env's W&B handler is still attached.
    """
    if not _use_wandb():
        return
    session_dir = Path("results/dashboard") / SESSION_STAMP
    if not session_dir.exists():
        return
    metrics = gg.get_logger(
        "flowgames.dashboard",
        scope="flowgames.dashboard",
        with_metrics=True,
        config_wandb={"node_id": "dashboard", "type": "episodes"},
    )
    # A path-mapping payload is the W&B artifact contract: the tree at
    # ``path`` is uploaded recursively. Artifacts are step-less in the
    # W&B integration; the local log stores the mapping as a manifest.
    metrics.artifact(
        {
            "path": str(session_dir),
            "name": f"dashboard-{SESSION_STAMP}",
            "type": "dashboard-session",
        },
        step=0,
        format="json",
        async_mode=False,
    )


def _seed_statuses(
    config: dict[str, Any],
    plan: wiring.DashboardPlan,
    state: DashboardState,
) -> None:
    """Set the pre-env statuses: off, not-detected, and starting nodes."""
    for a in config.get("actuators", []):
        if not a.get("enabled"):
            state.set_status(a["name"], "off")
    for name, reason in plan.missing.items():
        state.set_status(name, f"missing: {reason}")
    for comp in plan.components:
        state.set_status(comp.name, "starting")


def _bootstrap_env() -> None:
    """Bring the env up in the background, then start the observer.

    The web server comes up immediately (every node badge on "starting");
    a setup failure is a real fault of a detected node -- the env fails
    fast and every spec'd node reports the error on the page.
    """
    env = _ctx.env
    poller = _ctx.poller
    state = _ctx.state
    plan = _ctx.plan
    assert env is not None and poller is not None, "env/poller unset"
    assert state is not None and plan is not None, "state/plan unset"
    try:
        env.setup()
    except Exception as exc:
        logger.error(f"environment setup failed: {exc!r}")
        for comp in plan.components:
            state.set_status(comp.name, f"error: {exc}")
        return
    poller.start()


def main() -> None:
    """Parse args, detect nodes, wire the env, and serve the dashboard."""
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
        "--topic-hz",
        type=float,
        default=None,
        help=(
            "Override torque, actuator feedback/commands, and camera rates "
            "for this session on either backend; defaults come from YAML."
        ),
    )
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

    # Surface node lifecycle + failure logs in the terminal -- by default
    # they only go to the goggles sinks.
    attach_console()
    # Register for post-crash recovery (`python -m flowgames.pids`); the
    # atexit hook removes the record on every clean exit.
    track_current_process("dashboard")
    _attach_session_storage()

    # Defer diagnostic configuration loading until the server is started.
    from tests.hw_diagnostics._harness import (  # noqa: PLC0415
        load_local_config,
    )

    config = load_local_config("dashboard", path=args.config)
    _apply_topic_hz_override(config, args.topic_hz)
    _apply_capture_override(config, args.log_full_s)
    wiring.detect_nodes(config)
    plan = wiring.build_plan(config)

    window_s = _window_seconds(config)
    history_window = _history_window_size(window_s, plan.pull_hz)

    state = DashboardState(
        torque_window=history_window,
        motor_window=history_window,
    )
    _ctx.state = state
    _ctx.layout = _build_layout(config)
    _ctx.plan = plan
    _ctx.commands = _AgentCommands(plan.command_ports)
    _seed_statuses(config, plan, state)
    for name, caps in plan.cap_native.items():
        for motor_id, cap in caps.items():
            state.set_motor_max(name, motor_id, cap)

    env = wiring.build_environment(
        plan,
        use_wandb=_use_wandb(),
        session_stamp=SESSION_STAMP,
        extra_ports={args.port: "dashboard HTTP"},
    )
    _ctx.env = env

    # The poller runs in this process as the env's observer agent -- no RPC
    # hop; the composite render is imported here to keep app import light.
    from flowgames.dashboard.poller import DashboardPoller  # noqa: PLC0415

    _ctx.poller = DashboardPoller(
        get_obs=env.get_obs,
        component_status=lambda: env.state.component_status,
        state=state,
        plan=plan,
        display_height=int(config.get("camera", {}).get("display_height", 360)),
        render_hz=float(config.get("ui_hz", DEFAULT_UI_HZ)),
        magnitude_cap=config.get("camera", {}).get("magnitude_cap"),
    )
    threading.Thread(
        target=_bootstrap_env, name="dashboard-env-setup", daemon=True
    ).start()

    # SIGTERM (kill) behaves like Ctrl-C so the finally below always runs --
    # otherwise the env's processes are killed without their teardown and the
    # hardware (spinning motors, lit laser) is left live.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    try:
        app.run(host=args.host, port=args.port, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown()


def _raise_keyboard_interrupt(_signum: int, _frame: Any) -> None:
    """SIGTERM handler: re-raise as KeyboardInterrupt to unwind app.run()."""
    raise KeyboardInterrupt


def _shutdown() -> None:
    """Tear the session down (idempotent, safe-off).

    The env's teardown puts every node into its safe state (motors zeroed,
    laser disabled, torque stream stopped) and joins its processes; the
    force-kill sweep guarantees nothing orphans even if a node wedges. The
    session artifact is published before the env closes so the env-owned
    W&B handler is still attached; goggles finishes last -- that is what
    drains the bus and finalizes the W&B run.
    """
    if getattr(_shutdown, "_done", False):
        return
    _shutdown._done = True  # type: ignore[attr-defined]
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if _ctx.poller is not None:
        _ctx.poller.stop()
    if _ctx.commands is not None:
        _ctx.commands.close()
    try:
        _publish_session_artifact()
    finally:
        env = _ctx.env
        if env is not None:
            # Teardown-only helper; imported here so the web app can be
            # imported (and unit-tested) without the env stack.
            from flowgames.environment.assemble import (  # noqa: PLC0415
                force_kill_spawned,
            )

            try:
                env.request_shutdown(wait=True, timeout=30.0)
            finally:
                try:
                    force_kill_spawned(env, tag="dashboard")
                finally:
                    gg.finish()


if __name__ == "__main__":
    main()
