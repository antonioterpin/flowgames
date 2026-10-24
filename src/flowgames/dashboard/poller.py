"""The dashboard's observer: pull env observations into the UI state.

The dashboard registers as an async, non-acting agent (like the browser
viewer) and polls ``get_obs`` at headroom over the fastest node. Each poll
ingests only the FRESH topics -- re-polled values must not masquerade as new
samples -- into :class:`~flowgames.dashboard.state.DashboardState`: torque
samples, per-motor commanded/feedback rows, and the camera + flow composite
JPEG. Node status badges mirror the env's component lifecycle, and the rate
badges are computed from the env-side arrival counts (immune to burst
coalescing in the freshness protocol, like the viewer's).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

import goggles as gg
import numpy as np

from flowgames.dashboard.state import DashboardState
from flowgames.dashboard.wiring import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    OBSERVER_AGENT_ID,
    DashboardPlan,
    action_topic,
    feedback_topic,
    torque_topic,
)
from flowgames.environment.finite_state_machine import ObsFreshness
from flowgames.rates import RATE_WINDOW_S
from flowgames.utils import advance_periodic_deadline, flag_to_bool

logger = gg.get_logger("flowgames.dashboard", scope="flowgames.dashboard")

# How often the rate badges are refreshed. The window they average over is
# the shared RATE_WINDOW_S, so the viewer and the dashboard agree.
_RATE_REPORT_S = 0.5

# Env component lifecycle -> the UI's status vocabulary. Fatal keeps its
# message appended; a state outside this table is shown verbatim.
_STATUS_MAP = {
    "starting": "starting",
    "processing": "starting",
    "ready": "ok",
    "terminated": "off",
}


class DashboardPoller(threading.Thread):
    """Poll the env as the ``dashboard`` observer agent and fill the state."""

    def __init__(
        self,
        *,
        get_obs: Callable[[str], dict[str, Any]],
        component_status: Callable[[], Mapping[str, Any]],
        state: DashboardState,
        plan: DashboardPlan,
        display_height: int = 360,
        render_hz: float = 10.0,
        magnitude_cap: float | None = None,
    ) -> None:
        """Wire the poller to the in-process env and the shared UI state.

        Args:
            get_obs: The env's ``get_obs`` (called in-process; the observer
                needs no RPC hop, it lives in the env's process).
            component_status: Snapshot of the env's per-component lifecycle
                states.
            state: Shared dashboard state the web routes read.
            plan: The wiring plan (topics, motor scales, poll rate).
            magnitude_cap: Fixed magnitude color maximum; None auto-scales.
            display_height: Per-panel height of the composite JPEG.
            render_hz: Maximum camera-composite rate. Observation ingestion
                and rate accounting remain at ``plan.pull_hz``.
        """
        super().__init__(daemon=True, name="dashboard-poll")
        self._get_obs = get_obs
        self._component_status = component_status
        self._state = state
        self._plan = plan
        self._magnitude_cap = magnitude_cap
        self._display_height = display_height
        self._render_period = 1.0 / render_hz if render_hz > 0.0 else 0.0
        self._next_render_at: float | None = None
        self._stop_event = threading.Event()
        # Latest commanded value per (actuator, motor), in native units, so
        # a feedback row always carries the freshest command alongside it.
        self._last_cmd: dict[tuple[str, int], float] = {}
        # Cumulative env-side arrival counts per topic: (t, count) samples.
        self._counts: dict[str, deque[tuple[float, int]]] = {}
        self._last_rate_report = 0.0
        self._latest_pair: np.ndarray | None = None
        self._latest_flow: np.ndarray | None = None

    def stop(self) -> None:
        """Ask the poller to exit after the current iteration."""
        self._stop_event.set()

    def run(self) -> None:
        """Poll until stopped or the env reports the run done."""
        period = 1.0 / self._plan.pull_hz
        deadline = time.perf_counter() + period
        while not self._stop_event.is_set():
            remaining = deadline - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
            deadline = advance_periodic_deadline(
                deadline=deadline,
                period=period,
                completed_at=time.perf_counter(),
            )
            try:
                feedback = self._get_obs(OBSERVER_AGENT_ID)
            except Exception as exc:
                logger.warning(f"dashboard observer poll failed: {exc}")
                continue
            self._update_status()
            if flag_to_bool(feedback.get("run_done", False)):
                logger.info("env reported run done; observer exiting.")
                return
            if not flag_to_bool(feedback.get("ready", False)):
                continue
            obs = feedback.get("observation") or {}
            fresh = self._fresh_topics(feedback)
            self._ingest_counts(feedback.get("obs_counts"))
            self._ingest(obs, fresh)

    @staticmethod
    def _fresh_topics(feedback: dict[str, Any]) -> set[str]:
        """The topics this poll delivered as fresh samples."""
        freshness = feedback.get("obs_freshness")
        if freshness is None:
            return set()
        fresh = ObsFreshness.FRESH.value
        return {topic for topic, status in freshness if status == fresh}

    # ---- status + rates -------------------------------------------------

    def _update_status(self) -> None:
        """Mirror the env's component lifecycle into the UI badges."""
        for name, status in self._component_status().items():
            env_state = str(getattr(status, "state", None))
            if env_state in ("fatal", "error"):
                message = getattr(status, "error_message", None) or env_state
                self._state.set_status(name, f"error: {message}")
            else:
                self._state.set_status(
                    name, _STATUS_MAP.get(env_state, env_state)
                )

    def _ingest_counts(self, obs_counts: Any, now: float | None = None) -> None:
        """Track arrival counts and refresh the rate badges ~2x/s."""
        if obs_counts is None:
            return
        now = time.perf_counter() if now is None else now
        for topic, count in dict(obs_counts).items():
            samples = self._counts.setdefault(topic, deque())
            samples.append((now, int(count)))
            while samples and samples[0][0] < now - RATE_WINDOW_S:
                samples.popleft()
        if now - self._last_rate_report < _RATE_REPORT_S:
            return
        self._last_rate_report = now
        for topic, node in self._plan.topic_nodes.items():
            samples = self._counts.get(topic)
            if not samples or len(samples) < 2:
                continue
            (t0, c0), (t1, c1) = samples[0], samples[-1]
            if t1 > t0:
                self._state.set_rate(node, (c1 - c0) / (t1 - t0))

    # ---- observation ingest ---------------------------------------------

    def _ingest(  # noqa: PLR0912 - one pass over a heterogeneous obs dict
        self,
        obs: dict[str, Any],
        fresh: set[str],
        now: float | None = None,
    ) -> None:
        """Store one poll's fresh samples into the UI state."""
        plan = self._plan
        for topic, node in plan.topic_nodes.items():
            if topic == torque_topic(node) and topic in fresh:
                self._state.push_torque(node, float(obs[topic]))

        for name, motor_ids in plan.actuator_motors.items():
            has_feedback = plan.actuator_feedback[name]
            act_topic = action_topic(name)
            if act_topic in fresh:
                commands = np.asarray(obs[act_topic]).ravel()
                for i, mid in enumerate(motor_ids):
                    if i >= len(commands):
                        break
                    native = float(commands[i]) * plan.norm_max[name][mid]
                    self._last_cmd[(name, mid)] = native
                    if not has_feedback:
                        self._state.push_motor(name, mid, native, None)
            fb_topic = feedback_topic(name)
            if has_feedback and fb_topic in fresh:
                values = np.asarray(obs[fb_topic]).ravel()
                for i, mid in enumerate(motor_ids):
                    fb = float(values[i]) if i < len(values) else None
                    if fb is not None and not np.isfinite(fb):
                        # None (not NaN): NaN serializes to an invalid-JSON
                        # token that breaks the browser's parser.
                        fb = None
                    self._state.push_motor(
                        name, mid, self._last_cmd.get((name, mid), 0.0), fb
                    )

        if IMAGES_TOPIC in fresh:
            self._latest_pair = np.asarray(obs[IMAGES_TOPIC])
        if FLOW_TOPIC in fresh:
            self._latest_flow = np.asarray(obs[FLOW_TOPIC])

        # Component acquisition, arrival counts, and W&B stay at their full
        # configured rates. Cap UI sampling and this expensive visualization
        # (flow transforms + resize + JPEG), which runs in the env process.
        camera_fresh = IMAGES_TOPIC in fresh or FLOW_TOPIC in fresh
        if not camera_fresh:
            return
        now = time.perf_counter() if now is None else now
        if self._next_render_at is not None and now < self._next_render_at:
            return
        if self._latest_pair is not None and self._latest_flow is not None:
            self._state.set_camera(
                compose_jpeg(
                    self._latest_pair[..., -1],
                    self._latest_flow,
                    target_h=self._display_height,
                    magnitude_cap=self._magnitude_cap,
                )
            )
            self._next_render_at = now + self._render_period


def compose_jpeg(
    image: Any,
    flow: Any,
    target_h: int = 360,
    magnitude_cap: float | None = None,
) -> bytes:
    """Build a [grayscale | flow magnitude | vorticity] side-by-side JPEG.

    A 100-pixel footer adds dimensions and numeric color scales.
    ``target_h`` sets the per-panel image height (smaller = lighter render +
    less data to the browser).
    """
    # cv2 is heavy; it loads on the first render only.
    import cv2  # noqa: PLC0415

    if magnitude_cap is not None and (
        not np.isfinite(magnitude_cap) or magnitude_cap <= 0
    ):
        raise ValueError("magnitude_cap must be finite and positive, or None")

    image_h, image_w = image.shape[:2]
    gray = np.clip(image, 0, 255).astype(np.uint8)

    def _fit(bgr: Any) -> Any:
        scale = target_h / bgr.shape[0]
        return cv2.resize(bgr, (int(bgr.shape[1] * scale), target_h))

    gray = _fit(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    # flow magnitude -> sequential JET (0 = blue, fast = red).
    mag = np.linalg.norm(flow, axis=-1)
    mag_max = (
        float(mag.max()) if magnitude_cap is None else float(magnitude_cap)
    )
    mag_n = np.clip(mag / (mag_max or 1.0), 0, 1)
    mag_u8 = (mag_n * 255).astype(np.uint8)
    heat = _fit(cv2.applyColorMap(mag_u8, cv2.COLORMAP_JET))

    # vorticity (dv/dx - du/dy) -> symmetric map (zero = mid, CW/CCW = ends).
    u, v = flow[..., 0], flow[..., 1]
    vort = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    vort_max = float(np.abs(vort).max())
    vort_n = np.clip(vort / (vort_max or 1.0), -1, 1)
    vort_u8 = (vort_n * 127.5 + 127.5).astype(np.uint8)
    swirl = _fit(cv2.applyColorMap(vort_u8, cv2.COLORMAP_JET))

    def _legend(
        panel: Any,
        title: str,
        units: str,
        low: float,
        high: float,
        *,
        midpoint: bool = False,
        fixed: bool = False,
    ) -> Any:
        width = panel.shape[1]
        footer = np.full((100, width, 3), 248, dtype=np.uint8)

        def text(label: str, x: int, y: int) -> None:
            cv2.putText(
                footer,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (65, 55, 40),
                1,
                cv2.LINE_AA,
            )

        text(title, 10, 18)
        text(units, 10, 37)
        if width > 24:
            ramp = np.linspace(0, 255, width - 20).astype(np.uint8)[None, :]
            bar = cv2.applyColorMap(
                np.repeat(ramp, 12, axis=0), cv2.COLORMAP_JET
            )
            footer[46:58, 10 : width - 10] = bar
            text(f"{low if low else 0.0:.3g}", 10, 76)
            label = f"{high:.3g}"
            label_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[
                0
            ][0]
            text(label, max(10, width - 10 - label_w), 76)
            if midpoint:
                text("0", width // 2 - 4, 76)
        text(
            (
                "Fixed scale (higher values clipped)"
                if fixed
                else "Auto-scaled each frame"
            ),
            10,
            94,
        )
        return cv2.vconcat([panel, footer])

    camera_footer = np.full((100, gray.shape[1], 3), 248, dtype=np.uint8)
    for y, label in (
        (20, f"Camera: {image_w} x {image_h} px"),
        (42, "Grayscale intensity: 0 - 255"),
        (64, f"Flow grid: {flow.shape[1]} x {flow.shape[0]}"),
    ):
        cv2.putText(
            camera_footer,
            label,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (65, 55, 40),
            1,
            cv2.LINE_AA,
        )
    gray = cv2.vconcat([gray, camera_footer])
    heat = _legend(
        heat,
        "Flow magnitude",
        "Estimator displacement units / pair",
        0.0,
        mag_max,
        fixed=magnitude_cap is not None,
    )
    swirl = _legend(
        swirl,
        "Vorticity (dv/dx - du/dy)",
        "Flow units / grid cell",
        -vort_max,
        vort_max,
        midpoint=True,
    )
    composite = cv2.hconcat([gray, heat, swirl])
    ok, buf = cv2.imencode(".jpg", composite, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else b""
