"""Thread-safe shared state between the dashboard's observer and the web app.

The observer poller writes measurements, feedback rows and camera frames
here; the Flask handlers read snapshots for ``/api/state`` and the MJPEG
stream. Motor commands do not pass through this state: the web routes push
them straight to the per-actuator agents over their command RPC.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import TypeAlias

TorqueSample: TypeAlias = tuple[int, float, float]
MotorSample: TypeAlias = tuple[int, float, float, float | None]


class DashboardState:
    """Central, lock-guarded state shared by the poller and the web app."""

    def __init__(self, torque_window: int, motor_window: int) -> None:
        """Initialize empty state.

        Args:
            torque_window: Max samples kept per torque sensor.
            motor_window: Max samples kept per motor (command + feedback).
        """
        self._lock = threading.Lock()
        self._torque_window = torque_window
        self._motor_window = motor_window
        self._torque: dict[str, deque[TorqueSample]] = {}
        self._motor_hist: dict[str, deque[MotorSample]] = {}
        self._history_id = uuid.uuid4().hex
        self._cursor = 0
        self._motor_max: dict[str, float] = {}
        self._camera_jpeg: bytes | None = None
        self._status: dict[str, str] = {}
        self._rates: dict[str, float] = {}
        self._t0 = time.perf_counter()

    def now(self) -> float:
        """Seconds since the dashboard started (shared clock for plots)."""
        return time.perf_counter() - self._t0

    # ---- torque ---------------------------------------------------------
    def push_torque(self, name: str, value: float) -> None:
        """Append one torque sample for ``name`` to its sliding window."""
        with self._lock:
            dq = self._torque.get(name)
            if dq is None:
                dq = deque(maxlen=self._torque_window)
                self._torque[name] = dq
            self._cursor += 1
            dq.append((self._cursor, self.now(), value))

    def torque_snapshot(self) -> dict[str, list[tuple[float, float]]]:
        """Return ``{sensor_name: [[t, value], ...]}`` for all sensors."""
        with self._lock:
            return {
                name: [(timestamp, value) for _, timestamp, value in dq]
                for name, dq in self._torque.items()
            }

    # ---- per-motor UI bounds --------------------------------------------
    def set_motor_max(
        self, actuator: str, motor_id: int, max_rpm: float
    ) -> None:
        """Record a motor's physical max speed (RPM) for UI bounds/labels."""
        with self._lock:
            self._motor_max[f"{actuator}/{motor_id}"] = float(max_rpm)

    def motor_max_snapshot(self) -> dict[str, float]:
        """Return ``{"actuator/id": max_rpm}`` for every known motor."""
        with self._lock:
            return dict(self._motor_max)

    # ---- per-motor history (poller -> UI plots) -------------------------
    def push_motor(
        self,
        actuator: str,
        motor_id: int,
        target: float,
        feedback: float | None,
    ) -> None:
        """Append one (commanded, feedback) sample for a motor's window."""
        key = f"{actuator}/{motor_id}"
        with self._lock:
            dq = self._motor_hist.get(key)
            if dq is None:
                dq = deque(maxlen=self._motor_window)
                self._motor_hist[key] = dq
            self._cursor += 1
            dq.append((self._cursor, self.now(), target, feedback))

    def motor_hist_snapshot(
        self,
    ) -> dict[str, list[tuple[float, float, float | None]]]:
        """Return ``{"actuator/id": [[t, target, feedback], ...]}``."""
        with self._lock:
            return {
                key: [
                    (timestamp, target, feedback)
                    for _, timestamp, target, feedback in dq
                ]
                for key, dq in self._motor_hist.items()
            }

    def history_snapshot(self, since: int | None = None) -> tuple[
        str,
        int,
        dict[str, list[list[float]]],
        dict[str, list[list[float | None]]],
    ]:
        """Atomically return plot histories newer than a server cursor.

        The immutable history ID identifies this state instance. A cursor
        identifies the last mutation included in a response. Samples are
        selected strictly after ``since``, so using the returned cursor for
        the next request neither repeats nor skips a boundary sample.
        Omitting ``since`` returns each stream's retained window.
        """
        with self._lock:
            cursor = self._cursor
            torque = {
                name: [
                    [timestamp, value]
                    for sequence, timestamp, value in samples
                    if since is None or sequence > since
                ]
                for name, samples in self._torque.items()
            }
            motors = {
                key: [
                    [timestamp, target, feedback]
                    for sequence, timestamp, target, feedback in samples
                    if since is None or sequence > since
                ]
                for key, samples in self._motor_hist.items()
            }
            return self._history_id, cursor, torque, motors

    # ---- camera ---------------------------------------------------------
    def set_camera(self, jpeg: bytes) -> None:
        """Store the latest camera/flow composite as JPEG bytes."""
        with self._lock:
            self._camera_jpeg = jpeg

    def get_camera(self) -> bytes | None:
        """Return the latest camera JPEG (or None if not available yet)."""
        with self._lock:
            return self._camera_jpeg

    # ---- node status ----------------------------------------------------
    def set_status(self, node: str, status: str) -> None:
        """Set a node's status string.

        Vocabulary: ``starting`` / ``ok`` / ``off`` (disabled in config) /
        ``warn: ...`` (transient trouble) / ``missing: ...`` (not detected
        at setup -- the frontend hides the node) / ``error: ...`` (broke
        after being online -- stays visible).
        """
        with self._lock:
            self._status[node] = status

    def status_snapshot(self) -> dict[str, str]:
        """Return ``{node: status}`` for every registered node."""
        with self._lock:
            return dict(self._status)

    # ---- measured loop rate ---------------------------------------------
    def set_rate(self, node: str, hz: float) -> None:
        """Record a node's measured loop frequency (Hz)."""
        with self._lock:
            self._rates[node] = float(hz)

    def rate_snapshot(self) -> dict[str, float]:
        """Return ``{node: measured_hz}`` for every running node."""
        with self._lock:
            return dict(self._rates)
