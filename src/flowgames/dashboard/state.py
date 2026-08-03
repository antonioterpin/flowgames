"""Thread-safe shared state between the dashboard workers and the web app.

Workers (torque/actuator/camera) write measurements, feedback and frames here;
the Flask handlers read snapshots for ``/api/state`` and the MJPEG stream, and
write per-motor sinusoid commands that the actuator workers read each loop.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class MotorCommand:
    """A per-motor sinusoid: ``bias + amplitude * sin(2*pi*freq*t)`` (norm)."""

    bias: float = 0.0
    amplitude: float = 0.0
    freq_hz: float = 0.0


class DashboardState:
    """Central, lock-guarded state shared by all workers and the web app."""

    def __init__(self, torque_window: int, motor_window: int) -> None:
        """Initialize empty state.

        Args:
            torque_window: Max samples kept per torque sensor.
            motor_window: Max samples kept per motor (command + feedback).
        """
        self._lock = threading.Lock()
        self._torque_window = torque_window
        self._motor_window = motor_window
        self._torque: dict[str, deque] = {}
        self._commands: dict[str, MotorCommand] = {}
        self._motor_hist: dict[str, deque] = {}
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
            dq.append((self.now(), value))

    def torque_snapshot(self) -> dict[str, list[list[float]]]:
        """Return ``{sensor_name: [[t, value], ...]}`` for all sensors."""
        with self._lock:
            return {name: list(dq) for name, dq in self._torque.items()}

    # ---- per-motor commands (UI -> actuator workers) --------------------
    def set_command(
        self,
        actuator: str,
        motor_id: int,
        bias: float,
        amplitude: float,
        freq_hz: float,
    ) -> None:
        """Set a motor's sinusoid command in RPM.

        Bias/amplitude are in RPM (the actuator worker clamps the resulting
        speed to the motor's physical max before commanding it -- so an
        out-of-range value clamps to the motor max, never silently to full).
        """
        with self._lock:
            self._commands[f"{actuator}/{motor_id}"] = MotorCommand(
                bias=bias,
                amplitude=max(0.0, amplitude),
                freq_hz=max(0.0, freq_hz),
            )

    def get_command(self, actuator: str, motor_id: int) -> MotorCommand:
        """Return the current command for one motor (zeros if unset)."""
        with self._lock:
            return self._commands.get(f"{actuator}/{motor_id}", MotorCommand())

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

    def zero_all_commands(self) -> None:
        """Reset every motor command to zero (used by the stop button)."""
        with self._lock:
            for key in self._commands:
                self._commands[key] = MotorCommand()

    # ---- per-motor history (workers -> UI plots) ------------------------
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
            dq.append((self.now(), target, feedback))

    def motor_hist_snapshot(self) -> dict[str, list[list[float]]]:
        """Return ``{"actuator/id": [[t, target, feedback], ...]}``."""
        with self._lock:
            return {k: list(dq) for k, dq in self._motor_hist.items()}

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
