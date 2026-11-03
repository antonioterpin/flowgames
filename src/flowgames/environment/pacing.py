"""Per-agent RPC interval gates sharing the environment's lifecycle wakeup."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class IntervalGate:
    """Serialize one agent's RPC stream and enforce a minimum elapsed time.

    The caller counts waiting calls as active RPCs, so episode reset cannot
    race them. Lifecycle transitions notify the shared condition and cancel
    waits. Observation gates mark admission; action gates mark actual dispatch.
    """

    def __init__(
        self,
        interval_s: float,
        condition: threading.Condition,
        cancelled: Callable[[], bool],
    ) -> None:
        """Configure the interval and the environment's lifecycle condition."""
        self._interval_s = interval_s
        self._condition = condition
        self._cancelled = cancelled
        self._last_time: float | None = None
        self._busy = False

    def acquire(self, *, mark: bool = False) -> bool:
        """Wait until eligible; return False when lifecycle cancels the call."""
        with self._condition:
            while not self._cancelled():
                remaining = self.remaining_s()
                if not self._busy and remaining <= 0.0:
                    self._busy = True
                    if mark:
                        self._last_time = time.perf_counter()
                    return True
                self._condition.wait(None if self._busy else remaining)
            return False

    def remaining_s(self) -> float:
        """Read the remaining delay from the latest atomic timestamp value."""
        last_time = self._last_time
        if last_time is None:
            return 0.0
        return max(0.0, last_time + self._interval_s - time.perf_counter())

    def mark(self) -> None:
        """Record an applied action, including one released by another agent."""
        with self._condition:
            self._last_time = time.perf_counter()

    def release(self) -> None:
        """Release the RPC stream after success, denial, or an exception."""
        with self._condition:
            self._busy = False
            self._condition.notify_all()

    def reset(self) -> None:
        """Start an episode without a previous interval (after RPC drain)."""
        with self._condition:
            self._last_time = None
