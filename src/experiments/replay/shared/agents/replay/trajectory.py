"""Time-keyed action trajectory in fixed-rate or per-event form."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ReplayTrajectory:
    """Time-keyed action trajectory in fixed-rate or per-event form.

    Fields are considered immutable after construction. Use the
    ``from_dense`` / ``from_events`` classmethods or :func:`load_trajectory`
    to build instances; do not populate the dense/event fields directly.

    Attributes:
        motor_names: Motor names in the order they should be emitted.
        rate_hz: Tick rate for fixed-rate mode (``None`` for per-event).
        dense: Per-motor dense arrays (fixed-rate mode only).
        events: Per-motor sorted ``(t, value)`` tuples (per-event mode).
        initial: Starting value per motor, used for ``t`` before the
            first event in per-event mode.
    """

    motor_names: tuple[str, ...]
    rate_hz: float | None = None
    dense: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    events: dict[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    initial: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dense(
        cls,
        dense: dict[str, NDArray[np.float64]],
        *,
        rate_hz: float,
        motor_names: tuple[str, ...] | None = None,
    ) -> ReplayTrajectory:
        """Build a fixed-rate trajectory from per-motor dense arrays."""
        if not math.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError("rate_hz must be positive and finite")
        names = (
            tuple(motor_names)
            if motor_names is not None
            else tuple(dense.keys())
        )
        missing = [n for n in names if n not in dense]
        if missing:
            raise ValueError(f"Motors {missing} missing from trajectory")
        resolved: dict[str, NDArray[np.float64]] = {}
        initial: dict[str, float] = {}
        for name in names:
            arr = np.asarray(dense[name], dtype=np.float64).reshape(-1)
            if arr.size == 0:
                raise ValueError(f"Motor '{name}': empty trajectory")
            _validate_range(arr, name)
            resolved[name] = arr
            initial[name] = float(arr[0])
        return cls(
            motor_names=names,
            rate_hz=float(rate_hz),
            dense=resolved,
            events={},
            initial=initial,
        )

    @classmethod
    def from_events(
        cls,
        events: dict[str, list[tuple[float, float]]],
        *,
        motor_names: tuple[str, ...] | None = None,
    ) -> ReplayTrajectory:
        """Build a per-event trajectory from unsorted per-motor event lists."""
        names = (
            tuple(motor_names)
            if motor_names is not None
            else tuple(sorted(events.keys()))
        )
        missing = [n for n in names if n not in events]
        if missing:
            raise ValueError(f"Motors {missing} missing from trajectory")
        sorted_events: dict[str, tuple[tuple[float, float], ...]] = {}
        initial: dict[str, float] = {}
        for name in names:
            evts = sorted(events[name], key=lambda e: e[0])
            if any(not math.isfinite(t) or t < 0 for t, _ in evts):
                raise ValueError(
                    f"Motor '{name}': event times must be "
                    "finite and nonnegative"
                )
            _validate_range(np.asarray([value for _, value in evts]), name)
            sorted_events[name] = tuple(evts)
            initial[name] = float(evts[0][1]) if evts else 0.0
        return cls(
            motor_names=names,
            rate_hz=None,
            dense={},
            events=sorted_events,
            initial=initial,
        )

    @property
    def is_fixed_rate(self) -> bool:
        """True if this trajectory uses fixed-rate dense sampling."""
        return self.rate_hz is not None

    def duration(self) -> float:
        """Return the total duration (seconds) of the trajectory."""
        if self.is_fixed_rate:
            assert (
                self.rate_hz is not None
            ), "rate_hz is None on a fixed-rate trajectory in duration"
            n = max((arr.shape[0] for arr in self.dense.values()), default=0)
            return (n - 1) / self.rate_hz if n > 0 else 0.0
        return max(
            (evts[-1][0] for evts in self.events.values() if evts), default=0.0
        )

    def is_exhausted(self, t: float) -> bool:
        """Return True if ``t`` is past the last command of the trajectory."""
        return t > self.duration()

    def command_at(self, t: float) -> dict[str, float]:
        """Return ``{motor_name: normalised_value}`` at elapsed time ``t``.

        When ``t`` is past the end of the trajectory each motor holds its
        last value (the caller decides whether to keep emitting or stop).
        """
        if self.is_fixed_rate:
            assert (
                self.rate_hz is not None
            ), "rate_hz is None on a fixed-rate trajectory in command_at"
            out: dict[str, float] = {}
            for name in self.motor_names:
                arr = self.dense[name]
                idx = int(t * self.rate_hz)
                idx = max(idx, 0)
                if idx >= arr.shape[0]:
                    idx = arr.shape[0] - 1
                out[name] = float(arr[idx])
            return out
        out = {}
        for name in self.motor_names:
            evts = self.events[name]
            value = self.initial[name]
            if evts:
                times = [e[0] for e in evts]
                idx = bisect.bisect_right(times, t) - 1
                if idx >= 0:
                    value = evts[idx][1]
            out[name] = float(value)
        return out


def _validate_range(arr: NDArray[np.float64], name: str) -> None:
    if arr.size == 0:
        return
    if (
        not np.isfinite(arr).all()
        or float(arr.min()) < -1.0
        or float(arr.max()) > 1.0
    ):
        raise ValueError(
            f"Motor '{name}': values must be finite and in [-1, 1]"
        )
