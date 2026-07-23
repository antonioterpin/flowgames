"""Unit tests for :mod:`flowgames.utils`."""

from __future__ import annotations

import time

import pytest

from flowgames.utils import align_to_period_grid


def test_period_zero_past_start_returns_unchanged() -> None:
    """A zero period has no grid: return start unchanged, never spin.

    This is the defect PR #15 / issue #36 fix: a naive
    ``while start < now: start += period`` loop would advance by 0 forever.
    """
    start = 100.0
    now = start + 10.0  # start is 10 s in the past

    result = align_to_period_grid(start_time=start, now=now, period=0.0)

    assert result == start, "Zero period must return start_time unchanged."


def test_negative_period_returns_unchanged() -> None:
    """A non-positive period has no grid and returns start unchanged."""
    start = 100.0
    now = start + 10.0

    result = align_to_period_grid(start_time=start, now=now, period=-1.0)

    assert result == start, "Negative period must return start_time unchanged."


def test_past_start_returns_first_grid_point_on_grid() -> None:
    """A past start with period > 0 snaps to the first grid point >= now."""
    start = 100.0
    now = 105.3
    period = 1.0

    result = align_to_period_grid(start_time=start, now=now, period=period)

    # Grid is anchored at start_time, so 106.0 is the first point >= 105.3.
    assert result == pytest.approx(106.0), "Should land on the anchored grid."
    assert result >= now, "Returned point must be at or after now."
    assert result - period < now, "Must be the *first* grid point >= now."

    # It lies exactly on the grid anchored at start_time.
    steps = (result - start) / period
    assert steps == pytest.approx(round(steps)), "Result must sit on the grid."


def test_start_already_on_now_boundary_returns_unchanged() -> None:
    """When start == now there is nothing to advance past."""
    start = 100.0

    result = align_to_period_grid(start_time=start, now=start, period=1.0)

    assert result == start, "start == now must return start unchanged."


def test_future_start_returned_unchanged() -> None:
    """A start already in the future is left untouched."""
    start = 200.0
    now = 100.0

    result = align_to_period_grid(start_time=start, now=now, period=1.0)

    assert result == start, "A future start_time must be returned unchanged."


def test_huge_gap_tiny_period_is_o1_and_exact() -> None:
    """A huge past gap with a tiny period stays O(1) and lands on the grid.

    The naive catch-up loop would need ~2**41 float additions here; the closed
    form must return immediately. ``now`` is chosen exactly representable and on
    the grid so we can assert exact alignment (no float slack needed).
    """
    start = 0.0
    period = 0.5
    now = float(2**40)  # ~1.1e12, exactly representable and a grid multiple

    t0 = time.perf_counter()
    result = align_to_period_grid(start_time=start, now=now, period=period)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.1, "Closed form must not do O(n) catch-up iterations."
    assert (
        result == now
    ), "now is on the grid, so the first point >= now is now."


def test_huge_gap_offset_now_stays_within_one_period() -> None:
    """With now off the grid, result is the first grid point within a period."""
    start = 0.0
    period = 1e-3
    now = 1e9 + 0.3  # ~1e12 periods in the past, off the grid

    t0 = time.perf_counter()
    result = align_to_period_grid(start_time=start, now=now, period=period)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.1, "Closed form must not do O(n) catch-up iterations."
    # First grid point >= now: within one period above now (tight tolerance for
    # the large magnitudes involved).
    tol = period + 1e-6
    assert (
        result >= now - 1e-6
    ), "Result must be at (within float slack) or after now."
    assert result - now < tol, "Result must be the first grid point above now."
