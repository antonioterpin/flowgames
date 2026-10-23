"""Tests for the operator tool's settle check, on a scripted joint and clock.

``move`` and the self-test ask the same question of a joint sent to an
angle: did it settle there, and how well? These tests pin the answer.
A joint has settled once its measured angle stays within the tolerance
of the target for the whole hold time, within the timeout; leaving the
band, or a stale (NaN) reading, starts the hold again. The result gives
when the settled stretch began, the final angle and its error, and the
overshoot: how far the joint went past the target in the direction it
was moving.

The joint and the clock are scripted: each check reads the next angle
and then sleeps one period, so every time is exact.
"""

import math
from collections.abc import Sequence

import pytest

from flowgames.actuation.hw.kstx06plus.cli.settle import (
    SettleResult,
    wait_to_settle,
)

# Exact in binary, so the scripted times add up exactly.
_PERIOD_S = 0.125
_HOLD_S = 0.5
_TOLERANCE_DEG = 0.2
_TIMEOUT_S = 2.0


def _settle(
    angles: Sequence[float], start_deg: float = 0.0, target_deg: float = 2.5
) -> SettleResult:
    """Run the check on a joint reading ``angles`` in turn, then the last."""
    readings = iter(angles)
    last = [angles[0]]
    now = [0.0]

    def read_angle() -> float:
        last[0] = next(readings, last[0])
        return last[0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    def clock() -> float:
        return now[0]

    return wait_to_settle(
        read_angle,
        start_deg=start_deg,
        target_deg=target_deg,
        tolerance_deg=_TOLERANCE_DEG,
        hold_s=_HOLD_S,
        timeout_s=_TIMEOUT_S,
        period_s=_PERIOD_S,
        clock=clock,
        sleep=sleep,
    )


def test_a_joint_that_stays_within_tolerance_has_settled() -> None:
    """Settled from the first reading inside the band, held for 0.5 s."""
    result = _settle([0.0, 1.0, 2.0, 2.4, 2.5])

    assert result.settled, "A joint held within 0.2 deg must have settled"
    assert result.settle_time_s == pytest.approx(
        0.375
    ), "The settled stretch began with 2.4 deg, the fourth reading"
    assert result.final_deg == pytest.approx(2.5), "It ended at 2.5 deg"
    assert result.error_deg == pytest.approx(0.0), "With no error"
    assert result.overshoot_deg == pytest.approx(
        0.0
    ), "It never went past the target"


def test_the_overshoot_is_how_far_the_joint_went_past_the_target() -> None:
    """2.8 deg on the way to 2.5 deg is 0.3 deg of overshoot."""
    result = _settle([0.0, 2.0, 2.8, 2.6, 2.5])

    assert result.settled, "It came back within tolerance and stayed"
    assert result.overshoot_deg == pytest.approx(0.3), "2.8 - 2.5 = 0.3"
    assert result.settle_time_s == pytest.approx(
        0.375
    ), "The overshoot itself was outside the band; 2.6 deg was inside"


def test_overshoot_counts_past_the_target_in_the_direction_of_travel() -> None:
    """Moving down to -2.5 deg, -2.8 deg is 0.3 deg past it."""
    result = _settle([0.0, -2.0, -2.8, -2.5], target_deg=-2.5)

    assert result.overshoot_deg == pytest.approx(0.3), "-2.5 - -2.8 = 0.3"


def test_leaving_the_band_starts_the_hold_again() -> None:
    """A joint that wanders out has settled only from its return."""
    result = _settle([2.5, 2.5, 2.5, 3.0, 2.5])

    assert result.settled, "It came back and stayed"
    assert result.settle_time_s == pytest.approx(
        0.5
    ), "The hold restarts at the return, 2.5 deg after 3.0 deg"


def test_a_joint_that_never_gets_there_has_not_settled() -> None:
    """Short of the target until the timeout: not settled, with its error."""
    result = _settle([0.0, 1.0, 2.0])

    assert not result.settled, "2.0 deg is 0.5 deg off: not settled"
    assert result.settle_time_s is None, "No settled stretch, so no time"
    assert result.final_deg == pytest.approx(2.0), "It ended at 2.0 deg"
    assert result.error_deg == pytest.approx(-0.5), "0.5 deg short"


def test_a_stale_reading_breaks_the_hold() -> None:
    """NaN means no fresh angle: it never counts as inside the band."""
    result = _settle([2.5, math.nan] * 20)

    assert not result.settled, "Never 0.5 s of fresh angles in the band"
    assert result.final_deg == pytest.approx(
        2.5
    ), "The final angle is the last fresh one"


def test_a_joint_never_heard_has_no_final_angle() -> None:
    """Only stale readings: not settled, and no angle to report."""
    result = _settle([math.nan])

    assert not result.settled, "A joint never heard has not settled"
    assert math.isnan(result.final_deg), "Its final angle is unknown"
