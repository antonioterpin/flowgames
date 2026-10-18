"""Did a joint sent to an angle settle there, and how well?

``move`` and the self-test ask the same question of a joint they sent to
an angle. A joint has settled once its measured angle stays within the
tolerance of the target for the whole hold time, within the timeout;
leaving the band, or a stale (NaN) reading, starts the hold again. The
result says when the settled stretch began, where the joint ended up, and
how far it went past the target in the direction it was moving.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class SettleResult:
    """How a joint sent to an angle settled.

    Attributes:
        settled: Whether it stayed within the tolerance for the hold time.
        settle_time_s: From the start of the check to the start of the
            settled stretch; None if it did not settle.
        target_deg: The angle it was sent to.
        final_deg: Its last fresh angle; NaN if none was read.
        overshoot_deg: How far it went past the target in the direction it
            was moving; 0 if it never did.
    """

    settled: bool
    settle_time_s: float | None
    target_deg: float
    final_deg: float
    overshoot_deg: float

    @property
    def error_deg(self) -> float:
        """The final angle's error: final minus target, in degrees."""
        return self.final_deg - self.target_deg


def wait_to_settle(
    read_angle: Callable[[], float],
    *,
    start_deg: float,
    target_deg: float,
    tolerance_deg: float,
    hold_s: float,
    timeout_s: float,
    period_s: float = 0.01,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> SettleResult:
    """Read a joint's angle every period until it settles or time runs out.

    Args:
        read_angle: The joint's latest measured angle, NaN when stale.
        start_deg: Where the joint was when it was sent to the target,
            which gives the direction it moves in.
        target_deg: The angle it was sent to.
        tolerance_deg: How close counts as there.
        hold_s: How long it must stay there.
        timeout_s: How long it has to settle, from the first check.
        period_s: The time between two readings.
        clock: The time, in seconds; monotonic.
        sleep: Waits the given number of seconds.

    Returns:
        How it settled, or how far off it stayed.
    """
    direction = 1.0 if target_deg >= start_deg else -1.0
    start = clock()
    final = math.nan
    overshoot = 0.0
    inside_since: float | None = None
    while (now := clock()) - start <= timeout_s:
        angle = read_angle()
        if math.isfinite(angle):
            final = angle
            overshoot = max(overshoot, (angle - target_deg) * direction)
        if math.isfinite(angle) and abs(angle - target_deg) <= tolerance_deg:
            if inside_since is None:
                inside_since = now
            if now - inside_since >= hold_s:
                return SettleResult(
                    settled=True,
                    settle_time_s=inside_since - start,
                    target_deg=target_deg,
                    final_deg=final,
                    overshoot_deg=overshoot,
                )
        else:
            inside_since = None
        sleep(period_s)
    return SettleResult(
        settled=False,
        settle_time_s=None,
        target_deg=target_deg,
        final_deg=final,
        overshoot_deg=overshoot,
    )
