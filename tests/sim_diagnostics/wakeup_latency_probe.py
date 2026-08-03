"""Measure OS sleep-wakeup latency: how late ``time.sleep(period)`` wakes up.

Runs paced sleeps for ``--seconds`` and reports the overshoot distribution
(p50/p99/p99.9/max) plus every event above ``--warn-ms`` with a wall-clock
timestamp. The control loops pace themselves with short sleeps, so wakeup
overshoot is a hard floor on their jitter: if this probe shows 100ms+ events,
every pacing loop on the machine (sim camera, actuator feedback) stalls with
it, and no flowgames-side change can help -- tune the system instead (see
docs/guides/realtime.md).

Run it standalone, or alongside a demo to discriminate machine-level stalls
from in-process ones (coincident timestamps => machine-level):
    uv run python -m tests.sim_diagnostics.wakeup_latency_probe --seconds 120
"""

from __future__ import annotations

import argparse
import datetime
import time


def main() -> None:
    """Run the paced-sleep loop and print the overshoot report."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument(
        "--period-ms",
        type=float,
        default=5.0,
        help="sleep duration per iteration",
    )
    ap.add_argument(
        "--warn-ms",
        type=float,
        default=50.0,
        help="print every overshoot above this",
    )
    args = ap.parse_args()

    period = args.period_ms / 1000.0
    warn = args.warn_ms / 1000.0
    overshoots: list[float] = []
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < args.seconds:
        t0 = time.perf_counter()
        time.sleep(period)
        over = time.perf_counter() - t0 - period
        overshoots.append(over)
        if over > warn:
            now = datetime.datetime.now().strftime("%H:%M:%S")
            print(
                f"[{now}] overshoot {over * 1000:7.1f}ms "
                f"(t={t0 - t_start:7.2f}s)",
                flush=True,
            )

    s = sorted(overshoots)
    n = len(s)

    def pq(q: float) -> float:
        return s[min(n - 1, int(q * n))] * 1000

    print(
        f"\n{n} sleeps of {args.period_ms:.0f}ms over {args.seconds:.0f}s: "
        f"overshoot p50={pq(.5):.2f}ms p99={pq(.99):.2f}ms "
        f"p99.9={pq(.999):.2f}ms max={s[-1] * 1000:.1f}ms; "
        f">{args.warn_ms:.0f}ms events: "
        f"{sum(1 for x in s if x > warn)}"
    )
    print(
        "healthy bare-metal: p99.9 < 1ms and zero events; "
        "100ms+ events mean machine-level wakeup latency."
    )


if __name__ == "__main__":
    main()
