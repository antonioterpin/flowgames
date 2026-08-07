"""Post-run timing check for the viewer demos.

A demo run leaves its goggles events as ``log.jsonl`` under
``results/viewer_demo/<run>/``. The timing self-test (``--timing-test``)
runs the demo for a bounded time, then reads that log back and judges,
per publisher, whether the measured cadence matches the configured one:
the median of each expected ``timing/.../dt_pub_*`` series must sit at
its configured period, and the series must hold roughly as many samples
as the run duration implies -- a publisher that stalls mid-run keeps a
clean median but loses samples, so both checks are needed.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# A median further than this (relative) from the configured period fails.
DEFAULT_REL_TOLERANCE = 0.25

# A series with fewer samples than this fraction of the count the run
# duration implies fails (the publisher stalled or started late).
MIN_COVERAGE = 0.5


@dataclass(frozen=True)
class SeriesVerdict:
    """The check outcome for one expected timing series.

    Attributes:
        series: The ``timing/...`` series name.
        expected_period_s: The configured publish period.
        count: Samples found in the log.
        median_s: Median measured interval, or ``None`` with no samples.
        ok: Whether the series passes both the cadence and coverage check.
        note: Human-readable failure reason (empty when ok).
    """

    series: str
    expected_period_s: float
    count: int
    median_s: float | None
    ok: bool
    note: str = ""


def read_timing_series(results_dir: Path) -> dict[str, list[float]]:
    """Collect every ``timing/`` series from a run's local goggles log.

    Args:
        results_dir: The run's results directory (holds ``log.jsonl``).

    Returns:
        Mapping of series name to its samples, in log order.

    Raises:
        FileNotFoundError: If the run left no ``log.jsonl``.
    """
    log_path = results_dir / "log.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(f"No log.jsonl under {results_dir}.")
    series: dict[str, list[float]] = defaultdict(list)
    with log_path.open() as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if event.get("kind") != "metric":
                continue
            payload = event.get("payload")
            if not isinstance(payload, dict):
                continue
            for key, value in payload.items():
                if key.startswith("timing/") and isinstance(
                    value, (int, float)
                ):
                    series[key].append(float(value))
    return dict(series)


def check_timing(
    results_dir: Path,
    expected: dict[str, float],
    *,
    run_seconds: float,
    rel_tolerance: float = DEFAULT_REL_TOLERANCE,
) -> list[SeriesVerdict]:
    """Judge each expected timing series against its configured period.

    Args:
        results_dir: The run's results directory (holds ``log.jsonl``).
        expected: Mapping of series name to expected period in seconds.
        run_seconds: How long the demo ran; bounds the expected sample
            count per series (coverage check).
        rel_tolerance: Allowed relative deviation of the median from the
            expected period.

    Returns:
        One verdict per expected series, in ``expected`` order.
    """
    measured = read_timing_series(results_dir)
    verdicts: list[SeriesVerdict] = []
    for name, period in expected.items():
        samples = measured.get(name, [])
        if not samples:
            verdicts.append(
                SeriesVerdict(
                    series=name,
                    expected_period_s=period,
                    count=0,
                    median_s=None,
                    ok=False,
                    note="series missing from the log (component not timed)",
                )
            )
            continue
        median = statistics.median(samples)
        # The first sample lands one period in, so a full-length series
        # holds about run_seconds/period - 1 intervals.
        implied = max(run_seconds / period - 1.0, 1.0)
        notes: list[str] = []
        if abs(median - period) > rel_tolerance * period:
            notes.append(
                f"median {median * 1000:.1f} ms is off the configured "
                f"{period * 1000:.1f} ms (>{rel_tolerance:.0%})"
            )
        if len(samples) < MIN_COVERAGE * implied:
            notes.append(
                f"only {len(samples)} samples where ~{implied:.0f} were "
                "implied by the run duration (publisher stalled?)"
            )
        verdicts.append(
            SeriesVerdict(
                series=name,
                expected_period_s=period,
                count=len(samples),
                median_s=median,
                ok=not notes,
                note="; ".join(notes),
            )
        )
    return verdicts


def format_report(verdicts: list[SeriesVerdict]) -> str:
    """Render the verdicts as the console report the self-test prints.

    Args:
        verdicts: The per-series outcomes from :func:`check_timing`.

    Returns:
        A multi-line report, one line per series plus a summary.
    """
    lines = ["timing self-test"]
    for v in verdicts:
        median = "     --" if v.median_s is None else f"{v.median_s * 1e3:7.2f}"
        status = "ok" if v.ok else f"FAIL: {v.note}"
        lines.append(
            f"  {v.series:42s} n={v.count:6d}  median={median} ms"
            f"  expected={v.expected_period_s * 1e3:7.2f} ms  {status}"
        )
    failed = sum(1 for v in verdicts if not v.ok)
    lines.append(
        "all series at their configured rates"
        if failed == 0
        else f"{failed} series off their configured rates"
    )
    return "\n".join(lines)
