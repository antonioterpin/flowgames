"""Report what a dashboard session left in its local goggles log.

The dashboard attaches a ``gg.LocalStorageHandler`` per session, so
``results/dashboard/<session>/`` holds everything the environment and its
component nodes emitted: ``log.jsonl`` with the metrics, ``images/`` with
the captured PIV pairs, ``vector_fields/`` with the flow estimates as raw
``.npy``. This script summarizes that directory: the timing series per
component, the captured payload counts, and whether any event was lost on
the way to the handlers.

Lost data is detectable because each emitter stamps its scope with a step
that increases by one per emission: a step number inside the seen range
that never appears is an emission the handlers dropped, which they do when
a step arrives below the highest one they have seen on that scope. The
range starts at the scope's lowest seen step -- the environment's loggers
count from 1 while the component nodes count from 0, and neither is a
drop.

Usage (from the repository root, after a dashboard session):

    uv run python scripts/inspect_dashboard_session.py            # newest
    uv run python scripts/inspect_dashboard_session.py --session <dir>

Exit code 0 means every emission reached the log; 1 means emissions were
dropped; 2 means the session could not be read.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("results/dashboard")


def _newest_session(root: Path) -> Path | None:
    """Return the most recent session directory under ``root``.

    Args:
        root: Directory holding one subdirectory per session.

    Returns:
        The session directory sorted last by name (the stamps sort
        chronologically), or ``None`` if there is none.
    """
    if not root.is_dir():
        return None
    sessions = sorted(p for p in root.iterdir() if p.is_dir())
    return sessions[-1] if sessions else None


def _read_events(log_path: Path) -> list[dict[str, Any]]:
    """Parse the session's JSONL log.

    Args:
        log_path: Path to ``log.jsonl``.

    Returns:
        One dictionary per parsable line, in file order.
    """
    events: list[dict[str, Any]] = []
    with log_path.open() as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                events.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
    return events


def _timing_report(events: list[dict[str, Any]]) -> list[str]:
    """Summarize every ``timing/`` series in the log.

    Args:
        events: Parsed events.

    Returns:
        One report line per timing series, sorted by name.
    """
    series: dict[str, list[float]] = defaultdict(list)
    for event in events:
        if event.get("kind") != "metric":
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        for key, value in payload.items():
            if key.startswith("timing/") and isinstance(value, (int, float)):
                series[key].append(float(value))
    lines: list[str] = []
    for key in sorted(series):
        values = sorted(series[key])
        p95 = values[min(int(0.95 * len(values)), len(values) - 1)]
        lines.append(
            f"  {key:38s} n={len(values):6d}"
            f"  median={statistics.median(values) * 1000:8.2f} ms"
            f"  p95={p95 * 1000:8.2f} ms"
        )
    return lines


def _step_report(events: list[dict[str, Any]]) -> tuple[list[str], int]:
    """Check each scope's step sequence for dropped events.

    A step covers one emission, and a metric dictionary emits one event
    per key, so several events legitimately share a step. A step number
    inside the scope's seen range that never appears is the dropped one;
    the range floor is the scope's lowest step, since the environment's
    loggers count from 1 and the component nodes from 0.

    Args:
        events: Parsed events.

    Returns:
        The report lines and the total number of dropped steps.
    """
    steps: dict[str, list[int]] = defaultdict(list)
    for event in events:
        step = event.get("step")
        if isinstance(step, int):
            steps[str(event.get("scope", ""))].append(step)
    lines: list[str] = []
    dropped = 0
    for scope in sorted(steps):
        seen = steps[scope]
        emitted = set(seen)
        missing = sorted(set(range(min(emitted), max(emitted) + 1)) - emitted)
        dropped += len(missing)
        note = "ok" if not missing else "DROPPED"
        lines.append(
            f"  {scope:44s} emissions={len(emitted):6d}"
            f"  events={len(seen):6d}  dropped={len(missing):4d}  {note}"
        )
        if missing:
            shown = ", ".join(str(step) for step in missing[:10])
            more = "" if len(missing) <= 10 else f", ... (+{len(missing) - 10})"
            lines.append(f"      missing steps: {shown}{more}")
    return lines, dropped


def _payload_report(session: Path) -> list[str]:
    """Count the captured payloads stored as files.

    Args:
        session: Session directory.

    Returns:
        Report lines for the captured images and vector fields.
    """
    images = sorted((session / "images").rglob("*.png"))
    flows = sorted((session / "vector_fields").rglob("*.npy"))
    lines = [
        f"  captured images: {len(images)}"
        f" ({len(images) // 2} PIV pairs at 2 images per capture)",
        f"  captured flow fields: {len(flows)}",
    ]
    if images:
        lines.append(f"  first image: {images[0].relative_to(session)}")
    if flows:
        lines.append(f"  first flow: {flows[0].relative_to(session)}")
    return lines


def main() -> int:
    """Print the session report.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Summarize a dashboard session's local goggles log."
    )
    parser.add_argument(
        "--session",
        default=None,
        help=(
            "Session directory; defaults to the newest one under "
            f"{DEFAULT_ROOT}/"
        ),
    )
    args = parser.parse_args()

    session = (
        Path(args.session)
        if args.session is not None
        else _newest_session(DEFAULT_ROOT)
    )
    if session is None or not session.is_dir():
        print(
            f"No dashboard session found (looked in {DEFAULT_ROOT}/). Run a"
            " session first, from the directory it wrote its results to.",
            file=sys.stderr,
        )
        return 2
    log_path = session / "log.jsonl"
    if not log_path.is_file():
        print(f"No log.jsonl in {session}.", file=sys.stderr)
        return 2

    events = _read_events(log_path)
    kinds: dict[str, int] = defaultdict(int)
    for event in events:
        kinds[str(event.get("kind"))] += 1

    print(f"session: {session}")
    print(f"  events: {len(events)} ({dict(sorted(kinds.items()))})")
    print("\npayloads")
    for line in _payload_report(session):
        print(line)
    print("\ntiming series")
    for line in _timing_report(events):
        print(line)
    print("\nstep sequences (dropped = emission lost before the handlers)")
    step_lines, dropped = _step_report(events)
    for line in step_lines:
        print(line)
    if dropped:
        print(
            f"\n{dropped} dropped emission(s): the session log and W&B are"
            " missing data."
        )
        return 1
    print("\nEvery emission reached the log.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
