"""Verify that every goggles metric of a run landed in Weights & Biases.

The local JSONL written by ``gg.LocalStorageHandler`` is the ground truth of
what goggles emitted; each scope (``flowgames.<episode|summary>.<node>``)
maps to one W&B run named ``run-<scope>``. This script compares the metric
key set of every scope against the matching W&B run's history and fails if
anything is missing -- the check that "the viewer works" is never allowed to
stand in for "all logs are in W&B".

Usage (from the repository root, after a run with FLOWGAMES_USE_WANDB=true):

    uv run python scripts/audit_wandb_parity.py                # newest run
    uv run python scripts/audit_wandb_parity.py --results <run_dir>

Exit code 0 means every local metric key exists in W&B; 1 means something
is missing (listed on stdout); 2 means the inputs could not be resolved.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


def _newest_results_jsonl() -> Path | None:
    """The newest ``log.jsonl`` under ``results/*/*/``, if any."""
    candidates = sorted(
        Path("results").glob("*/*/log.jsonl"),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def _scope_keys(jsonl: Path) -> dict[str, set[str]]:
    """Metric keys per goggles scope recorded in the local JSONL."""
    keys: dict[str, set[str]] = defaultdict(set)
    with jsonl.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") != "metric":
                continue
            keys[rec.get("scope", "?")].update(rec.get("payload", {}))
    return dict(keys)


def _since_from_run_dir(jsonl: Path) -> str:
    """ISO lower bound for W&B run creation, from the run dir's timestamp.

    Run dirs are named ``YYYYMMDD-HHMMSS``; a minute of slack absorbs the
    delay between directory creation and the first W&B run init.
    """
    name = jsonl.parent.name
    try:
        stamp = datetime.strptime(name, "%Y%m%d-%H%M%S") - timedelta(minutes=1)
        return stamp.isoformat()
    except ValueError:
        return (datetime.now() - timedelta(days=1)).isoformat()


def main() -> int:  # noqa: PLR0912 - ordered argument and audit flow
    """Run the parity audit; see the module docstring for semantics."""
    parser = argparse.ArgumentParser(
        description="Check that every local goggles metric is in W&B."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Run directory (or its log.jsonl); default: newest results run.",
    )
    parser.add_argument(
        "--project",
        default="flowgames",
        help="W&B project name (default: flowgames).",
    )
    parser.add_argument(
        "--entity",
        default=None,
        help="W&B entity; default: the API key's default entity.",
    )
    args = parser.parse_args()

    jsonl = args.results
    if jsonl is None:
        jsonl = _newest_results_jsonl()
        if jsonl is None:
            print("No results/*/*/log.jsonl found; pass --results.")
            return 2
    elif jsonl.is_dir():
        jsonl = jsonl / "log.jsonl"
    if not jsonl.is_file():
        print(f"No log.jsonl at {jsonl}.")
        return 2

    local = _scope_keys(jsonl)
    if not local:
        print(f"{jsonl} contains no metric records; nothing to audit.")
        return 2
    since = _since_from_run_dir(jsonl)
    print(f"Auditing {jsonl} ({len(local)} scopes) vs W&B runs since {since}")

    # wandb authenticates on import, so the local checks above run first.
    import wandb  # noqa: PLC0415

    api = wandb.Api(timeout=60)
    entity = args.entity or api.default_entity
    path = f"{entity}/{args.project}"
    # Newest run per name, restricted to this session's window.
    runs_by_name: dict[str, object] = {}
    for run in api.runs(path, order="-created_at", per_page=50):
        if run.created_at < since:
            break
        runs_by_name.setdefault(run.name, run)

    failures: list[str] = []
    for scope in sorted(local):
        run = runs_by_name.get(f"run-{scope}")
        if run is None:
            failures.append(f"{scope}: no W&B run named 'run-{scope}'")
            print(f"  {scope}: MISSING RUN")
            continue
        history_keys: set[str] = set()
        rows = 0
        for row in run.scan_history():
            rows += 1
            history_keys.update(k for k in row if not k.startswith("_"))
        missing = local[scope] - history_keys
        state = f"state={run.state} rows={rows}"
        if missing:
            failures.append(f"{scope}: missing {sorted(missing)}")
            print(f"  {scope}: {state} MISSING {sorted(missing)}")
        else:
            print(f"  {scope}: {state} all {len(local[scope])} keys present")

    if failures:
        print(f"\nFAIL: {len(failures)} scope(s) with missing data.")
        return 1
    print("\nOK: every local goggles metric key is present in W&B.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
