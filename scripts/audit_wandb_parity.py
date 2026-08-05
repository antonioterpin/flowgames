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
from typing import Any

import wandb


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


def _build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for the audit."""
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
    return parser


def _resolve_jsonl(results: Path | None) -> Path | None:
    """Return the log.jsonl to audit, or None after reporting why not.

    Args:
        results: The ``--results`` value: a run directory, its log.jsonl, or
            None to pick the newest run under ``results/``.

    Returns:
        The record file, or None when no readable one was found.
    """
    if results is None:
        newest = _newest_results_jsonl()
        if newest is None:
            print("No results/*/*/log.jsonl found; pass --results.")
            return None
        return newest
    jsonl = results / "log.jsonl" if results.is_dir() else results
    if not jsonl.is_file():
        print(f"No log.jsonl at {jsonl}.")
        return None
    return jsonl


def _newest_runs_by_name(api: Any, path: str, since: str) -> dict[str, Any]:
    """Return the newest W&B run per name created at or after ``since``.

    Args:
        api: The W&B API client.
        path: The ``entity/project`` to query.
        since: ISO timestamp bounding the session window.

    Returns:
        Run name mapped to its newest run within the window.
    """
    runs_by_name: dict[str, Any] = {}
    for run in api.runs(path, order="-created_at", per_page=50):
        if run.created_at < since:
            break
        runs_by_name.setdefault(run.name, run)
    return runs_by_name


def _audit_scope(scope: str, run: Any, expected: set[str]) -> str | None:
    """Report one scope's parity, returning a failure description or None.

    Args:
        scope: The goggles scope being audited.
        run: Its W&B run, or None when no run carries that name.
        expected: The metric keys the local records hold for the scope.

    Returns:
        A description of what is missing, or None when the scope is complete.
    """
    if run is None:
        print(f"  {scope}: MISSING RUN")
        return f"{scope}: no W&B run named 'run-{scope}'"
    history_keys: set[str] = set()
    rows = 0
    for row in run.scan_history():
        rows += 1
        history_keys.update(k for k in row if not k.startswith("_"))
    state = f"state={run.state} rows={rows}"
    missing = expected - history_keys
    if missing:
        print(f"  {scope}: {state} MISSING {sorted(missing)}")
        return f"{scope}: missing {sorted(missing)}"
    print(f"  {scope}: {state} all {len(expected)} keys present")
    return None


def main() -> int:
    """Run the parity audit; see the module docstring for semantics."""
    args = _build_parser().parse_args()

    jsonl = _resolve_jsonl(args.results)
    if jsonl is None:
        return 2

    local = _scope_keys(jsonl)
    if not local:
        print(f"{jsonl} contains no metric records; nothing to audit.")
        return 2
    since = _since_from_run_dir(jsonl)
    print(f"Auditing {jsonl} ({len(local)} scopes) vs W&B runs since {since}")

    api = wandb.Api(timeout=60)
    entity = args.entity or api.default_entity
    runs_by_name = _newest_runs_by_name(api, f"{entity}/{args.project}", since)

    failures = [
        failure
        for scope in sorted(local)
        if (
            failure := _audit_scope(
                scope, runs_by_name.get(f"run-{scope}"), local[scope]
            )
        )
        is not None
    ]

    if failures:
        print(f"\nFAIL: {len(failures)} scope(s) with missing data.")
        return 1
    print("\nOK: every local goggles metric key is present in W&B.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
