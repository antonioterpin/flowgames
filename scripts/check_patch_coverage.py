#!/usr/bin/env python3
"""Fail when the lines this branch changed are not covered by tests.

The suite already measures coverage, but nothing fails on it, so a module
can land with no tests at all and only an audit will notice. A whole-repo
threshold cannot fix that without either being too low to bite or failing
on code nobody touched. Scoring only the changed lines avoids both: the
result depends on the diff under review and on nothing else.

Reads the ``coverage.xml`` that the pre-push ``pytest`` hook writes, so it
must run after it; running it on its own scores whatever the last test run
left behind. Only files inside the coverage report count, so the gate
stays quiet for changes to tests, scripts, or docs. ``src/experiments``
is in the report too, but only for the coverage numbers: this gate
excludes it and applies to ``src/flowgames`` alone.

Run by the ``patch-coverage`` pre-commit hook at the push stage -- see
docs/workflows/test-suite-health.md.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COVERAGE_REPORT = REPO_ROOT / "coverage.xml"
MIN_PATCH_COVERAGE = 80
# Measured for reporting only. diff-cover matches exclude patterns
# against basenames and absolute paths, not repo-relative ones, so the
# pattern needs the leading `*/`; fnmatch's `*` crosses directory
# separators, so the one pattern spans the whole tree.
UNGATED_PATTERNS = ("*/src/experiments/*",)
# Ordered by preference: the remote branch is what the pull request will be
# merged into, and the local one is the fallback for a clone with no remote.
BASE_BRANCHES = ("origin/main", "main")


def _resolves(ref: str) -> bool:
    """Whether git can resolve this ref in the current repository."""
    return (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def base_branch() -> str | None:
    """Return the branch to diff against, or None when none is available."""
    return next((ref for ref in BASE_BRANCHES if _resolves(ref)), None)


def main() -> int:
    """Score the diff against the base branch; return 1 when it falls short."""
    if not COVERAGE_REPORT.exists():
        print(
            f"No {COVERAGE_REPORT.name} to score. It is written by "
            "`uv run pytest`, which the pre-push gate runs before this hook.",
            file=sys.stderr,
        )
        return 1

    base = base_branch()
    if base is None:
        print(
            "Cannot score patch coverage: neither "
            f"{' nor '.join(BASE_BRANCHES)} resolves. Run `git fetch origin "
            "main` and try again.",
            file=sys.stderr,
        )
        return 1

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "diff_cover.diff_cover_tool",
            str(COVERAGE_REPORT),
            f"--compare-branch={base}",
            f"--fail-under={MIN_PATCH_COVERAGE}",
            "--exclude",
            *UNGATED_PATTERNS,
        ],
        cwd=REPO_ROOT,
        check=False,
    )
    if result.returncode != 0:
        print(
            f"Changed lines in src/flowgames are under {MIN_PATCH_COVERAGE}% "
            "covered. Add tests for the lines listed above, or explain in the "
            "pull request why they cannot be tested.",
            file=sys.stderr,
        )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
