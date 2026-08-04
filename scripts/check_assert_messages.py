#!/usr/bin/env python3
"""Fail on an ``assert`` in the test suite that carries no message.

A bare ``assert x == y`` reports the line it failed on and the two values;
it never says what contract the test was pinning, so the reader has to
reconstruct the intent from the source. The house rule is that every
assertion states what it expected -- see ``docs/standards/testing.md``. No
ruff rule enforces it, which is how the suite reached 375 message-free
asserts before anything noticed.

Only ``tests/`` is scanned. An ``assert`` in shipped code is a runtime
precondition rather than a test's verdict, and reads differently.

Run by the ``assert-messages`` pre-commit hook on the staged test files;
with no arguments it scans the whole suite. Stdlib only, so it needs no
project environment.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOT = REPO_ROOT / "tests"


def default_paths() -> list[Path]:
    """Return every Python file under ``tests/``."""
    return sorted(SCAN_ROOT.rglob("*.py"))


def _under_tests(path: Path) -> bool:
    """Whether this path lies inside the test suite."""
    try:
        path.resolve().relative_to(SCAN_ROOT)
    except ValueError:
        return False
    return True


def find_violations(paths: Iterable[Path]) -> list[tuple[Path, int]]:
    """Return the (file, line) of every message-free assert.

    Files that cannot be parsed are skipped: a syntax error is the job of
    the formatting hooks, not of this guard.

    Args:
        paths: Files to scan. Anything outside ``tests/`` and anything that
            is not ``.py`` is ignored, so the hook can be handed a mixed
            staged-file list.

    Returns:
        One entry per message-free assert, in scan order.
    """
    violations: list[tuple[Path, int]] = []
    for path in paths:
        if path.suffix != ".py" or not _under_tests(path):
            continue
        try:
            tree = ast.parse(
                path.read_text(encoding="utf-8"), filename=str(path)
            )
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        violations.extend(
            (path, node.lineno)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assert) and node.msg is None
        )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """Report message-free asserts; return 1 when any was found."""
    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(arg) for arg in args] if args else default_paths()
    violations = sorted(find_violations(paths))
    if not violations:
        return 0

    print(
        "Every assert states what it expected, so a failure reads as a "
        "sentence instead of a line number (see docs/standards/testing.md). "
        "These asserts carry no message:",
        file=sys.stderr,
    )
    for path, line in violations:
        print(f"  {path}:{line}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
