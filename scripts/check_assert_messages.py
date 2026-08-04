#!/usr/bin/env python3
"""Fail on an ``assert`` that carries no message.

A bare ``assert x == y`` reports the line it failed on and the two values;
it never says what was being relied on, so the reader has to reconstruct
the intent from the source. The house rule is that every assertion states
what it expected -- see ``docs/standards/testing.md``. No ruff rule
enforces it, which is how the repository reached 391 message-free asserts
before anything noticed.

Both halves are scanned, for the same reason read two ways. In ``tests/``
the message says which contract broke. In ``src/`` the assert is a runtime
precondition, so the message is all the reader gets when it fires in a
running node -- the traceback shows the expression, never the invariant it
was protecting.

Vendored third-party code is exempt: its asserts are not ours to rewrite.

Run by the ``assert-messages`` pre-commit hook on the staged files; with no
arguments it scans both trees. Stdlib only, so it needs no project
environment.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("src", "tests")
EXCLUDED = ("src/experiments/drag_control/common/agents/dreamer/",)


def default_paths() -> list[Path]:
    """Return every scannable Python file under the scanned directories."""
    return sorted(
        path
        for root in SCAN_ROOTS
        for path in (REPO_ROOT / root).rglob("*.py")
        if _in_scope(path)
    )


def _in_scope(path: Path) -> bool:
    """Whether this path is ours to check, rather than vendored or elsewhere."""
    try:
        relative = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return False
    if not any(relative.startswith(f"{root}/") for root in SCAN_ROOTS):
        return False
    return not any(relative.startswith(excluded) for excluded in EXCLUDED)


def find_violations(paths: Iterable[Path]) -> list[tuple[Path, int]]:
    """Return the (file, line) of every message-free assert.

    Files that cannot be parsed are skipped: a syntax error is the job of
    the formatting hooks, not of this guard.

    Args:
        paths: Files to scan. Anything outside the scanned directories and
            anything that is not ``.py`` is ignored, so the hook can be
            handed a mixed staged-file list.

    Returns:
        One entry per message-free assert, in scan order.
    """
    violations: list[tuple[Path, int]] = []
    for path in paths:
        if path.suffix != ".py" or not _in_scope(path):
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
