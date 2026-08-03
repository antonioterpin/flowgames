#!/usr/bin/env python3
"""Fail when a goggles console handler is built outside ``flowgames.logging``.

goggles keys handlers by name alone, globally across every process sharing the
socket, and the first attach of a name wins -- a later handler with that name
is dropped, config and all. Hand-rolled ``gg.ConsoleHandler(...)`` attaches
therefore drift apart in ways nothing reports: a differing name duplicates
console output, a differing level silently fixes verbosity machine-wide. The
one allowed construction site is ``flowgames.logging.attach_console``.

Run by the ``no-console-handler-outside-logging`` pre-commit hook on the
staged Python files; with no arguments it scans the whole repository. Uses
``ast`` (stdlib only) so a mention inside a string, a comment or a
``monkeypatch.setattr(gg, "ConsoleHandler", ...)`` test double is not
mistaken for a construction.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HANDLER = "ConsoleHandler"
ALLOWED_FILE = REPO_ROOT / "src" / "flowgames" / "logging.py"
SCAN_ROOTS = ("src", "tests", "scripts")


def default_paths() -> list[Path]:
    """Return every Python file under the scanned top-level directories."""
    return sorted(
        path for root in SCAN_ROOTS for path in (REPO_ROOT / root).rglob("*.py")
    )


def _constructs_handler(node: ast.AST) -> bool:
    """Whether the node calls ``ConsoleHandler`` (bare or attribute access)."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr == HANDLER
    return isinstance(func, ast.Name) and func.id == HANDLER


def find_violations(paths: Iterable[Path]) -> list[tuple[Path, int]]:
    """Return the (file, line) of every console-handler construction found.

    Files that cannot be parsed are skipped: a syntax error is the job of the
    formatting hooks, not of this guard.

    Args:
        paths: Python files to scan. The canonical module is always exempt.

    Returns:
        One entry per offending construction, in scan order.
    """
    violations: list[tuple[Path, int]] = []
    for path in paths:
        if path.resolve() == ALLOWED_FILE:
            continue
        try:
            tree = ast.parse(
                path.read_text(encoding="utf-8"), filename=str(path)
            )
        except (SyntaxError, UnicodeDecodeError):
            continue
        violations.extend(
            (path, node.lineno)
            for node in ast.walk(tree)
            if _constructs_handler(node)
        )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """Report console-handler constructions; return 1 when any was found."""
    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(arg) for arg in args] if args else default_paths()
    violations = find_violations(p for p in paths if p.suffix == ".py")
    if not violations:
        return 0

    print(
        "Console handlers must be created by "
        "flowgames.logging.attach_console() -- goggles deduplicates handlers "
        "by name alone (first attach wins), so a second definition either "
        "duplicates console output or silently fixes the log level for every "
        "process sharing the socket.\n"
        f"Replace gg.{HANDLER}(...) with attach_console() at:",
        file=sys.stderr,
    )
    for path, line in violations:
        print(f"  {path}:{line}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
