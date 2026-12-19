#!/usr/bin/env python3
"""Check shared console-handler ownership and runtime logging.

Runtime diagnostics use the existing loggers. Direct printing is allowed
in specific CLI, subprocess-protocol, and shutdown-recovery functions.
With no arguments the pre-commit scanner checks the whole repository.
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

# Paths are relative to src; each exception names the function that owns output.
PRINT_SCOPES = {
    # Command results consumed by a person or the sweep's subprocess evaluator.
    "experiments/open_loop_optimization/setup_v0/run_one.py": {""},
    "experiments/open_loop_optimization/setup_v1/run_one.py": {""},
    "experiments/viewer_demo/setup_v0/run_one.py": {"run_one"},
    "experiments/viewer_demo/setup_v1/run_one.py": {"run_one"},
    "experiments/rl_quieting/setup_v1/plot.py": {"main"},
    "experiments/flow_tracking/visualize.py": {"main"},
    "experiments/flow_tracking/collect.py": {"main"},
    "experiments/flow_tracking/art_of_piv.py": {"main"},
    "flowgames/actuation/kstx06plus/hw/cli/commands.py": {"Terminal.say"},
    "flowgames/loadcell/can/hw/cli/commands.py": {"Terminal.say"},
    # Recovery must report failures even after the logging host has stopped.
    "flowgames/environment/assemble.py": {
        "force_kill_spawned",
        "_sigkill_tree",
    },
    "flowgames/pids.py": {"main", "_load_record"},
}


class _PrintVisitor(ast.NodeVisitor):
    """Locate direct print calls by their containing class and function."""

    def __init__(self, allowed: set[str]) -> None:
        self.allowed = allowed
        self.scope: list[str] = []
        self.lines: list[int] = []

    def _scoped(
        self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    # NodeVisitor requires visit_<exact AST class name>, hence visit_Call.
    # Renaming it visit_call would silently disable print detection.
    visit_ClassDef = _scoped  # noqa: N815 - AST visitor API
    visit_FunctionDef = _scoped  # noqa: N815 - AST visitor API
    visit_AsyncFunctionDef = _scoped  # noqa: N815 - AST visitor API

    def visit_Call(self, node: ast.Call) -> None:
        """Record bare and builtins-qualified print calls outside exceptions."""
        func = node.func
        bare = isinstance(func, ast.Name) and func.id == "print"
        qualified = (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "builtins"
            and func.attr == "print"
        )
        if (bare or qualified) and ".".join(self.scope) not in self.allowed:
            self.lines.append(node.lineno)
        self.generic_visit(node)


def find_print_violations(paths: Iterable[Path]) -> list[tuple[Path, int]]:
    """Find print calls outside the reviewed output functions in src."""
    violations: list[tuple[Path, int]] = []
    for path in paths:
        try:
            relative = path.resolve().relative_to(REPO_ROOT / "src").as_posix()
        except ValueError:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        visitor = _PrintVisitor(PRINT_SCOPES.get(relative, set()))
        visitor.visit(tree)
        violations.extend((path, line) for line in visitor.lines)
    return violations


def default_paths() -> list[Path]:
    """Return every Python file under the scanned top-level directories."""
    return sorted(
        path for root in SCAN_ROOTS for path in (REPO_ROOT / root).rglob("*.py")
    )


def _constructs_handler(node: ast.Call) -> bool:
    """Whether the node calls ``ConsoleHandler`` (bare or attribute access)."""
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
            if isinstance(node, ast.Call) and _constructs_handler(node)
        )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """Report logging violations; return 1 when any was found."""
    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(arg) for arg in args] if args else default_paths()
    paths = [p for p in paths if p.suffix == ".py"]
    handlers = find_violations(paths)
    prints = find_print_violations(paths)
    for violations, message in (
        (
            handlers,
            "Use flowgames.logging.attach_console() for console handlers",
        ),
        (prints, "Use the existing logger for runtime diagnostics"),
    ):
        for path, line in violations:
            print(f"{path}:{line}: {message}", file=sys.stderr)
    return int(bool(handlers or prints))


if __name__ == "__main__":
    raise SystemExit(main())
