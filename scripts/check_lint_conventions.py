#!/usr/bin/env python3
"""Enforce the lint conventions Ruff's configuration cannot express.

``pyproject.toml`` is the single source of truth for Ruff, but three rules
this repository relies on fall outside what Ruff actually reports:

*Module-global rebinding.* Ruff's ``PLW0603`` flags ``global x`` followed by
``x = ...``, but not ``global a, b`` followed by ``a, b = f()`` -- rebinding
through tuple unpacking is missed. Every component logger in this repository
uses exactly that form, so ``--select ALL`` reports none of them. Components
hold their loggers per instance; the modules still using process-global
loggers are listed in ``GLOBAL_REBIND_ALLOWLIST`` and that list may only
shrink.

*Statically-known imports written dynamically.* ``getattr(import_module("a.b"),
"C")`` resolves the same object as ``from a.b import C`` while typing it as
``Any`` and hiding the deferral from ``PLC0415``. A deferred import is written
as an import, carrying the constraint that defers it; ``importlib`` stays for
genuinely dynamic lookups, where the module path or the attribute is computed.

*Unmotivated suppressions.* A ``# noqa`` records that a rule does not fit; on
its own it does not say why, so the next reader cannot tell an accepted
constraint from an unfixed problem. Every directive states its reason, either
after the codes on the same line or in a comment directly above it. A rule a
whole file cannot satisfy belongs in ``per-file-ignores`` instead.

Run by the ``lint-conventions`` pre-commit hook on the staged Python files;
with no arguments it scans the whole repository. Uses ``ast`` (stdlib only) so
it needs no project environment and runs in the code-style CI job.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

# A noqa directive, capturing whatever follows the rule codes on that line.
NOQA = re.compile(r"#\s*noqa:\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*(.*)$")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("src", "tests", "scripts")
EXCLUDED = ("src/experiments/drag_control/common/agents/dreamer/",)

# Modules that still keep their component loggers in process-global state.
# Entries may be removed as modules move to per-instance loggers; adding one
# is a regression. Tracked in issue #152.
GLOBAL_REBIND_ALLOWLIST = frozenset(
    {
        "src/flowgames/actuation/hw/apisqueen/actuator.py",
        "src/flowgames/actuation/hw/maxon/actuator.py",
        "src/flowgames/actuation/sim/apisqueen.py",
        "src/flowgames/actuation/sim/ideal.py",
        "src/flowgames/actuation/sim/maxon.py",
        "src/flowgames/actuation/sim/myactuator.py",
        "src/flowgames/aux_nodes/filter_bank/filter_bank_launcher.py",
        "src/flowgames/sim_water_channel/publisher.py",
    }
)


def default_paths() -> list[Path]:
    """Return every Python file under the scanned top-level directories."""
    return sorted(
        path
        for root in SCAN_ROOTS
        for path in (REPO_ROOT / root).rglob("*.py")
        if not _relative(path).startswith(EXCLUDED)
    )


def _relative(path: Path) -> str:
    """Return the repository-relative POSIX path for ``path``."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _is_import_module_call(node: ast.AST) -> bool:
    """Whether the node calls ``importlib.import_module`` with a literal."""
    if not isinstance(node, ast.Call) or len(node.args) != 1:
        return False
    func = node.func
    named = isinstance(func, ast.Attribute) and func.attr == "import_module"
    bare = isinstance(func, ast.Name) and func.id == "import_module"
    if not (named or bare):
        return False
    argument = node.args[0]
    return isinstance(argument, ast.Constant) and isinstance(
        argument.value, str
    )


def _static_importlib_lookup(node: ast.AST) -> bool:
    """Whether the node names one symbol of one module, both literal.

    Matches the two single-expression forms -- ``getattr(import_module("a.b"),
    "C")`` and ``import_module("a.b").C``. Binding the module to a name first
    and then reading a computed attribute stays a dynamic lookup.
    """
    if isinstance(node, ast.Attribute):
        return _is_import_module_call(node.value)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
    ):
        attribute = node.args[1]
        return _is_import_module_call(node.args[0]) and (
            isinstance(attribute, ast.Constant)
            and isinstance(attribute.value, str)
        )
    return False


def unmotivated_noqa_lines(source: str) -> list[int]:
    """Return the 1-based lines whose noqa directive carries no reason.

    A reason is either text after the rule codes on the same line, or a
    comment line directly above the directive.

    Args:
        source: The module's source text.

    Returns:
        The line numbers of directives that state no reason, in file order.
    """
    lines = source.splitlines()
    unmotivated: list[int] = []
    for index, line in enumerate(lines):
        match = NOQA.search(line)
        if match is None:
            continue
        inline = match.group(1).strip(" -\t")
        above = lines[index - 1].strip() if index else ""
        if not inline and not above.startswith("#"):
            unmotivated.append(index + 1)
    return unmotivated


def find_violations(paths: Iterable[Path]) -> list[tuple[str, int, str]]:
    """Return every convention breach as ``(path, line, message)``.

    Files that cannot be parsed are skipped: a syntax error is the job of the
    formatting hooks, not of this guard.

    Args:
        paths: Python files to scan.

    Returns:
        One entry per breach, in scan order.
    """
    violations: list[tuple[str, int, str]] = []
    for path in paths:
        relative = _relative(path)
        if relative.startswith(EXCLUDED):
            continue
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (SyntaxError, UnicodeDecodeError):
            continue
        violations.extend(
            (relative, line, "suppresses a rule without saying why")
            for line in unmotivated_noqa_lines(source)
        )
        allowed = relative in GLOBAL_REBIND_ALLOWLIST
        for node in ast.walk(tree):
            if isinstance(node, ast.Global) and not allowed:
                names = ", ".join(node.names)
                violations.append(
                    (
                        relative,
                        node.lineno,
                        f"rebinds module-global state: global {names}",
                    )
                )
            elif _static_importlib_lookup(node):
                violations.append(
                    (
                        relative,
                        node.lineno,
                        "resolves a statically-known symbol through importlib",
                    )
                )
    return violations


def find_stale_allowlist_entries(paths: Iterable[Path]) -> list[str]:
    """Return allowlisted files that no longer rebind module globals.

    Only meaningful over a full scan, so a partial (pre-commit) run reports
    nothing: the hook passes a subset of the repository's files.
    """
    scanned = {_relative(p) for p in paths}
    if not GLOBAL_REBIND_ALLOWLIST <= scanned:
        return []
    still_global: set[str] = set()
    for path in paths:
        relative = _relative(path)
        if relative not in GLOBAL_REBIND_ALLOWLIST:
            continue
        try:
            tree = ast.parse(
                path.read_text(encoding="utf-8"), filename=str(path)
            )
        except (SyntaxError, UnicodeDecodeError):
            still_global.add(relative)
            continue
        if any(isinstance(n, ast.Global) for n in ast.walk(tree)):
            still_global.add(relative)
    return sorted(GLOBAL_REBIND_ALLOWLIST - still_global)


def main(argv: Sequence[str] | None = None) -> int:
    """Report convention breaches; return 1 when any was found."""
    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(a) for a in args] if args else default_paths()
    paths = [p for p in paths if p.suffix == ".py" and p.exists()]

    violations = find_violations(paths)
    stale = find_stale_allowlist_entries(paths)
    if not violations and not stale:
        return 0

    if violations:
        print(
            "Ruff cannot report these, so they are enforced here.\n"
            "  Components hold loggers per instance; module-global state is\n"
            "  rebound from every instance and outlives all of them.\n"
            "  A deferred import is written as an import with a motivated\n"
            "  `# noqa: PLC0415`, which keeps its type and states the "
            "constraint.\n"
            "  A suppression says why, after the codes or on the line above;\n"
            "  a rule a whole file cannot satisfy goes in per-file-ignores.",
            file=sys.stderr,
        )
        for path, line, message in violations:
            print(f"  {path}:{line}: {message}", file=sys.stderr)

    if stale:
        print(
            "\nThese files no longer rebind module globals. Remove them from "
            "GLOBAL_REBIND_ALLOWLIST in scripts/check_lint_conventions.py so "
            "the exemption cannot be reused:",
            file=sys.stderr,
        )
        for path in stale:
            print(f"  {path}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
