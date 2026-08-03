#!/usr/bin/env python3
"""Fail on comments that are misaligned or wider than the line limit.

Two defects that no other gate catches:

**Misaligned continuations.** When a trailing comment wraps onto its own
line, that line's ``#`` must sit at the column of the ``#`` it continues.
Off-by-one drift is invisible in review and spreads by copy: every
continuation comment in the launcher docs was one column right of its
anchor because each new one matched its neighbours.

**Over-long comments.** ruff never sees inside a markdown code fence, so
annotated config examples drift past the line limit unchecked -- they
reached 130 columns before this hook existed.

A comment-only line counts as a continuation only when its ``#`` sits
right of the indentation of the next real code line; a standalone comment
is indented to the code it introduces, so it is never mistaken for one.

An over-long line is reported only when its comment starts within the
limit, so wrapping the comment would fix it. A line whose *code* alone
overruns is ruff's E501 to report, not this hook's.

Run by the ``comment-hygiene`` pre-commit hook on the staged Python and
markdown files; with no arguments it scans the whole repository. Stdlib
only, so it needs no project environment.

See ``docs/standards/code-clarity.md`` for the convention it enforces.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("src", "tests", "scripts", "docs", ".claude")
EXCLUDED = ("src/experiments/drag_control/common/agents/dreamer/",)
DEFAULT_LIMIT = 80
FENCE = "```"

# Tool directives bind to the line they sit on -- ``# type: ignore`` on its
# own line silences nothing -- so they are exempt from the width rule.
DIRECTIVE = re.compile(
    r"^#\s*(type|noqa|pyright|mypy|pragma|fmt|isort|ruff|nosec)\b"
)


def comment_limit() -> int:
    """Return the column limit, read from ruff's config in pyproject.toml.

    Falls back to :data:`DEFAULT_LIMIT` when the key cannot be found, so the
    hook keeps working if the config layout changes.
    """
    try:
        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return DEFAULT_LIMIT
    section = re.search(r"\[tool\.ruff\](.*?)(?:\n\[|\Z)", text, re.S)
    if section is None:
        return DEFAULT_LIMIT
    match = re.search(r"^line-length\s*=\s*(\d+)", section.group(1), re.M)
    return int(match.group(1)) if match else DEFAULT_LIMIT


def _comment_column(line: str) -> int | None:
    """Column of the comment on this line, or None when it has none.

    Tracks quote state so a ``#`` inside a string literal is not read as a
    comment. Testing only whether a quote appears earlier in the line would
    be far too blunt: ``"key": 1,  # note`` is the shape of every annotated
    config example this hook exists to check.
    """
    quote: str | None = None
    index = 0
    while index < len(line):
        char = line[index]
        if quote is not None:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#":
            return index
        index += 1
    return None


def _is_wrappable(line: str, column: int, limit: int) -> bool:
    """Whether wrapping this comment would bring the line within the limit.

    Reports only what the author can actually fix. Three cases cannot be:
    a tool directive, which must stay on the line it annotates; a comment
    holding a single token longer than the space available, typically a
    URL; and a line whose code alone already overruns, which is ruff's
    E501 to report.

    Args:
        line: The full source line.
        column: Column at which the comment starts.
        limit: Maximum allowed column count.

    Returns:
        True when re-wrapping the comment text would fix the line.
    """
    if column >= limit:
        return False
    text = line[column:].strip()
    if DIRECTIVE.match(text):
        return False
    room = limit - column - 2
    tokens = text.lstrip("#").split()
    return bool(tokens) and max(len(token) for token in tokens) <= room


def _next_code_indent(lines: Sequence[str], start: int) -> int:
    """Indentation of the next line that is neither blank nor a comment."""
    for line in lines[start:]:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return len(line) - len(line.lstrip())
    return 0


def scan_lines(
    lines: Sequence[str], markdown: bool, limit: int
) -> list[tuple[int, str]]:
    """Return the (line number, message) of every violation in these lines.

    Args:
        lines: File content, already split on newlines.
        markdown: Whether to consider only fenced code blocks.
        limit: Maximum allowed column count.

    Returns:
        One entry per violation, in line order.
    """
    violations: list[tuple[int, str]] = []
    in_fence = not markdown
    anchor: int | None = None

    for number, line in enumerate(lines, start=1):
        if markdown and line.lstrip().startswith(FENCE):
            in_fence = not in_fence
            anchor = None
            continue
        if not in_fence:
            continue

        column = _comment_column(line)
        if column is None:
            anchor = None
            continue

        if len(line) > limit and _is_wrappable(line, column, limit):
            violations.append(
                (number, f"comment past column {limit} ({len(line)} wide)")
            )

        if line[:column].strip() == "":
            if (
                anchor is not None
                and column != anchor
                and column > _next_code_indent(lines, number)
            ):
                violations.append(
                    (
                        number,
                        f"continuation comment at column {column}, "
                        f"expected {anchor}",
                    )
                )
            # A continuation never re-anchors; a standalone comment ends the
            # run so the next block starts fresh.
            anchor = anchor if column == anchor else None
        else:
            anchor = column

    return violations


def find_violations(
    paths: Iterable[Path], limit: int | None = None
) -> list[tuple[Path, int, str]]:
    """Return every violation across the given Python and markdown files.

    Unreadable files are skipped: decoding is not this hook's job.

    Args:
        paths: Files to scan. Anything other than ``.py`` and ``.md`` is
            ignored, so the hook can be handed a mixed staged-file list.
        limit: Column limit; read from pyproject.toml when omitted.

    Returns:
        One entry per violation as ``(path, line number, message)``.
    """
    if limit is None:
        limit = comment_limit()
    violations: list[tuple[Path, int, str]] = []
    for path in paths:
        if path.suffix not in (".py", ".md"):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        violations.extend(
            (path, number, message)
            for number, message in scan_lines(
                content.split("\n"), path.suffix == ".md", limit
            )
        )
    return violations


def default_paths() -> list[Path]:
    """Return every scannable file under the scanned top-level directories."""
    return sorted(
        path
        for root in SCAN_ROOTS
        for suffix in ("*.py", "*.md")
        for path in (REPO_ROOT / root).rglob(suffix)
        if not any(
            str(path.relative_to(REPO_ROOT)).startswith(excluded)
            for excluded in EXCLUDED
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Report comment-hygiene violations; return 1 when any was found."""
    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(arg) for arg in args] if args else default_paths()
    violations = find_violations(paths)
    if not violations:
        return 0

    print(
        "Comment hygiene (see docs/standards/code-clarity.md): a wrapped "
        "comment continues at the column of the '#' it continues, and a "
        "comment must not push its line past the limit -- inside markdown "
        "code fences too, where ruff cannot see it.",
        file=sys.stderr,
    )
    for path, number, message in violations:
        print(f"  {path}:{number}: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
