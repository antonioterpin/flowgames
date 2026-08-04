"""Guard the guard: ``scripts/check_comment_hygiene.py`` must keep working.

A wrapped comment whose ``#`` drifts off its anchor is invisible in review
and spreads by copy, and ruff never sees inside a markdown code fence, so
annotated examples there drift past the line limit unchecked. The
``comment-hygiene`` hook is the only thing that catches either; these tests
pin that its scanner still detects both defects, still leaves correct code
alone, and still reports the repository as clean.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKER_PATH = _REPO_ROOT / "scripts" / "check_comment_hygiene.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Import the pre-commit scanner, which lives outside any package."""
    spec = importlib.util.spec_from_file_location(
        "check_comment_hygiene", _CHECKER_PATH
    )
    assert spec is not None, (
        f"Cannot import the comment-hygiene scanner from {_CHECKER_PATH}; "
        "the pre-commit hook points at that path."
    )
    assert spec.loader is not None, (
        f"The comment-hygiene scanner at {_CHECKER_PATH} has no loader; "
        "the pre-commit hook points at that path."
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_repository_is_clean(checker: ModuleType) -> None:
    """No tracked Python or markdown file violates comment hygiene."""
    violations = checker.find_violations(checker.default_paths())

    assert (
        not violations
    ), "Comment-hygiene violations found:\n  " + "\n  ".join(
        f"{path}:{number}: {message}" for path, number, message in violations
    )


def test_limit_comes_from_pyproject(checker: ModuleType) -> None:
    """The limit tracks ruff's line-length rather than a second constant."""
    assert checker.comment_limit() == 80, (
        "Expected ruff's line-length from pyproject.toml; a mismatch means "
        "the hook and ruff would disagree about what is too long"
    )


def test_misaligned_continuation_is_flagged(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A continuation one column off its anchor is reported."""
    offender = tmp_path / "example.md"
    offender.write_text(
        "```python\n"
        "config = {\n"
        '    "a": 1,     # first line\n'
        "                 # drifted one column right\n"
        "}\n"
        "```\n",
        encoding="utf-8",
    )

    violations = checker.find_violations([offender])

    assert len(violations) == 1, f"Expected one violation, got {violations}"
    path, number, message = violations[0]
    assert (path, number) == (offender, 4), f"Wrong location: {violations}"
    assert "expected 16" in message, f"Wrong anchor reported: {message}"


def test_aligned_continuation_is_accepted(
    checker: ModuleType, tmp_path: Path
) -> None:
    """The same block passes once the continuation sits on its anchor."""
    clean = tmp_path / "example.md"
    clean.write_text(
        "```python\n"
        "config = {\n"
        '    "a": 1,     # first line\n'
        "                # aligned with the comment above\n"
        "}\n"
        "```\n",
        encoding="utf-8",
    )

    assert not checker.find_violations(
        [clean]
    ), "A continuation on its anchor column must be accepted"


def test_standalone_comment_is_not_a_continuation(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A comment indented to the code below introduces it, not continues."""
    clean = tmp_path / "example.md"
    clean.write_text(
        "```bash\n"
        "first_command --flag       # what it does\n"
        "# ... then the next step ...\n"
        "second_command\n"
        "```\n",
        encoding="utf-8",
    )

    assert not checker.find_violations(
        [clean]
    ), "A standalone comment at code level must not be read as a continuation"


def test_over_long_comment_in_fence_is_flagged(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A fenced comment past the limit is reported with its width."""
    offender = tmp_path / "example.md"
    offender.write_text(
        "```python\n" f'value = 1  # {"word " * 20}\n' "```\n",
        encoding="utf-8",
    )

    violations = checker.find_violations([offender])

    assert len(violations) == 1, f"Expected one violation, got {violations}"
    assert "past column 80" in violations[0][2], violations[0][2]


def test_markdown_prose_is_ignored(checker: ModuleType, tmp_path: Path) -> None:
    """Only fenced blocks are scanned; headings and prose are not comments."""
    clean = tmp_path / "prose.md"
    clean.write_text(
        "# A heading, not a comment\n"
        "\n" + "Prose may run well past the limit: " + "word " * 30 + "\n",
        encoding="utf-8",
    )

    assert not checker.find_violations(
        [clean]
    ), "Markdown headings and prose must not be treated as code comments"


def test_long_code_line_is_left_to_ruff(
    checker: ModuleType, tmp_path: Path
) -> None:
    """When the code alone overruns, wrapping the comment cannot help."""
    offender = tmp_path / "module.py"
    offender.write_text(f'value = "{"x" * 90}"  # short\n', encoding="utf-8")

    assert not checker.find_violations([offender]), (
        "A line whose code alone exceeds the limit is ruff's E501 to "
        "report, not this hook's"
    )


@pytest.mark.parametrize(
    "directive",
    [
        "# type: ignore[attr-defined]",
        "# noqa: PLC0415",
        "# pyright: ignore[reportArgumentType]",
        "# pragma: no cover",
    ],
)
def test_tool_directives_are_exempt(
    checker: ModuleType, tmp_path: Path, directive: str
) -> None:
    """A directive silences nothing once moved off its line, so leave it."""
    offender = tmp_path / "module.py"
    offender.write_text(
        f'value = call({"a" * 55})  {directive}\n', encoding="utf-8"
    )

    assert not checker.find_violations([offender]), (
        f"{directive} must stay on the line it annotates, so the width rule "
        "cannot apply to it"
    )


def test_unbreakable_token_is_exempt(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A URL longer than the available width cannot be wrapped shorter."""
    offender = tmp_path / "module.py"
    offender.write_text(
        "# https://example.com/" + "path/" * 20 + "\n", encoding="utf-8"
    )

    assert not checker.find_violations(
        [offender]
    ), "Wrapping cannot shorten a comment whose single token exceeds the room"


def test_wrappable_prose_next_to_a_directive_is_still_flagged(
    checker: ModuleType, tmp_path: Path
) -> None:
    """The exemption keys on the directive, not on merely being long."""
    offender = tmp_path / "module.py"
    offender.write_text(f'value = 1  # {"word " * 20}\n', encoding="utf-8")

    assert checker.find_violations(
        [offender]
    ), "Ordinary long prose must still be reported"


def test_python_files_are_scanned_without_fences(
    checker: ModuleType, tmp_path: Path
) -> None:
    """Python needs no fence to be scanned, unlike markdown."""
    offender = tmp_path / "module.py"
    offender.write_text(
        "value = 1  # first line\n    # drifted\n", encoding="utf-8"
    )

    violations = checker.find_violations([offender])

    assert len(violations) == 1, f"Expected one violation, got {violations}"
    assert violations[0][1] == 2, f"Wrong line reported: {violations}"


def test_unrelated_suffixes_are_ignored(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A mixed staged-file list may include files this hook does not own."""
    other = tmp_path / "config.yaml"
    other.write_text("key: value  # a\n     # b\n", encoding="utf-8")

    assert not checker.find_violations(
        [other]
    ), "Only .py and .md files are this hook's concern"
