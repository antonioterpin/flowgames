"""Guard against the test documentation drifting from the test tree.

``docs/tests/`` describes the suite as a set of file tables, and the tables
are maintained by hand. Both halves of that contract have already broken
once: pages listed ``solvers/test_*.py`` files that never existed, and test
files landed with no row anywhere. Neither is visible from the diff that
causes it -- adding a test file does not touch the docs, and renaming one
does not touch the page that names it.

Three checks, one per way the two can diverge:

- every ``.py`` path the pages name exists (catches renames and phantoms),
- every test file has a row somewhere (catches undocumented additions),
- every test package ``__init__.py`` states what its folder covers.

A reference is matched by path suffix, because the tables name files
relative to the folder the page documents (``wrappers/test_gym_wrapper.py``)
rather than from the repository root. Two files with the same name in
different folders therefore satisfy each other's reference. That is a known
limitation of matching by suffix; both files still need their own row.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TESTS_ROOT = _REPO_ROOT / "tests"
_DOCS_ROOT = _REPO_ROOT / "docs" / "tests"
_PY_REFERENCE_RE = re.compile(r"`([\w./-]+\.py)`")

# Test files a page describes before they exist, so a pull request can
# document what it is about to add. Entries are repository-relative and are
# expected to be short-lived: the file lands, the entry goes.
_FORWARD_REFERENCES: tuple[str, ...] = ()


def _repository_python_files() -> set[str]:
    """Return every Python file in the tree, as posix repo-relative paths."""
    return {
        path.relative_to(_REPO_ROOT).as_posix()
        for path in _REPO_ROOT.rglob("*.py")
        if not any(
            part in {".venv", "__pycache__", "mutants", ".claude"}
            for part in path.relative_to(_REPO_ROOT).parts
        )
    }


def _test_files() -> list[str]:
    """Return every collected test module, as posix repo-relative paths."""
    return sorted(
        path.relative_to(_REPO_ROOT).as_posix()
        for path in _TESTS_ROOT.rglob("test_*.py")
        if "__pycache__" not in path.parts
    )


def _documented_references() -> dict[str, list[str]]:
    """Return each ``.py`` path named in the docs, mapped to its pages."""
    references: dict[str, list[str]] = {}
    for page in sorted(_DOCS_ROOT.rglob("*.md")):
        page_name = page.relative_to(_REPO_ROOT).as_posix()
        for match in _PY_REFERENCE_RE.finditer(
            page.read_text(encoding="utf-8")
        ):
            references.setdefault(match.group(1), []).append(page_name)
    return references


def _matches(reference: str, path: str) -> bool:
    """Whether a documented reference names this repository-relative path."""
    return path == reference or path.endswith(f"/{reference}")


def test_documented_files_exist() -> None:
    """Every ``.py`` file the test docs name is present in the tree."""
    existing = _repository_python_files()
    phantoms = {
        reference: pages
        for reference, pages in _documented_references().items()
        if reference not in _FORWARD_REFERENCES
        and not any(_matches(reference, path) for path in existing)
    }
    assert not phantoms, (
        "docs/tests/ names files that do not exist. Fix the row, or add the "
        "path to _FORWARD_REFERENCES when the file lands in this pull "
        f"request:\n  "
        + "\n  ".join(
            f"{ref} ({', '.join(pages)})"
            for ref, pages in sorted(phantoms.items())
        )
    )


def test_repository_files_are_found_from_any_checkout_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bookkeeping-dir filter must apply to repo-relative parts only.

    A checkout under ``.claude/worktrees/`` puts ``.claude`` in every
    file's absolute path; filtering on absolute parts made the repository
    look empty, so every documented reference read as a phantom and the
    docs-tree guard failed on any such worktree.
    """
    repo = tmp_path / ".claude" / "worktrees" / "checkout"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "kept.py").write_text("")
    (repo / ".claude").mkdir()
    (repo / ".claude" / "excluded.py").write_text("")
    monkeypatch.setattr("tests.repo.test_docs_test_tree._REPO_ROOT", repo)

    assert _repository_python_files() == {"src/kept.py"}, (
        "files must be found from a .claude worktree, and only "
        "repo-level bookkeeping dirs excluded"
    )


def test_every_test_file_is_documented() -> None:
    """Every test module has a row in some ``docs/tests/`` page."""
    references = _documented_references()
    undocumented = [
        path
        for path in _test_files()
        if not any(_matches(reference, path) for reference in references)
    ]
    assert not undocumented, (
        "These test files have no row in docs/tests/. Add one to the page "
        "covering their folder, saying what behavior the file pins:\n  "
        + "\n  ".join(undocumented)
    )


def test_test_packages_describe_themselves() -> None:
    """Every ``__init__.py`` under ``tests/`` carries a module docstring."""
    undescribed = [
        path.relative_to(_REPO_ROOT).as_posix()
        for path in sorted(_TESTS_ROOT.rglob("__init__.py"))
        if "__pycache__" not in path.parts
        and not ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert not undescribed, (
        "These test packages have no module docstring summarizing what the "
        "folder covers (see docs/standards/testing.md):\n  "
        + "\n  ".join(undescribed)
    )


def test_some_documented_reference_exists() -> None:
    """Sanity check: the docs scan actually finds file references."""
    assert _documented_references(), (
        "No `*.py` references found under docs/tests/. Either _PY_REFERENCE_RE "
        "or the page scan broke -- which would make the drift guards above "
        "pass vacuously -- or the pages genuinely stopped naming files."
    )
