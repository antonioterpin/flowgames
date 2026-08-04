"""Guard the guard: ``scripts/check_assert_messages.py`` must keep working.

A bare ``assert`` says nothing about what it was protecting, and no ruff
rule enforces the house rule that every assertion explains itself. The
``assert-messages`` hook is the only thing that does, so these tests pin
that it still finds a message-free assert, still leaves a described one
alone, still covers shipped code as well as the suite, still exempts
vendored third-party code, and still reports the repository as clean.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKER_PATH = _REPO_ROOT / "scripts" / "check_assert_messages.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Import the pre-commit scanner, which lives outside any package."""
    spec = importlib.util.spec_from_file_location(
        "check_assert_messages", _CHECKER_PATH
    )
    assert spec is not None, (
        f"Cannot import the assert-message scanner from {_CHECKER_PATH}; "
        "the pre-commit hook points at that path."
    )
    assert spec.loader is not None, (
        f"The assert-message scanner at {_CHECKER_PATH} has no loader; "
        "the pre-commit hook points at that path."
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sandbox(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Point the scanner at a throwaway tree with the same two roots."""
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    return tmp_path


def test_repository_is_clean(checker: ModuleType) -> None:
    """No assert in the suite or in shipped code is missing its message."""
    violations = checker.find_violations(checker.default_paths())

    assert not violations, "These asserts carry no message:\n  " + "\n  ".join(
        f"{path}:{line}" for path, line in violations
    )


def test_both_roots_are_scanned(checker: ModuleType, sandbox: Path) -> None:
    """A bare assert is reported wherever it sits, with its line."""
    shipped = sandbox / "src" / "module.py"
    shipped.write_text(
        "def f(x: int) -> int:\n    assert x > 0\n    return x\n",
        encoding="utf-8",
    )
    tested = sandbox / "tests" / "test_module.py"
    tested.write_text(
        "def test_f() -> None:\n    assert 1 == 1\n", encoding="utf-8"
    )

    found = checker.find_violations([shipped, tested])

    assert found == [(shipped, 2), (tested, 2)], (
        "A runtime precondition needs its message as much as a test's "
        f"verdict does; got {found}"
    )


def test_described_assert_is_left_alone(
    checker: ModuleType, sandbox: Path
) -> None:
    """An assert carrying a message is not a violation."""
    described = sandbox / "src" / "module.py"
    described.write_text(
        "def f(x: int) -> int:\n"
        "    assert x > 0, 'f is only defined for positive x'\n"
        "    return x\n",
        encoding="utf-8",
    )

    assert not checker.find_violations([described]), (
        "An assert that explains itself satisfies the rule, got "
        f"{checker.find_violations([described])}"
    )


def test_vendored_code_is_exempt(checker: ModuleType, sandbox: Path) -> None:
    """Third-party code shipped in-tree is not ours to rewrite."""
    vendored = sandbox / checker.EXCLUDED[0] / "agent.py"
    vendored.parent.mkdir(parents=True)
    vendored.write_text(
        "def f(x: int) -> int:\n    assert x > 0\n    return x\n",
        encoding="utf-8",
    )

    assert not checker.find_violations([vendored]), (
        "Vendored asserts must be exempt, or the hook would demand edits to "
        f"code we only carry; got {checker.find_violations([vendored])}"
    )


def test_files_outside_the_roots_are_ignored(
    checker: ModuleType, sandbox: Path
) -> None:
    """Only ``src/`` and ``tests/`` are the hook's business."""
    elsewhere = sandbox / "conftest_like.py"
    elsewhere.write_text(
        "def f(x: int) -> int:\n    assert x > 0\n    return x\n",
        encoding="utf-8",
    )

    assert not checker.find_violations([elsewhere]), (
        "A path outside the scanned roots must be skipped, got "
        f"{checker.find_violations([elsewhere])}"
    )


def test_unparsable_file_is_skipped(checker: ModuleType, sandbox: Path) -> None:
    """A syntax error is the formatter's problem, not this guard's."""
    broken = sandbox / "tests" / "test_broken.py"
    broken.write_text("def test_a(:\n    assert True\n", encoding="utf-8")

    assert not checker.find_violations([broken]), (
        "A file that does not parse must be skipped rather than failing the"
        " hook on someone else's behalf, got"
        f" {checker.find_violations([broken])}"
    )
