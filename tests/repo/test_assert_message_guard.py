"""Guard the guard: ``scripts/check_assert_messages.py`` must keep working.

A bare ``assert`` says nothing about the contract it was pinning, and no
ruff rule enforces the house rule that every assertion explains itself. The
``assert-messages`` hook is the only thing that does, so these tests pin
that it still finds a message-free assert, still leaves a described one
alone, still ignores the shipped code whose asserts are preconditions
rather than verdicts, and still reports the suite as clean.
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


def test_test_suite_is_clean(checker: ModuleType) -> None:
    """No assert in the suite is missing its message."""
    violations = checker.find_violations(checker.default_paths())

    assert not violations, "These asserts carry no message:\n  " + "\n  ".join(
        f"{path}:{line}" for path, line in violations
    )


def test_message_free_assert_is_flagged(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare assert is reported with the line it sits on."""
    monkeypatch.setattr(checker, "SCAN_ROOT", tmp_path)
    offender = tmp_path / "test_example.py"
    offender.write_text(
        "def test_a() -> None:\n    assert 1 == 1\n", encoding="utf-8"
    )

    assert checker.find_violations([offender]) == [(offender, 2)], (
        "The bare assert on line 2 must be reported, got "
        f"{checker.find_violations([offender])}"
    )


def test_described_assert_is_left_alone(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An assert carrying a message is not a violation."""
    monkeypatch.setattr(checker, "SCAN_ROOT", tmp_path)
    described = tmp_path / "test_example.py"
    described.write_text(
        "def test_a() -> None:\n    assert 1 == 1, 'one is one'\n",
        encoding="utf-8",
    )

    assert not checker.find_violations([described]), (
        "An assert that explains itself satisfies the rule, got "
        f"{checker.find_violations([described])}"
    )


def test_shipped_code_is_not_scanned(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An assert outside ``tests/`` is a precondition, not a verdict."""
    monkeypatch.setattr(checker, "SCAN_ROOT", tmp_path / "tests")
    (tmp_path / "tests").mkdir()
    module = tmp_path / "module.py"
    module.write_text(
        "def f(x: int) -> int:\n    assert x > 0\n    return x\n",
        encoding="utf-8",
    )

    assert not checker.find_violations([module]), (
        "Runtime asserts in shipped code are out of scope, got "
        f"{checker.find_violations([module])}"
    )


def test_unparsable_file_is_skipped(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A syntax error is the formatter's problem, not this guard's."""
    monkeypatch.setattr(checker, "SCAN_ROOT", tmp_path)
    broken = tmp_path / "test_broken.py"
    broken.write_text("def test_a(:\n    assert True\n", encoding="utf-8")

    assert not checker.find_violations([broken]), (
        "A file that does not parse must be skipped rather than failing the "
        f"hook on someone else's behalf, got {checker.find_violations([broken])}"
    )
