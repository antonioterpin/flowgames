"""Guard the guard: ``scripts/check_assert_messages.py`` must keep working.

A bare ``assert`` reports a line number and nothing else, and no ruff rule
enforces the house rule that every assertion says what it expected. The
``assert-messages`` hook is the only thing that does, and it is a ratchet
rather than a plain check: it has to reject new bare asserts, tolerate the
ones already recorded, and tighten its own baseline when they are fixed.
These tests pin each of those three behaviors, plus that the baseline
committed to the repository still matches the tree.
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
    """Point the scanner at a throwaway tree with its own baseline file."""
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "SCAN_ROOT", tmp_path / "tests")
    monkeypatch.setattr(checker, "BASELINE", tmp_path / "baseline.txt")
    (tmp_path / "tests").mkdir()
    return tmp_path


def test_baseline_matches_the_tree(checker: ModuleType) -> None:
    """The committed baseline is neither exceeded nor out of date."""
    counts = checker.scan(checker.default_paths())
    baseline = checker.parse_baseline(
        checker.BASELINE.read_text(encoding="utf-8")
    )

    over_budget = checker.regressions(counts, baseline)
    assert not over_budget, (
        "These files hold more bare asserts than the baseline allows:\n  "
        + "\n  ".join(
            f"{path}: {found} found, {allowed} allowed"
            for path, found, allowed in over_budget
        )
    )
    assert not checker.is_stale(counts, baseline), (
        "The baseline allows more bare asserts than the tree contains. Run "
        "scripts/check_assert_messages.py and commit the tightened file."
    )


def test_only_message_free_asserts_are_counted(
    checker: ModuleType, tmp_path: Path
) -> None:
    """An assert with a message does not count against the allowance."""
    module = tmp_path / "test_example.py"
    module.write_text(
        "def test_a() -> None:\n"
        "    assert 1 == 1\n"
        "    assert 2 == 2, 'two is two'\n"
        "    assert 3 == 3\n",
        encoding="utf-8",
    )

    assert checker.count_bare_asserts(module) == 2, (
        "Expected the two message-free asserts to be counted and the third, "
        f"which carries a message, to be ignored; got "
        f"{checker.count_bare_asserts(module)}"
    )


def test_unparsable_file_is_skipped(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A syntax error is the formatter's problem, not this guard's."""
    broken = tmp_path / "test_broken.py"
    broken.write_text("def test_a(:\n    assert True\n", encoding="utf-8")

    assert checker.count_bare_asserts(broken) == 0, (
        "A file that does not parse should contribute nothing rather than "
        "failing the hook on someone else's behalf"
    )


def test_undeclared_file_may_hold_no_bare_assert(checker: ModuleType) -> None:
    """A file absent from the baseline is allowed zero bare asserts."""
    over_budget = checker.regressions({"tests/units/test_new.py": 1}, {})

    assert over_budget == [("tests/units/test_new.py", 1, 0)], (
        "A new file with a bare assert must be reported as one found against "
        f"zero allowed; got {over_budget}"
    )


def test_file_within_its_allowance_passes(checker: ModuleType) -> None:
    """Recorded debt does not fail the hook until it grows."""
    baseline = {"tests/units/test_old.py": 3}

    assert not checker.regressions({"tests/units/test_old.py": 3}, baseline), (
        "A file exactly at its allowance is the frozen state the baseline "
        "exists to describe, not a regression"
    )
    assert checker.regressions(
        {"tests/units/test_old.py": 4}, baseline
    ), "One bare assert above the allowance is new debt and must fail"


def test_baseline_round_trips(checker: ModuleType) -> None:
    """Formatting then parsing a baseline returns the same counts."""
    counts = {"tests/units/test_a.py": 2, "tests/units/test_b.py": 11}

    assert checker.parse_baseline(checker.format_baseline(counts)) == counts, (
        "The baseline is rewritten by the hook and read back on the next "
        "run, so the two halves must agree"
    )


def test_malformed_baseline_row_is_rejected(checker: ModuleType) -> None:
    """A corrupt baseline fails loudly instead of silently allowing zero."""
    with pytest.raises(ValueError, match="Malformed baseline row"):
        checker.parse_baseline("not-a-count tests/units/test_a.py\n")


def test_improvement_tightens_the_baseline(
    checker: ModuleType, sandbox: Path
) -> None:
    """Fixing an assert rewrites the baseline and fails the run once."""
    (sandbox / "tests" / "test_example.py").write_text(
        "def test_a() -> None:\n    assert 1 == 1\n", encoding="utf-8"
    )
    checker.BASELINE.write_text("3 tests/test_example.py\n", encoding="utf-8")

    exit_code = checker.main([])

    assert exit_code == 1, (
        "Rewriting the baseline must fail the run so the tightened file gets "
        f"committed rather than silently diverging; got {exit_code}"
    )
    assert checker.parse_baseline(checker.BASELINE.read_text()) == {
        "tests/test_example.py": 1
    }, (
        "Expected the allowance to drop to the one bare assert left, got "
        f"{checker.BASELINE.read_text()!r}"
    )


def test_explicit_paths_never_rewrite_the_baseline(
    checker: ModuleType, sandbox: Path
) -> None:
    """A subset cannot tell a fixed assert from an unscanned one."""
    module = sandbox / "tests" / "test_example.py"
    module.write_text(
        "def test_a() -> None:\n    assert 1 == 1\n", encoding="utf-8"
    )
    unscanned = "3 tests/test_other.py\n1 tests/test_example.py\n"
    checker.BASELINE.write_text(unscanned, encoding="utf-8")

    exit_code = checker.main([str(module)])

    assert exit_code == 0, (
        "The scanned file is within its allowance, so checking it alone must "
        f"pass; got {exit_code}"
    )
    assert checker.BASELINE.read_text() == unscanned, (
        "Scanning one file must leave the allowances of every other file "
        "untouched, or a targeted run would erase the rest of the baseline"
    )
