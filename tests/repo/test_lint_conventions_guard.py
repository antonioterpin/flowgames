"""Guard the guard: ``scripts/check_lint_conventions.py`` must keep working.

The conventions it enforces are invisible to Ruff. ``PLW0603`` does not
report a ``global`` rebound by tuple unpacking, which is the form every
component logger uses; no rule objects to ``getattr(import_module("a.b"),
"C")`` even though it names one symbol of one module the long way round;
and nothing requires a ``# noqa`` to say why it is there. These tests pin
that the scanner still detects all three, still honours the shrinking
allowlist in both directions, and still reports the repository as clean.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKER_PATH = _REPO_ROOT / "scripts" / "check_lint_conventions.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Import the pre-commit scanner, which lives outside any package."""
    spec = importlib.util.spec_from_file_location(
        "check_lint_conventions", _CHECKER_PATH
    )
    assert spec is not None, (
        f"Cannot import the lint-conventions scanner from {_CHECKER_PATH}; "
        "the pre-commit hook points at that path."
    )
    assert spec.loader is not None, (
        f"The lint-conventions scanner at {_CHECKER_PATH} has no loader; "
        "the pre-commit hook points at that path."
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(tmp_path: Path, source: str) -> Path:
    """Write a module under a temporary path and return it."""
    path = tmp_path / "module.py"
    path.write_text(source, encoding="utf-8")
    return path


def test_tuple_unpacked_global_is_reported(
    checker: ModuleType, tmp_path: Path
) -> None:
    """The form Ruff's PLW0603 misses is exactly the one that must fail."""
    offender = _write(
        tmp_path,
        "a = None\nb = None\n\n\nclass C:\n"
        "    def m(self):\n        global a, b\n        a, b = 1, 2\n",
    )

    violations = checker.find_violations([offender])

    assert violations, (
        "A global rebound by tuple unpacking must be reported; Ruff's "
        "PLW0603 does not report it, which is why this guard exists"
    )


def test_plain_global_is_reported(checker: ModuleType, tmp_path: Path) -> None:
    """The form Ruff does report must not fall through this guard either."""
    offender = _write(
        tmp_path, "a = None\n\n\ndef m():\n    global a\n    a = 1\n"
    )

    assert checker.find_violations(
        [offender]
    ), "A plainly rebound module global must be reported"


@pytest.mark.parametrize(
    "expression",
    [
        'getattr(importlib.import_module("a.b"), "C")',
        'importlib.import_module("a.b").C',
    ],
)
def test_static_importlib_lookup_is_reported(
    checker: ModuleType, tmp_path: Path, expression: str
) -> None:
    """Naming one symbol of one module through importlib must fail."""
    offender = _write(tmp_path, f"import importlib\n\nvalue = {expression}\n")

    violations = checker.find_violations([offender])

    assert violations, (
        f"{expression} resolves what `from a.b import C` resolves, so it "
        "must be reported and written as an import"
    )


@pytest.mark.parametrize(
    "expression",
    [
        "importlib.import_module(module_path)",
        'getattr(importlib.import_module("a.b"), class_name)',
    ],
)
def test_dynamic_importlib_lookup_is_allowed(
    checker: ModuleType, tmp_path: Path, expression: str
) -> None:
    """A computed module path or attribute is a genuine dynamic lookup."""
    clean = _write(
        tmp_path,
        "import importlib\n\nmodule_path = 'a.b'\nclass_name = 'C'\n"
        f"value = {expression}\n",
    )

    assert not checker.find_violations([clean]), (
        f"{expression} cannot be written as an import, so the guard must "
        "leave it alone"
    )


@pytest.mark.parametrize(
    "source",
    [
        "value = 1  # noqa: ARG001\n",
        "value = 1  # noqa: ARG001, PLR2004\n",
    ],
)
def test_unmotivated_noqa_is_reported(
    checker: ModuleType, tmp_path: Path, source: str
) -> None:
    """A directive that states no reason is indistinguishable from a bug."""
    offender = _write(tmp_path, source)

    assert checker.find_violations([offender]), (
        "A noqa carrying no reason must be reported; the next reader cannot "
        "tell an accepted constraint from an unfixed problem"
    )


@pytest.mark.parametrize(
    "source",
    [
        "value = 1  # noqa: ARG001 - the caller owns this argument\n",
        "# The caller owns this argument.\nvalue = 1  # noqa: ARG001\n",
    ],
)
def test_motivated_noqa_is_allowed(
    checker: ModuleType, tmp_path: Path, source: str
) -> None:
    """A reason may sit after the codes or on the line above."""
    clean = _write(tmp_path, source)

    assert not checker.find_violations(
        [clean]
    ), f"A motivated noqa must be left alone, got a report for: {source!r}"


def test_allowlisted_file_may_keep_its_globals(checker: ModuleType) -> None:
    """An allowlisted module is exempt while its migration is pending."""
    allowlisted = _REPO_ROOT / next(iter(checker.GLOBAL_REBIND_ALLOWLIST))

    assert not checker.find_violations(
        [allowlisted]
    ), f"{allowlisted} is allowlisted, so it must not be reported yet"


def test_allowlist_entry_without_globals_is_reported(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The allowlist may only shrink, so a converted module must leave it."""
    converted = _write(tmp_path, "value = 1\n")
    relative = checker._relative(converted)
    monkeypatch.setattr(
        checker, "GLOBAL_REBIND_ALLOWLIST", frozenset({relative})
    )

    stale = checker.find_stale_allowlist_entries([converted])

    assert stale == [relative], (
        "A module that no longer rebinds globals must be reported as a stale "
        f"allowlist entry, got {stale}"
    )


def test_repository_satisfies_both_conventions(checker: ModuleType) -> None:
    """The shipped tree must pass the hook it installs."""
    paths = checker.default_paths()

    assert not checker.find_violations(
        paths
    ), "The repository must satisfy the conventions its own hook enforces"
    assert not checker.find_stale_allowlist_entries(paths), (
        "Every allowlisted module must still rebind module globals; remove "
        "the converted ones from GLOBAL_REBIND_ALLOWLIST"
    )
