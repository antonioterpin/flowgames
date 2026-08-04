"""Guard the guard: ``scripts/check_console_handler.py`` must keep working.

goggles deduplicates handlers by name alone, first writer wins across every
process sharing the socket, so a second hand-rolled ``gg.ConsoleHandler(...)``
either duplicates console output (different name) or silently decides the
level for the whole machine (different level). ``attach_console`` is the one
allowed construction site and the pre-commit hook keeps it that way; these
tests pin that the hook's scanner still detects violations, still exempts the
canonical module, and still reports the repository as clean.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKER_PATH = _REPO_ROOT / "scripts" / "check_console_handler.py"
_CANONICAL = _REPO_ROOT / "src" / "flowgames" / "logging.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Import the pre-commit scanner, which lives outside any package."""
    spec = importlib.util.spec_from_file_location(
        "check_console_handler", _CHECKER_PATH
    )
    assert spec is not None, (
        f"Cannot import the console-handler scanner from {_CHECKER_PATH}; "
        "the pre-commit hook points at that path."
    )
    assert spec.loader is not None, (
        f"The console-handler scanner at {_CHECKER_PATH} has no loader; "
        "the pre-commit hook points at that path."
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_repository_has_no_stray_console_handler(checker: ModuleType) -> None:
    """No file outside ``flowgames.logging`` constructs a ConsoleHandler."""
    violations = checker.find_violations(checker.default_paths())

    assert not violations, (
        "Console handlers must be built by flowgames.logging.attach_console() "
        "so goggles' name-based dedup stays a no-op:\n  "
        + "\n  ".join(f"{path}:{line}" for path, line in violations)
    )


def test_canonical_module_is_exempt_and_still_builds_one(
    checker: ModuleType,
) -> None:
    """``flowgames.logging`` is the one place allowed to build the handler."""
    assert "ConsoleHandler(" in _CANONICAL.read_text(encoding="utf-8"), (
        f"{_CANONICAL} no longer builds the console handler, so the scanner's "
        "exemption (and this guard) would pass vacuously"
    )

    assert not checker.find_violations(
        [_CANONICAL]
    ), f"{_CANONICAL} must be exempt from the scan"


def test_direct_construction_is_flagged(
    checker: ModuleType, tmp_path: Path
) -> None:
    """A hand-rolled attach anywhere else is reported with its line number."""
    offender = tmp_path / "node.py"
    offender.write_text(
        "import goggles as gg\n"
        "\n"
        "gg.attach(\n"
        '    gg.ConsoleHandler(name="flowgames.console", level=gg.INFO),\n'
        '    scopes=["flowgames"],\n'
        ")\n",
        encoding="utf-8",
    )

    violations = checker.find_violations([offender])

    assert violations == [
        (offender, 4)
    ], f"Expected the construction on line 4 to be flagged, got {violations}"


def test_test_doubles_are_not_flagged(
    checker: ModuleType, tmp_path: Path
) -> None:
    """Monkeypatching the class is a test double, not an attach site."""
    double = tmp_path / "test_double.py"
    double.write_text(
        'monkeypatch.setattr(gg, "ConsoleHandler", lambda **k: object())\n',
        encoding="utf-8",
    )

    assert not checker.find_violations(
        [double]
    ), "Replacing the class in a test must not count as constructing it"
