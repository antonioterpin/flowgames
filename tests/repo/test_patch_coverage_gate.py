"""Guard the gate: ``scripts/check_patch_coverage.py`` scoping must hold.

The suite measures ``src/experiments`` for reporting only, while the
patch gate scores ``src/flowgames`` alone. diff-cover scores every
changed file that appears in ``coverage.xml``, so the moment a tree is
measured it is also gated unless the gate excludes it explicitly. These
tests pin both halves of that arrangement: the measurement stays on, and
the exclusion keeps working.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GATE_PATH = _REPO_ROOT / "scripts" / "check_patch_coverage.py"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    """Import the pre-push gate, which lives outside any package."""
    spec = importlib.util.spec_from_file_location(
        "check_patch_coverage", _GATE_PATH
    )
    assert spec is not None, (
        f"Cannot import the patch-coverage gate from {_GATE_PATH}; "
        "the pre-commit hook points at that path."
    )
    assert spec.loader is not None, (
        f"The patch-coverage gate at {_GATE_PATH} has no loader; "
        "the pre-commit hook points at that path."
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_experiments_tree_is_measured() -> None:
    """``addopts`` measures both ``flowgames`` and ``experiments``."""
    addopts = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"][
        "pytest"
    ]["ini_options"]["addopts"]

    assert "--cov=flowgames" in addopts, (
        "pyproject.toml no longer measures flowgames coverage, so the "
        "patch gate would score against an empty report"
    )
    assert "--cov=experiments" in addopts, (
        "pyproject.toml no longer measures experiments coverage, so its "
        "numbers disappear from every report again (issue #159)"
    )


def test_gate_excludes_the_ungated_patterns(
    gate: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The diff-cover invocation carries ``--exclude`` for experiments."""
    report = tmp_path / "coverage.xml"
    report.write_text("<coverage/>", encoding="utf-8")
    monkeypatch.setattr(gate, "COVERAGE_REPORT", report)
    monkeypatch.setattr(gate, "base_branch", lambda: "origin/main")
    commands: list[list[str]] = []
    monkeypatch.setattr(
        gate.subprocess,
        "run",
        lambda cmd, **_: commands.append(cmd) or SimpleNamespace(returncode=0),
    )

    exit_code = gate.main()

    assert (
        exit_code == 0
    ), "main() must forward diff-cover's zero exit code unchanged"
    assert (
        len(commands) == 1
    ), f"Expected exactly one diff-cover invocation, got {commands}"
    exclude_at = commands[0].index("--exclude")
    passed = commands[0][exclude_at + 1 :]
    assert (
        list(gate.UNGATED_PATTERNS) == passed
    ), f"diff-cover must receive every ungated pattern, got {passed}"


def test_ungated_patterns_span_the_experiments_tree(gate: ModuleType) -> None:
    """The patterns match nested experiments files and nothing gated.

    diff-cover matches exclude patterns against basenames and absolute
    paths, never repo-relative ones, so this test matches the way
    diff-cover does: against the absolute path.
    """
    nested = str(
        _REPO_ROOT
        / "src/experiments/open_loop_optimization/common/evaluator.py"
    )
    assert any(
        fnmatch.fnmatch(nested, pattern) for pattern in gate.UNGATED_PATTERNS
    ), (
        f"{nested} escapes every ungated pattern, so a deep experiments "
        "change would hit the patch gate issue #159 defers"
    )

    gated = str(_REPO_ROOT / "src/flowgames/logging.py")
    assert not any(
        fnmatch.fnmatch(gated, pattern) for pattern in gate.UNGATED_PATTERNS
    ), f"{gated} matches an ungated pattern, so the gate went quiet"
