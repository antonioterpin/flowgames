"""Checkout command routing without importing or accessing hardware."""

import sys
from pathlib import Path

import pytest
import tomllib

from flowgames import diagnostics

COMMANDS = {
    "flowgames-gsv-amplifiers": "detect_port.gsv_amplifiers",
    "flowgames-detect-torque": "detect_port.torque_sensor",
    "flowgames-detect-laser": "detect_port.laser",
    "flowgames-torque": "torque_sensor",
    "flowgames-apisqueen": "actuation_apisqueen",
    "flowgames-maxon": "maxon.actuation_maxon",
    "flowgames-maxon-benchmark": "maxon.actuation_maxon_benchmark",
    "flowgames-myactuator-test": "myactuator.actuation_myactuator",
    "flowgames-myactuator-benchmark": (
        "myactuator.actuation_myactuator_benchmark"
    ),
    "flowgames-vision": "vision",
}


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide just enough checkout structure for routing checks."""
    monkeypatch.setattr(
        diagnostics, "__file__", str(tmp_path / "src/flowgames/diagnostics.py")
    )
    (tmp_path / "pyproject.toml").touch()
    for relative in COMMANDS.values():
        source = tmp_path.joinpath(
            "tests", "hw_diagnostics", *relative.split(".")
        ).with_suffix(".py")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
    return tmp_path


@pytest.mark.parametrize(("command", "relative"), COMMANDS.items())
def test_registered_shortcuts_preserve_arguments(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    relative: str,
) -> None:
    """Each installed name routes to its module with the caller's arguments."""
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    entry = tomllib.loads(project.read_text())["project"]["scripts"][command]
    module, function = entry.split(":")
    assert module == diagnostics.__name__, f"Unexpected dispatcher: {entry}"
    monkeypatch.setattr(sys, "argv", [command, "--help"])
    previous_path = sys.path[:]
    calls = []

    def run(name: str, *, run_name: str, alter_sys: bool) -> dict:
        calls.append((name, run_name, alter_sys, sys.argv[:], sys.path[0]))
        return {}

    monkeypatch.setattr(diagnostics.runpy, "run_module", run)
    getattr(diagnostics, function)()
    assert calls == [
        (
            f"tests.hw_diagnostics.{relative}",
            "__main__",
            True,
            [command, "--help"],
            str(checkout),
        )
    ], f"Wrong command or arguments forwarded: {calls}"
    assert sys.path == previous_path, "Shortcut leaked its import path"


def test_diagnostic_exit_code_is_preserved(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Diagnostic failure must reach the shell and restore the import path."""
    previous_path = sys.path[:]

    def fail(*args, **kwargs) -> None:
        raise SystemExit(7)

    monkeypatch.setattr(diagnostics.runpy, "run_module", fail)
    with pytest.raises(SystemExit) as exc:
        diagnostics.torque()
    assert exc.value.code == 7, "The shortcut swallowed the diagnostic exit"
    assert sys.path == previous_path, "Failed diagnostic leaked its path"


@pytest.mark.parametrize(
    "missing", ["pyproject.toml", "tests/hw_diagnostics/vision.py"]
)
def test_missing_checkout_explains_installation(
    checkout: Path, missing: str
) -> None:
    """A wheel-only install gets actionable guidance before any imports."""
    (checkout / missing).unlink()
    with pytest.raises(SystemExit, match="uv pip install --no-deps --editable"):
        diagnostics.vision()
