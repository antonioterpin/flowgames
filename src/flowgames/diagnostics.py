"""Console entry points for the checkout's manual hardware diagnostics.

These tools use configs and supporting modules from ``tests/``. Install
FlowGames in editable mode from the checkout to make their shortcuts
available alongside the packaged dashboard and CAN CLI.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def _run(module: str) -> None:
    """Run a checkout diagnostic, preserving its arguments and exit status.

    Args:
        module: Fully qualified diagnostic module name.
    """
    checkout = Path(__file__).resolve().parents[2]
    source = checkout.joinpath(*module.split(".")).with_suffix(".py")
    if not (checkout / "pyproject.toml").is_file() or not source.is_file():
        raise SystemExit(
            "Hardware diagnostic shortcuts require a FlowGames checkout. "
            "From its root, run: uv pip install --no-deps --editable ."
        )

    # Console scripts start in .venv/bin; add the checkout so its tests
    # package resolves just as it does with `python -m` from the repo root.
    previous_path = sys.path[:]
    sys.path.insert(0, str(checkout))
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        sys.path[:] = previous_path


def gsv_amplifiers() -> None:
    """List torque amplifier identities without opening their ports."""
    _run("tests.hw_diagnostics.detect_port.gsv_amplifiers")


def detect_torque() -> None:
    """Find a torque data port, optionally updating a supplied config."""
    _run("tests.hw_diagnostics.detect_port.torque_sensor")


def detect_laser() -> None:
    """Probe for the laser port, optionally updating a supplied config."""
    _run("tests.hw_diagnostics.detect_port.laser")


def torque() -> None:
    """Run the torque sensor diagnostic CLI."""
    _run("tests.hw_diagnostics.torque_sensor")


def apisqueen() -> None:
    """Run the Apisqueen actuation diagnostic."""
    _run("tests.hw_diagnostics.actuation_apisqueen")


def maxon() -> None:
    """Run the Maxon actuation diagnostic."""
    _run("tests.hw_diagnostics.maxon.actuation_maxon")


def maxon_benchmark() -> None:
    """Run the Maxon timing benchmark."""
    _run("tests.hw_diagnostics.maxon.actuation_maxon_benchmark")


def myactuator_test() -> None:
    """Run the MyActuator production-driver diagnostic."""
    _run("tests.hw_diagnostics.myactuator.actuation_myactuator")


def myactuator_benchmark() -> None:
    """Run the MyActuator timing benchmark."""
    _run("tests.hw_diagnostics.myactuator.actuation_myactuator_benchmark")


def vision() -> None:
    """Run the camera and laser diagnostic CLI."""
    _run("tests.hw_diagnostics.vision")
