"""Utility functions for detecting and configuring serial ports."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from ruamel.yaml import YAML


class HasDetectPort(Protocol):
    """Component whose ``detect_port`` classmethod lists its serial ports."""

    @classmethod
    def detect_port(cls) -> Sequence[str]:
        """Returns a sequence of detected serial ports for this component."""
        ...


def detect_first_port(component: type[HasDetectPort]) -> str:
    """Return the first port reported by ``component.detect_port()``.

    Args:
        component: Hardware class (e.g. the laser or the torque sensor)
            exposing a ``detect_port()`` classmethod.

    Returns:
        The first detected serial port.

    Raises:
        RuntimeError: If no port is detected.
    """
    ports = component.detect_port()
    if not ports:
        raise RuntimeError(
            "No port detected. Check cabling, permissions, and that the device"
            " enumerates under /dev/ttyUSB* or /dev/ttyACM*."
        )
    return ports[0]


def load_json(path: Path) -> dict[str, Any]:
    """Loads data from a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("JSON root must be an object/dict.")
    return data


def dump_json(path: Path, data: dict[str, Any]) -> None:
    """Dumps data to a JSON file with indentation."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def patch_config_port(config_path: Path, port: str, key: str) -> None:
    """Patches the serial-port field in a YAML or JSON config file.

    YAML files are round-tripped with ruamel so comments and formatting
    survive the rewrite.

    Args:
        config_path: Path to the config file (``.yaml``/``.yml`` or ``.json``).
        port: Serial port device path to write, e.g. ``/dev/ttyUSB0``.
        key: Top-level config key holding the port, e.g. ``laser_port``
            for the laser or ``port`` for the torque sensor.
    """
    suffix = config_path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        yaml_rt = YAML(typ="rt")
        yaml_rt.preserve_quotes = True
        with config_path.open("r", encoding="utf-8") as f:
            data = yaml_rt.load(f) or {}
        data[key] = port
        with config_path.open("w", encoding="utf-8") as f:
            yaml_rt.dump(data, f)
    elif suffix == ".json":
        data = load_json(config_path)
        data[key] = port
        dump_json(config_path, data)
    else:
        raise ValueError(
            f"Unsupported config extension '{config_path.suffix}'. "
            "Use .yaml/.yml or .json."
        )
