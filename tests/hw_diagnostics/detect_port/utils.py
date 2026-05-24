"""Utility functions for detecting and configuring serial ports."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import goggles as gg
import yaml


class HasDetectPort(Protocol):
    """Protocol for components that can detect serial ports."""

    def detect_port(self) -> Sequence[str]:
        """Returns a sequence of detected serial ports for this component."""
        ...


def detect_first_port(component: HasDetectPort) -> str:
    """Detects the first available laser serial port."""
    ports = component.detect_port()
    if not ports:
        raise RuntimeError(
            "No port detected. "
            "Check cabling, permissions, and that the device enumerates under /dev/ttyUSB* or /dev/ttyACM*."
        )
    return ports[0]


def dump_yaml(path: Path, data: dict[str, Any]) -> None:
    """Dumps data to a YAML file."""
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
        )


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


def patch_config_port(config_path: Path, port: str) -> None:
    """Patches the laser port field in a YAML or JSON config file."""
    suffix = config_path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        data = gg.load_configuration(str(config_path))
        # Match Laser.from_config expectations
        data["PORT"] = port
        dump_yaml(config_path, data)
    elif suffix == ".json":
        data = load_json(config_path)
        data["PORT"] = port
        dump_json(config_path, data)
    else:
        raise ValueError(
            f"Unsupported config extension '{config_path.suffix}'. "
            "Use .yaml/.yml or .json."
        )
