"""Load a downloaded PDE estimator and its relative checkpoint paths."""

import json
from pathlib import Path
from typing import Any

import yaml


def configuration(
    directory: Path,
    *,
    repetition: int = 0,
    update: int = 5,
    method: str = "art",
) -> dict[str, Any]:
    """Resolve the estimator actually deployed after validation review."""
    directory = Path(directory).resolve()
    if (directory / "deployments.json").exists():
        rows = json.loads((directory / "deployments.json").read_text())
        matches = [
            r
            for r in rows
            if (r["method"], r["repetition"], r["update"])
            == (method, repetition, update)
        ]
        if len(matches) != 1:
            raise ValueError(
                "Select one released method, repetition, and update"
            )
        directory = directory / matches[0]["deployed"]
    config = yaml.safe_load((directory / "estimator.yaml").read_text())
    if "load_from" in config:
        config["load_from"] = str(directory / config["load_from"])
        config["config"]["estimators_list_path"] = str(
            directory / config["config"]["estimators_list_path"]
        )
    return config
