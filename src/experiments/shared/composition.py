"""Load shared component configs and apply experiment overrides to them.

An experiment composes its nodes from the files under ``shared/configs`` and
edits values before handing each config to its component launcher. The
component selects its backend at load; nothing here reads the backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import goggles as gg

SHARED_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_shared_config(name: str) -> dict[str, Any]:
    """Load one shared component config by file stem.

    Args:
        name: The file stem under ``shared/configs`` (e.g. ``"maxon"``).

    Returns:
        The parsed config as a plain dict.
    """
    return dict(gg.load_configuration(str(SHARED_CONFIG_DIR / f"{name}.yaml")))


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge ``overlay`` over ``base`` without mutating either.

    Nested dicts merge key by key; any other value -- scalars and lists
    alike -- is replaced by the overlay's.

    Args:
        base: Mapping providing the defaults.
        overlay: Mapping whose values win on conflict.

    Returns:
        The merged mapping.
    """
    merged = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged
