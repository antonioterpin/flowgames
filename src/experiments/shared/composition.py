"""Load shared component configs and apply experiment overrides to them.

An experiment composes its nodes from the files under ``shared/configs`` and
edits values before handing each config to its component launcher. Loading
layers the machine-local overlay (:mod:`flowgames.local_config`), so the
values identifying this tabletop water channel come from ``local.yaml`` at
the repository root. The component selects its backend at load; nothing here
reads the backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.local_config import apply_local_overlay, deep_merge

__all__ = ["SHARED_CONFIG_DIR", "deep_merge", "load_shared_config"]

SHARED_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_shared_config(name: str) -> dict[str, Any]:
    """Load one shared component config with the machine overlay applied.

    Args:
        name: The file stem under ``shared/configs`` (e.g. ``"maxon"``) --
            also the overlay section key in ``local.yaml``.

    Returns:
        The layered config as a plain dict, null-valued keys dropped.
    """
    base = dict(gg.load_configuration(str(SHARED_CONFIG_DIR / f"{name}.yaml")))
    return apply_local_overlay(name, base)
