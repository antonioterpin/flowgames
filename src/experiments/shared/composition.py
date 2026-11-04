"""Load shared component configs and apply experiment overrides to them.

Each component starts with a shared config, then the machine-local overlay,
then its experiment overrides. Instances of the same device type can use
different channels. Launchers receive the resolved configuration.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.local_config import apply_local_overlay, deep_merge

__all__ = ["SHARED_CONFIG_DIR", "deep_merge", "load_shared_config"]

SHARED_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_shared_config(
    name: str, *, overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Load defaults, apply the local overlay, then component overrides.

    Args:
        name: The file stem under ``shared/configs`` (e.g. ``"maxon"``) --
            also the overlay section key in ``local.yaml``.
        overrides: Settings for this component instance. These take precedence
            over the local overlay and merge nested mappings recursively.

    Returns:
        The resolved config. Null defaults are dropped before overrides;
        explicit null overrides are retained for settings that accept them.
    """
    base = dict(gg.load_configuration(str(SHARED_CONFIG_DIR / f"{name}.yaml")))
    defaults = apply_local_overlay(name, base)
    return deep_merge(defaults, dict(overrides or {}))
