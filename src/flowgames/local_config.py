"""The machine-local configuration overlay.

The values identifying one tabletop water channel and the machine driving it
-- device serials and ports, calibration results, vendor install paths --
live in ``local.yaml`` at the repository root, git-ignored. Committed configs
keep ``null`` sentinels in their place, and ``local.yaml.example`` (also at
the root) documents every key with the command that discovers its value on a
new install.

Each top-level section of the overlay is named after a config file's stem and
deep-merges over that config wherever it is loaded: nested dicts merge key by
key, scalars and lists are replaced whole, and keys still ``null`` after the
merge are dropped so consumers see an unset key as absent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import goggles as gg

# The repository root (src/flowgames/local_config.py -> two levels up from
# src). FLOWGAMES_LOCAL_CONFIG overrides the location, which the test suite
# uses to stay hermetic on a machine whose local.yaml exists.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def local_config_path() -> str:
    """The overlay's location on this machine.

    Returns:
        ``FLOWGAMES_LOCAL_CONFIG`` if set, else ``local.yaml`` at the
        repository root.
    """
    return os.environ.get(
        "FLOWGAMES_LOCAL_CONFIG", str(_REPO_ROOT / "local.yaml")
    )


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


def prune_nulls(value: Any) -> Any:
    """Drop dict keys whose value is None, recursively (lists included).

    Args:
        value: Any configuration value.

    Returns:
        The value with every null-valued dict key removed.
    """
    if isinstance(value, dict):
        return {
            key: prune_nulls(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, list):
        return [prune_nulls(item) for item in value]
    return value


def overlay_section(name: str, *, path: str | None = None) -> dict[str, Any]:
    """One section of the machine-local overlay, empty when unset.

    Args:
        name: The section key -- the base config file's stem.
        path: Overlay location; defaults to :func:`local_config_path`.

    Returns:
        The section as a dict; an absent file or section is empty.

    Raises:
        ValueError: If the section exists but is not a mapping.
    """
    overlay_path = path or local_config_path()
    if not os.path.exists(overlay_path):
        return {}
    section = dict(gg.load_configuration(overlay_path)).get(name)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(
            f"Section '{name}' in {overlay_path} must be a mapping, got "
            f"{type(section).__name__}."
        )
    return section


def apply_local_overlay(
    name: str, config: dict[str, Any], *, path: str | None = None
) -> dict[str, Any]:
    """Layer the machine-local overlay over one loaded config.

    Args:
        name: The overlay section key -- the base config file's stem.
        config: The loaded base config.
        path: Overlay location; defaults to :func:`local_config_path`.

    Returns:
        The layered config with null-valued keys dropped.
    """
    merged = deep_merge(config, overlay_section(name, path=path))
    pruned = prune_nulls(merged)
    assert isinstance(pruned, dict), "Pruning a mapping yields a mapping."
    return pruned
