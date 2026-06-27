"""Shared vision config loader for drag_control experiments."""

from __future__ import annotations

from typing import Any

import goggles as gg
from goggles.config import PrettyConfig


def load_vision_config(*, cfg_dir: str, estimator: str) -> dict[str, Any]:
    """Load ``<cfg_dir>/vision.yaml`` and inject the chosen flow estimator.

    Args:
        cfg_dir: Setup-specific drag_control ``configs`` directory.
        estimator: Flow-field estimator name (matches a yaml under
            ``<cfg_dir>/flow_estimators/``).

    Returns:
        The loaded vision config with ``ff_estimator_config`` injected.
    """
    cfg: PrettyConfig = gg.load_configuration(
        file_path=f"{cfg_dir}/vision.yaml"
    )
    cfg["ff_estimator_config"] = f"{cfg_dir}/flow_estimators/{estimator}.yaml"
    return cfg
