"""Compose the drag_control node configs from the shared component files.

The vision node starts from ``shared/configs/vision.yaml``: the camera file
it names is inlined (with the machine-local overlay applied), the flow
estimator is selected by name, and the experiment's edits are deep-merged
on top. No backend selection happens here: the camera factory picks the
hardware or simulated backend when the component loads.

An estimator name resolves to the drag_control variant of the same name
under ``configs/flow_estimators`` when one exists, and otherwise to the
shared component default (``shared/configs/flow_estimator.yaml``).
Estimator files carry only the algorithm; every shape the node runs at is
one of the vision node's own config keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import goggles as gg

from experiments.shared.composition import deep_merge, load_shared_config
from flowgames.local_config import prune_nulls

_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
_FLOW_ESTIMATORS_DIR = _CONFIGS_DIR / "flow_estimators"


def load_filter_bank_config() -> dict[str, Any]:
    """The filter-bank node config shared by both drag_control setups.

    Returns:
        The filter-bank config dict.
    """
    return dict(gg.load_configuration(str(_CONFIGS_DIR / "filter_bank.yaml")))


def _estimator_config(name: str) -> dict[str, Any]:
    """Resolve a flow-estimator name to its config dict.

    Args:
        name: The estimator name -- a file stem under
            ``configs/flow_estimators``, or the shared component
            default's ``estimator`` value.

    Returns:
        The estimator config dict, with any ``estimators_list_path``
        resolved to an absolute path.

    Raises:
        ValueError: If the name matches neither a drag_control variant
            nor the shared component default.
    """
    variant = _FLOW_ESTIMATORS_DIR / f"{name}.yaml"
    if variant.is_file():
        config = dict(gg.load_configuration(str(variant)))
        inner = config.get("config")
        if isinstance(inner, dict) and "estimators_list_path" in inner:
            inner["estimators_list_path"] = str(
                _FLOW_ESTIMATORS_DIR / str(inner["estimators_list_path"])
            )
        return config
    shared = load_shared_config("flow_estimator")
    if shared.get("estimator") == name:
        return shared
    variants = sorted(path.stem for path in _FLOW_ESTIMATORS_DIR.glob("*.yaml"))
    raise ValueError(
        f"Unknown flow estimator '{name}'; expected the shared default "
        f"'{shared.get('estimator')}' or a variant among {variants}."
    )


def load_vision_config(
    *,
    estimator: str,
    image_topic: str,
    flow_topic: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The vision-node config, composed and ready for the launcher.

    Args:
        estimator: Flow-estimator name (see :func:`_estimator_config`).
        image_topic: Bus topic for the published image pair.
        flow_topic: Bus topic for the published flow field.
        overrides: Config edits deep-merged over the composed config;
            null-valued keys are dropped, so nulling one falls back to
            the shared default.

    Returns:
        The vision-node config dict.
    """
    node = load_shared_config("vision")
    camera_file = str(node.pop("camera"))
    node.pop("flow_estimator")
    node["camera_config"] = load_shared_config(
        camera_file.removesuffix(".yaml")
    )["camera_config"]
    node["ff_estimator_config"] = _estimator_config(estimator)
    node["image_topic"] = image_topic
    node["flow_topic"] = flow_topic
    if overrides:
        pruned = prune_nulls(overrides)
        assert isinstance(pruned, dict), "Pruning a mapping yields a mapping."
        node = deep_merge(node, pruned)
    return node


def resolve_vision_config_demand(
    config: dict[str, Any], *, flow_required: bool
) -> tuple[dict[str, Any], bool]:
    """Resolve stream controls and whether the vision process is required.

    Explicit publish/log controls remain demand in their own right.  An
    agent observation additionally requires flow publication so the
    environment can deliver that topic.

    Args:
        config: Composed vision-node configuration containing its publish and
            logging controls.
        flow_required: Whether an active agent observes the flow topic.

    Returns:
        The resolved vision configuration and whether any image, flow, or
        seeding-density stream requires the vision process.
    """
    # Importing a flowgames.vision submodule executes flowgames.vision's
    # launcher-exporting package initializer. Keep that heavyweight import
    # out of experiment config module initialization.
    from flowgames.vision.utils import (  # noqa: PLC0415
        resolve_stream_controls,
    )

    resolved = deep_merge({}, config)
    if flow_required:
        publish = dict(resolved.get("publish", {}))
        publish["flow"] = True
        resolved["publish"] = publish
    _, _, _, active = resolve_stream_controls(resolved)
    return resolved, any(active.values())
