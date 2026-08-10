"""Compose the viewer demos' vision-node config from the shared files.

``shared/configs/vision.yaml`` names the camera and estimator files; this
module inlines them, writes the demos' bus topics, and applies the caller's
edits. No backend selection happens here: the camera factory picks the
hardware or simulated backend when the component loads, and the node's
published shapes follow what the selected camera and the configured estimator
deliver.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from experiments.shared.composition import deep_merge, load_shared_config

# Topics the vision node publishes (tapped by the viewer); bus wiring is the
# demo's, so it is written here rather than in the component files.
IMAGES_TOPIC = "/vision/images"
FLOW_TOPIC = "/vision/flow"

VisionMode = Literal["images", "flow", "images_flow"]


def load_vision_config(
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The vision-node config, composed and ready for the launcher.

    Args:
        overrides: Optional config edits, deep-merged over the composed
            config (e.g. a rate, a shape inside ``camera_config.sim_config``,
            an estimator resize target).

    Returns:
        The vision-node config dict.
    """
    node = load_shared_config("vision")
    camera_file = str(node.pop("camera"))
    estimator_file = str(node.pop("flow_estimator"))
    node["camera_config"] = load_shared_config(
        camera_file.removesuffix(".yaml")
    )["camera_config"]
    node["ff_estimator_config"] = load_shared_config(
        estimator_file.removesuffix(".yaml")
    )
    node["image_topic"] = IMAGES_TOPIC
    node["flow_topic"] = FLOW_TOPIC
    # GPU preallocation is a run-level concern (FLOWGAMES_VISION_*); the
    # default preallocates a small bounded fraction (see the benchmark).
    node["preallocate"] = (
        os.environ.get("FLOWGAMES_VISION_PREALLOCATE", "true").lower() == "true"
    )
    node["preallocate_fraction"] = float(
        os.environ.get("FLOWGAMES_VISION_PREALLOCATE_FRACTION", "0.1")
    )
    if overrides:
        node = deep_merge(node, overrides)
    return node


def apply_vision_mode(config: dict[str, Any], mode: VisionMode) -> None:
    """Write the publish flags one mode name stands for.

    Args:
        config: The composed vision-node config, edited in place.
        mode: Which vision products the run publishes.

    Raises:
        ValueError: If ``mode`` is not one of the three published modes.
    """
    if mode not in ("images", "flow", "images_flow"):
        raise ValueError(f"Unsupported vision_mode: {mode!r}")
    config["publish"] = {
        **dict(config.get("publish", {})),
        "image": mode in ("images", "images_flow"),
        "flow": mode in ("flow", "images_flow"),
    }


def apply_ground_truth_flow(config: dict[str, Any]) -> None:
    """Serve the simulated camera's known flow instead of estimating.

    A zero-latency stand-in, so a rate-stress run measures the pipeline
    rather than estimation compute. The publisher rejects it at load when
    the selected camera knows no flow (hardware).

    Args:
        config: The composed vision-node config, edited in place.
    """
    config["ff_estimator_config"] = {"estimator": "ground_truth"}


def apply_log_full_s(config: dict[str, Any], period_s: float) -> None:
    """Arm the full-payload capture for every published vision stream.

    Args:
        config: The composed vision-node config, edited in place.
        period_s: Seconds between captures of the PIV pair and the flow
            estimate; the raw tensors go out as goggles image and
            vector-field events.
    """
    publish = dict(config.get("publish", {}))
    config["log_full_s"] = {
        "image": period_s if publish.get("image") else None,
        "flow": period_s if publish.get("flow") else None,
    }
