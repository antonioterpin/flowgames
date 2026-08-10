"""Shared camera + laser vision config for the viewer demos.

The PIV camera, flow estimator, and laser are setup-independent, so both
``setup_v0`` and ``setup_v1`` build their vision node from this one place.
``shared/configs/vision.yaml`` names the camera and the estimator files; this
module composes them and branches on ``FLOWGAMES_SIM`` (via
``RUN_ON_HARDWARE``) to pick the camera backend.

One ``(height, width)`` shape sizes the whole pipeline: the camera acquires at
it, the flow estimator preprocesses to it, and the node publishes image pairs
at it. Without an override each stage runs at the shape the camera delivers.
"""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import Any, Literal

import goggles as gg

from flowgames.settings import RUN_ON_HARDWARE
from flowgames.vision.camera import CameraConfig, TriggeredCameraConfig

# Topics the vision node publishes (tapped by the viewer).
IMAGES_TOPIC = "/vision/images"
FLOW_TOPIC = "/vision/flow"

VisionMode = Literal["images", "flow", "images_flow"]

Shape = tuple[int, int]

_CFG_DIR = Path(__file__).resolve().parents[2] / "shared" / "configs"


def vision_config() -> dict[str, Any]:
    """The vision-node settings both setups share.

    Returns:
        The parsed ``shared/configs/vision.yaml``.
    """
    return dict(gg.load_configuration(str(_CFG_DIR / "vision.yaml")))


def camera_config() -> dict[str, Any]:
    """The camera model the vision node runs.

    Returns:
        The parsed camera file ``vision.yaml`` names.
    """
    return dict(
        gg.load_configuration(str(_CFG_DIR / vision_config()["camera"]))
    )


def _shape(value: Any) -> Shape:
    """Read a ``(height, width)`` pair out of a config value.

    Args:
        value: A two-element sequence of pixel counts.

    Returns:
        The shape as a tuple of ints.
    """
    height, width = value
    return int(height), int(width)


def _pregenerated_pairs(shape: Shape, camera: dict[str, Any]) -> int:
    """Pool size holding the pair memory of the configured shape.

    Args:
        shape: The shape the camera acquires at.
        camera: The camera config, which sizes the pool it configures.

    Returns:
        The number of pairs to pre-generate, never below one.
    """
    configured = int(camera["sim_config"]["pregenerate_pairs"])
    base_h, base_w = _shape(camera["sim_config"]["image_shape"])
    budget = configured * base_h * base_w
    return max(1, min(configured, budget // (shape[0] * shape[1])))


def _flow_estimator(image_shape: Shape, flow_shape: Shape) -> dict[str, Any]:
    """The configured estimator, sized for one pipeline shape.

    The estimator config carries what it is; the resize steps carry what it
    runs on, so they are prepended here from the run's shapes.

    Args:
        image_shape: Shape the estimator preprocesses frames to.
        flow_shape: Shape of the published flow field.

    Returns:
        The ``ff_estimator_config`` section of the vision-node config.
    """
    estimator = dict(
        gg.load_configuration(str(_CFG_DIR / vision_config()["flow_estimator"]))
    )
    config = deepcopy(dict(estimator["config"]))
    config["preprocess"] = [
        {
            "name": "resize_image",
            "target_height": image_shape[0],
            "target_width": image_shape[1],
        },
        *config.get("preprocess", []),
    ]
    config["postprocess"] = [
        {
            "name": "resize_flow",
            "target_height": flow_shape[0],
            "target_width": flow_shape[1],
        },
        *config.get("postprocess", []),
    ]
    return {**estimator, "config": config}


def _sim_camera_config(
    shape: Shape,
    camera: dict[str, Any],
    *,
    frame_rate: float,
    frame_jitter_s: float,
) -> dict[str, Any]:
    """The simulated camera acquiring ``shape`` pairs.

    The generator renders a particle field of ``position_bounds`` and reads an
    ``image_shape`` window out of it at ``img_offset``, so both follow the
    shape and the window stays centred.

    Args:
        shape: Acquisition shape.
        camera: The camera config the simulator renders for.
        frame_rate: Rate (Hz) the camera self-paces pair generation at.
        frame_jitter_s: Uniform +/- jitter (seconds) on the frame interval.

    Returns:
        The ``camera_config`` section for the simulated backend.
    """
    sim_config = deepcopy(dict(camera["sim_config"]))
    scene = int(sim_config.pop("scene_scale"))
    bounds = (scene * shape[0], scene * shape[1])
    sim_config.update(
        image_shape=[shape[0], shape[1]],
        position_bounds=[bounds[0], bounds[1]],
        img_offset=[
            (bounds[0] - shape[0]) // 2,
            (bounds[1] - shape[1]) // 2,
        ],
        pregenerate_pairs=_pregenerated_pairs(shape, camera),
        # Self-pace pair generation so the sim camera behaves like a real one
        # (sensor-paced pipeline, no CPU free-running).
        frame_rate=frame_rate,
        frame_jitter_s=frame_jitter_s,
    )
    # A synthetic sensor fires no laser, so it takes the camera's settings
    # without the ones the trigger owns. The triggered config declares which
    # those are.
    laser_keys = {field.name for field in fields(TriggeredCameraConfig)} - {
        field.name for field in fields(CameraConfig)
    }
    return {
        **{
            key: value
            for key, value in deepcopy(dict(camera["camera_config"])).items()
            if key not in laser_keys
        },
        "triggered_mode": False,
        "image_height": shape[0],
        "image_width": shape[1],
        "sim_config": sim_config,
    }


def build_vision_config(
    *,
    image_hz: float = 10.0,
    flow_hz: float = 10.0,
    image_shape: Shape | None = None,
    vision_mode: VisionMode = "images_flow",
    gpu: int = 0,
    sim_frame_rate: float | None = None,
    sim_frame_jitter_s: float = 0.0,
    ground_truth_flow: bool = False,
    log_full_s: float | None = None,
) -> dict[str, Any]:
    """Camera + flow-estimator config; sim uses a self-contained static flow.

    Args:
        image_hz: Publish rate for PIV image pairs (Hz).
        flow_hz: Publish rate for the estimated flow field (Hz).
        image_shape: ``(height, width)`` the vision pipeline runs at: the
            simulated camera acquires at it, the flow estimator preprocesses
            to it, and both published payloads carry it, so no stage rescales
            another's output. ``None`` takes the shapes from the shared vision
            config. Hardware acquires on its calibrated crop either way.
        vision_mode: Select image publication, flow publication, or both.
        gpu: GPU device used by the vision component.
        sim_frame_rate: Rate (Hz) at which the SIM camera self-paces pair
            generation -- like a real camera, so the pipeline is sensor-paced
            and the sim yields the CPU. Defaults to ``image_hz``. Ignored on hw.
        sim_frame_jitter_s: Uniform +/- jitter (seconds) added to the sim
            camera's frame interval. Ignored on hw.
        ground_truth_flow: Publish the sim camera's known flow directly
            (zero latency) instead of estimating it, so the flow rate is
            never bounded by estimation compute. Sim only.
        log_full_s: Optional period (seconds) for the camera node's
            full-payload capture of the PIV pair and the flow estimate
            (``log_full_s`` for both streams): the raw tensors go out as
            goggles image / vector-field events, so the run's local log
            stores them as files and W&B shows renderings. ``None`` or
            ``0`` disables the capture.

    Returns:
        The vision-node config dict (camera backend + flow estimator + laser).

    Raises:
        ValueError: If ``ground_truth_flow`` is requested on hardware, where
            no ground truth exists, or if ``vision_mode`` is not one of the
            three published modes.
    """
    if ground_truth_flow and RUN_ON_HARDWARE:
        raise ValueError(
            "ground_truth_flow is a sim-only option: hardware has no known "
            "flow to serve."
        )
    if vision_mode not in ("images", "flow", "images_flow"):
        raise ValueError(f"Unsupported vision_mode: {vision_mode!r}")
    node = vision_config()
    camera = camera_config()
    override = (
        image_shape
        if image_shape is not None
        else (
            _shape(node["image_shape"])
            if node["image_shape"] is not None
            else None
        )
    )
    # No override leaves every stage at the shape the camera delivers: the
    # calibrated crop on hardware, the simulator's own frame in simulation.
    delivered = _shape(
        camera["sim_config"]["image_shape"]
        if not RUN_ON_HARDWARE
        else (
            camera["camera_config"]["image_height"],
            camera["camera_config"]["image_width"],
        )
    )
    shape = override if override is not None else delivered
    flow_shape = (
        override if override is not None else _shape(node["flow_shape"])
    )
    publish_image = vision_mode in ("images", "images_flow")
    publish_flow = vision_mode in ("flow", "images_flow")

    # GPU preallocation is a run-level concern (FLOWGAMES_VISION_*); the
    # default preallocates a small bounded fraction (see the benchmark).
    _prealloc = (
        os.environ.get("FLOWGAMES_VISION_PREALLOCATE", "true").lower() == "true"
    )
    _frac = float(
        os.environ.get("FLOWGAMES_VISION_PREALLOCATE_FRACTION", "0.1")
    )
    config: dict[str, Any] = {
        "sampling_hz": {"image": image_hz, "flow": flow_hz},
        # Legacy camera-launcher key: this controls the published payload,
        # despite its historical display-oriented name.
        "image_display_shape": shape,
        "publish": {
            "image": publish_image,
            "flow": publish_flow,
            "seeding_density": False,
        },
        "log": {"image": False, "flow": False, "seeding_density": False},
        "image_topic": IMAGES_TOPIC,
        "flow_topic": FLOW_TOPIC,
        "flow_height": flow_shape[0],
        "flow_width": flow_shape[1],
        "ff_estimator_config": (
            {"estimator": "ground_truth"}
            if ground_truth_flow
            else _flow_estimator(shape, flow_shape)
        ),
        # Preallocate a bounded GPU fraction to avoid on-demand alloc stalls.
        "gpu": gpu,
        "preallocate": _prealloc,
        "preallocate_fraction": _frac,
    }
    if log_full_s:
        config["log_full_s"] = {
            "image": log_full_s if publish_image else None,
            "flow": log_full_s if publish_flow else None,
        }
    if RUN_ON_HARDWARE:
        hardware = dict(camera["camera_config"])
        config["image_height"] = int(hardware["image_height"])
        config["image_width"] = int(hardware["image_width"])
        config["camera_config"] = hardware
    else:
        config["image_height"] = shape[0]
        config["image_width"] = shape[1]
        config["camera_config"] = _sim_camera_config(
            shape,
            camera,
            frame_rate=(
                sim_frame_rate if sim_frame_rate is not None else image_hz
            ),
            frame_jitter_s=sim_frame_jitter_s,
        )
    return config
