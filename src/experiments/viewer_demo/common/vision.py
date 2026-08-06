"""Shared camera + laser vision config for the viewer demos.

The PIV camera, flow estimator, and laser are setup-independent, so both
``setup_v0`` and ``setup_v1`` build their vision node from this one place. The
config branches on ``FLOWGAMES_SIM`` (via ``RUN_ON_HARDWARE``) only where sim
and hardware genuinely differ -- the camera backend and the laser.
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

from flowgames.settings import RUN_ON_HARDWARE

# Topics the vision node publishes (tapped by the viewer).
IMAGES_TOPIC = "/vision/images"
FLOW_TOPIC = "/vision/flow"

# dis_jax optical-flow estimator (same in sim and hw); the image is resized to
# 256 then the flow to 64x64 (matching flow_width/flow_height below).
_FF_ESTIMATOR: dict[str, Any] = {
    "estimator": "dis_jax",
    "estimate_type": "flow",
    "config": {
        "jit": True,
        "preset": 1,
        "patch_size": 19,
        "patch_stride": 3,
        "grad_desc_iters": 16,
        "var_refine_iters": 0,
        "use_mean_normalization": False,
        "use_spatial_propagation": False,
        "use_temporal_propagation": False,
        "start_level": 1,
        "levels": 3,
        "level_steps": 1,
        "output_full_res": True,
        "preprocess": [
            {"name": "resize_image", "target_height": 256, "target_width": 256},
            {"name": "intensity_capping", "n": 1.1},
        ],
        "postprocess": [
            {"name": "resize_flow", "target_height": 64, "target_width": 64},
            {"name": "temporal_smoothing_ema", "alpha": 0.5},
        ],
    },
}


def build_vision_config(
    *,
    image_hz: float = 10.0,
    flow_hz: float = 10.0,
    image_display_shape: tuple[int, int] | None = None,
    sim_frame_rate: float | None = None,
    sim_frame_jitter_s: float = 0.0,
    ground_truth_flow: bool = False,
    log_full_s: float | None = None,
) -> dict[str, Any]:
    """Camera + flow-estimator config; sim uses a self-contained static flow.

    Args:
        image_hz: Publish rate for PIV image pairs (Hz).
        flow_hz: Publish rate for the estimated flow field (Hz).
        image_display_shape: Optional (H, W) to downsize the PUBLISHED image
            pair for display (the flow estimator still uses full resolution).
            ``None`` publishes at full resolution.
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
        On hardware it configures the Optolution camera and the laser; in
        simulation it configures a synthetic PIV camera seeded with a static
        vortex flow so the node runs standalone.

    Raises:
        ValueError: If ``ground_truth_flow`` is requested on hardware,
            where no ground truth exists.
    """
    if ground_truth_flow and RUN_ON_HARDWARE:
        raise ValueError(
            "ground_truth_flow is a sim-only option: hardware has no known "
            "flow to serve."
        )
    # Resolution + GPU preallocation are env-tunable (FLOWGAMES_VISION_*);
    # default preallocates a small bounded fraction (see the benchmark).
    sim_image = int(os.environ.get("FLOWGAMES_VISION_RESOLUTION", "256"))
    if ground_truth_flow:
        ff_estimator: dict[str, Any] = {"estimator": "ground_truth"}
    else:
        ff_estimator = deepcopy(_FF_ESTIMATOR)
        ff_estimator["config"]["preprocess"][0]["target_height"] = sim_image
        ff_estimator["config"]["preprocess"][0]["target_width"] = sim_image
    _prealloc = (
        os.environ.get("FLOWGAMES_VISION_PREALLOCATE", "true").lower() == "true"
    )
    _frac = float(
        os.environ.get("FLOWGAMES_VISION_PREALLOCATE_FRACTION", "0.1")
    )
    config: dict[str, Any] = {
        "sampling_hz": {"image": image_hz, "flow": flow_hz},
        "image_display_shape": image_display_shape,
        "publish": {"image": True, "flow": True, "seeding_density": False},
        "log": {"image": False, "flow": False, "seeding_density": False},
        "image_topic": IMAGES_TOPIC,
        "flow_topic": FLOW_TOPIC,
        # The estimator resizes flow to 64x64 (see _FF_ESTIMATOR postprocess).
        "flow_width": 64,
        "flow_height": 64,
        "ff_estimator_config": ff_estimator,
        # Preallocate a bounded GPU fraction to avoid on-demand alloc stalls.
        "gpu": 0,
        "preallocate": _prealloc,
        "preallocate_fraction": _frac,
    }
    if log_full_s:
        config["log_full_s"] = {"image": log_full_s, "flow": log_full_s}
    if RUN_ON_HARDWARE:
        config["image_width"] = 1156
        config["image_height"] = 904
        config["camera_config"] = {
            "camera_model": "optolution",
            "buffer_size": 100,
            "frame_rate": 60,
            "image_height": 904,
            "image_width": 1156,
            "offset_x": 172,
            "offset_y": 168,
            "pixel_format": "Mono8",
            "triggered_mode": True,
            # Laser illumination belongs to this triggered camera. The port
            # renumbers across replugs, so detect it at launch rather than trust
            # the fallback value.
            "detect_laser_port": True,
            "laser_port": "/dev/ttyUSB2",
            "laser_name": "LDPS_ETH1",
            "laser_baud_rate": 9600,
            "laser_freq": 60,
            "laser_ener_percent": 100,
            "laser_interf": 2500,
        }
    else:
        config["image_width"] = sim_image
        config["image_height"] = sim_image
        # Sim camera: a static vortex flow turned into PIV image pairs. The
        # initial_flow lets the node run standalone (grab_image never blocks).
        config["camera_config"] = {
            "camera_model": "optolution",
            "image_width": sim_image,
            "image_height": sim_image,
            "triggered_mode": False,
            "sim_config": {
                "image_shape": [sim_image, sim_image],
                "seeding_density_range": [0.02, 0.04],
                "diameter_ranges": [[2, 4]],
                "intensity_ranges": [[120, 255]],
                "initial_flow": {"kind": "vortex", "shift": 4.0},
                # Serve pairs from a pre-generated pool (no per-frame GPU
                # work); flow estimation stays live.
                "pregenerate_pairs": 64,
                # Self-pace pair generation so the sim camera behaves like a
                # real one (sensor-paced pipeline, no CPU free-running).
                "frame_rate": (
                    sim_frame_rate if sim_frame_rate is not None else image_hz
                ),
                "frame_jitter_s": sim_frame_jitter_s,
            },
        }
    return config
