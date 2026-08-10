"""Shared camera + laser vision config for the viewer demos.

The PIV camera, flow estimator, and laser are setup-independent, so both
``setup_v0`` and ``setup_v1`` build their vision node from this one place. The
config branches on ``FLOWGAMES_SIM`` (via ``RUN_ON_HARDWARE``) only where sim
and hardware genuinely differ -- the camera backend and the laser.

One square resolution sizes the whole pipeline: the simulated camera acquires
at it, the flow estimator preprocesses to it, and the node publishes image
pairs at it. Hardware acquires on its calibrated sensor crop instead, so there
the resolution starts at the estimator.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from flowgames.settings import RUN_ON_HARDWARE

# Topics the vision node publishes (tapped by the viewer).
IMAGES_TOPIC = "/vision/images"
FLOW_TOPIC = "/vision/flow"

VisionMode = Literal["images", "flow", "images_flow"]

# Pipeline resolution when the caller requests none. FLOWGAMES_VISION_RESOLUTION
# overrides it.
_DEFAULT_RESOLUTION = 256
# Published flow grid when the caller does not size the pipeline.
_DEFAULT_FLOW_SHAPE = (64, 64)
# The camera accepts its ROI width in 4-pixel steps (flowgames.vision.camera).
_RESOLUTION_STEP = 4
# Pairs the sim camera pre-generates at _DEFAULT_RESOLUTION; the pool holds
# float32 frames, so _pregenerated_pairs keeps its bytes fixed above that.
_PREGENERATED_PAIRS = 64
# The sim generator renders a particle field _SCENE_SCALE times as wide as the
# frame and reads the centered window out of it.
_SCENE_SCALE = 2

# The Optolution crop the setup is calibrated on: the offsets, the size, and
# the homography come out of one calibration, so they move together or not at
# all.
_HW_IMAGE_WIDTH = 1156
_HW_IMAGE_HEIGHT = 904

# dis_jax optical-flow algorithm (same in sim and hw); the resolution-dependent
# resize stages are built per run by _flow_estimator.
_DIS_CONFIG: dict[str, Any] = {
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
}
# The pyramid halves its input start_level + (levels - 1) * level_steps times
# and matches patch_size windows on every level, so below this the coarsest
# level is smaller than a patch and matches mostly zero padding.
_MIN_ESTIMATOR_INPUT = int(_DIS_CONFIG["patch_size"]) * 2 ** (
    int(_DIS_CONFIG["start_level"])
    + (int(_DIS_CONFIG["levels"]) - 1) * int(_DIS_CONFIG["level_steps"])
)


def _resolve_resolution(
    image_shape: int | None, *, estimates_flow: bool
) -> int:
    """The square resolution every sized stage of the pipeline runs at.

    Args:
        image_shape: Requested resolution, or ``None`` to read
            ``FLOWGAMES_VISION_RESOLUTION``.
        estimates_flow: Whether the run estimates flow, which bounds how small
            the resolution may be.

    Returns:
        The resolution in pixels.

    Raises:
        ValueError: If the resolution is not a positive multiple of the
            camera's ROI step, or is too small for the flow estimator.
    """
    resolution = (
        image_shape
        if image_shape is not None
        else int(
            os.environ.get("FLOWGAMES_VISION_RESOLUTION", _DEFAULT_RESOLUTION)
        )
    )
    if resolution <= 0 or resolution % _RESOLUTION_STEP:
        raise ValueError(
            f"Vision resolution must be a positive multiple of "
            f"{_RESOLUTION_STEP}, the camera's ROI step; got {resolution}."
        )
    if estimates_flow and resolution < _MIN_ESTIMATOR_INPUT:
        raise ValueError(
            f"Vision resolution {resolution} is below the "
            f"{_MIN_ESTIMATOR_INPUT} the flow estimator needs: its coarsest "
            f"pyramid level must still hold one "
            f"{_DIS_CONFIG['patch_size']}-pixel matching patch. Raise the "
            "resolution, or drop flow estimation (vision_mode=images, or "
            "ground_truth_flow in simulation)."
        )
    return resolution


def _pregenerated_pairs(resolution: int) -> int:
    """Pool size holding the pair memory of the default resolution.

    Args:
        resolution: Square acquisition resolution.

    Returns:
        The number of pairs to pre-generate, never below one.
    """
    budget = _PREGENERATED_PAIRS * _DEFAULT_RESOLUTION**2
    return max(1, min(_PREGENERATED_PAIRS, budget // resolution**2))


def _flow_estimator(
    resolution: int, flow_shape: tuple[int, int]
) -> dict[str, Any]:
    """The dis_jax estimator sized for one pipeline resolution.

    Args:
        resolution: Square resolution the estimator preprocesses frames to.
        flow_shape: ``(height, width)`` of the published flow field.

    Returns:
        The ``ff_estimator_config`` section of the vision-node config.
    """
    return {
        "estimator": "dis_jax",
        "estimate_type": "flow",
        "config": {
            **_DIS_CONFIG,
            "preprocess": [
                {
                    "name": "resize_image",
                    "target_height": resolution,
                    "target_width": resolution,
                },
                {"name": "intensity_capping", "n": 1.1},
            ],
            "postprocess": [
                {
                    "name": "resize_flow",
                    "target_height": flow_shape[0],
                    "target_width": flow_shape[1],
                },
                {"name": "temporal_smoothing_ema", "alpha": 0.5},
            ],
        },
    }


def _sim_camera_config(
    resolution: int, *, frame_rate: float, frame_jitter_s: float
) -> dict[str, Any]:
    """Synthetic PIV camera acquiring square pairs at ``resolution``.

    The generator renders a particle field of ``position_bounds`` and reads an
    ``image_shape`` window out of it at ``img_offset``, so both follow the
    resolution: the frame is the center of a scene ``_SCENE_SCALE`` times as
    wide, and its particle statistics do not move with the resolution.

    Args:
        resolution: Square acquisition resolution.
        frame_rate: Rate (Hz) the camera self-paces pair generation at.
        frame_jitter_s: Uniform +/- jitter (seconds) on the frame interval.

    Returns:
        The ``camera_config`` section for the simulated backend.
    """
    scene = _SCENE_SCALE * resolution
    return {
        "camera_model": "optolution",
        "image_width": resolution,
        "image_height": resolution,
        "triggered_mode": False,
        # A static vortex flow turned into PIV image pairs. The initial_flow
        # lets the node run standalone (grab_image never blocks).
        "sim_config": {
            "image_shape": [resolution, resolution],
            "position_bounds": [scene, scene],
            "img_offset": [resolution // 2, resolution // 2],
            "seeding_density_range": [0.005, 0.005],
            "diameter_ranges": [[2, 4]],
            "intensity_ranges": [[120, 255]],
            "initial_flow": {"kind": "vortex", "shift": 4.0},
            # Serve pairs from a pre-generated pool (no per-frame GPU work);
            # flow estimation stays live.
            "pregenerate_pairs": _pregenerated_pairs(resolution),
            # Self-pace pair generation so the sim camera behaves like a real
            # one (sensor-paced pipeline, no CPU free-running).
            "frame_rate": frame_rate,
            "frame_jitter_s": frame_jitter_s,
        },
    }


def _hardware_camera_config() -> dict[str, Any]:
    """The Optolution camera on its calibrated crop, with its laser.

    Returns:
        The ``camera_config`` section for the hardware backend.
    """
    return {
        "camera_model": "optolution",
        "buffer_size": 100,
        "frame_rate": 60,
        "image_height": _HW_IMAGE_HEIGHT,
        "image_width": _HW_IMAGE_WIDTH,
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


def build_vision_config(
    *,
    image_hz: float = 10.0,
    flow_hz: float = 10.0,
    image_shape: int | None = None,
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
        image_shape: Square resolution the vision pipeline runs at: the
            simulated camera acquires at it, the flow estimator preprocesses
            to it, and both published payloads carry it, so no stage rescales
            another's output. ``None`` takes the resolution from
            ``FLOWGAMES_VISION_RESOLUTION`` and keeps the shipped 64x64
            published flow grid. Hardware acquires on its calibrated sensor
            crop either way.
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
        On hardware it configures the Optolution camera and the laser; in
        simulation it configures a synthetic PIV camera seeded with a static
        vortex flow so the node runs standalone.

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
    publish_image = vision_mode in ("images", "images_flow")
    publish_flow = vision_mode in ("flow", "images_flow")
    estimates_flow = publish_flow and not ground_truth_flow
    resolution = _resolve_resolution(image_shape, estimates_flow=estimates_flow)
    flow_shape = (
        (resolution, resolution)
        if image_shape is not None
        else _DEFAULT_FLOW_SHAPE
    )

    # GPU preallocation is env-tunable (FLOWGAMES_VISION_*); the default
    # preallocates a small bounded fraction (see the benchmark).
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
        "image_display_shape": (resolution, resolution),
        "publish": {
            "image": publish_image,
            "flow": publish_flow,
            "seeding_density": False,
        },
        "log": {"image": False, "flow": False, "seeding_density": False},
        "image_topic": IMAGES_TOPIC,
        "flow_topic": FLOW_TOPIC,
        # Matches the estimator's final resize below.
        "flow_width": flow_shape[1],
        "flow_height": flow_shape[0],
        "ff_estimator_config": (
            {"estimator": "ground_truth"}
            if ground_truth_flow
            else _flow_estimator(resolution, flow_shape)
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
        config["image_width"] = _HW_IMAGE_WIDTH
        config["image_height"] = _HW_IMAGE_HEIGHT
        config["camera_config"] = _hardware_camera_config()
    else:
        config["image_width"] = resolution
        config["image_height"] = resolution
        config["camera_config"] = _sim_camera_config(
            resolution,
            frame_rate=(
                sim_frame_rate if sim_frame_rate is not None else image_hz
            ),
            frame_jitter_s=sim_frame_jitter_s,
        )
    return config
