"""Collect labeled PIV frames, acquisition timestamps, and motor feedback."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import signal
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import goggles as gg
import jax.numpy as jnp
import numpy as np

from experiments.shared import composition
from experiments.shared.motor_layout import build_motor_layout

from ._storage import RecordingWriter

if TYPE_CHECKING:
    from flowgames.actuation.myactuator.config import ActuatorConfigMyActuator

CONFIG = Path(__file__).with_name("configs") / "collection.yaml"
FIELDS = ["frame1", "frame2", "label", "split"]
MOTOR_LAYOUT = build_motor_layout(
    cylinder_ids=[3, 4, 5],
    cylinder_max_rpm=150,
    prop_ids=[8, 20],
    prop_speeds_rpm=[-200, 200],
)


def read_config(path: Path = CONFIG) -> dict[str, Any]:
    """Read and validate a collection protocol."""
    config = dict(gg.load_configuration(str(path)))
    if config["frame_count"] < 8 or config["frame_rate"] <= 0:
        raise ValueError(
            "At least eight frames and a positive frame rate are required."
        )
    if config["propeller_rpm"] != [-200, 200]:
        raise ValueError("Published propeller commands are [-200,200] RPM.")
    _validate_camera_timing(config)
    return config


def write_json(path: Path, value: dict) -> None:
    """Check metadata before writing it as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dumps(value, allow_nan=False)
    gg.PrettyConfig(value).to_json(str(path))


def motor_command(setting: dict, config: dict) -> list[float]:
    """Map paper cylinder RPMs to the configured CAN order."""
    mapping = dict(
        zip(
            config["paper_cylinder_motor_ids"],
            setting["paper_rpm"],
            strict=True,
        )
    )
    if (
        set(mapping) != {3, 4, 5}
        or list(config["motor_ids"]) != MOTOR_LAYOUT.motor_ids
    ):
        raise ValueError(
            "Expected cylinder motor order [3,4,5] and propellers [8,20]."
        )
    values = [float(mapping[mid]) for mid in config["motor_ids"][:3]]
    if (
        not np.isfinite(values).all()
        or max(map(abs, values)) > config["cylinder_max_rpm"]
    ):
        raise ValueError("Cylinder command exceeds configured limits.")
    return values + list(config["propeller_rpm"])


def plan(config: dict, *, test: bool = False) -> list[dict]:
    """Separate recordings by split; test collection is a later invocation."""
    splits = (
        [("test", config["test_repeats"])]
        if test
        else [
            ("train", config["train_repeats"]),
            ("val", config["validation_repeats"]),
        ]
    )
    records = []
    for split, repeats in splits:
        for repeat in range(1, repeats + 1):
            settings = (
                config["settings"]
                if repeat % 2
                else list(reversed(config["settings"]))
            )
            for setting in settings:
                records.append(
                    dict(
                        record_id=f"dis_{split}{repeat:02d}_{setting['name']}",
                        split=split,
                        label=setting["label"],
                        command_rpm=motor_command(setting, config),
                    )
                )
    return records


def validate_image_shape(shape: tuple[int, ...]) -> None:
    """Require an unresized grayscale crop of at least 768x720 pixels."""
    if len(shape) != 2 or shape[0] < 720 or shape[1] < 768:
        raise ValueError(
            f"Rectified images must be at least 768x720 (width x height); "
            f"received shape {shape}."
        )


def rectified_shape(camera: dict) -> tuple[int, int]:
    """Use the calibrated output size, falling back to its sensor ROI."""
    try:
        shape = (
            int(camera.get("rectified_height") or camera["image_height"]),
            int(camera.get("rectified_width") or camera["image_width"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Camera calibration must provide image dimensions."
        ) from error
    validate_image_shape(shape)
    return shape


def preprocess_pair_image(image: np.ndarray) -> np.ndarray:
    """Use the deployed router's preprocessing on an already rectified image."""
    # Loading transforms also loads the estimator registry.
    from flowgym.common.preprocess import (  # noqa: PLC0415
        build_preprocessing_steps,
    )

    # art_of_piv imports the recording schema and validation from this module.
    from experiments.flow_tracking.art_of_piv import (  # noqa: PLC0415
        router_config,
    )

    validate_image_shape(image.shape)
    result = jnp.asarray(image, dtype=jnp.float32)[None]
    for transform in build_preprocessing_steps(
        router_config()["config"]["preprocess"]
    ):
        result = transform(result)
    return np.asarray(result[0])


@lru_cache(maxsize=2)
def _phase_estimator(shape: tuple[int, int]):
    # Planning and raw capture do not need the estimator registry.
    from flowgames.vision.estimators import make_pair_estimator  # noqa: PLC0415

    return make_pair_estimator(
        {
            "estimator": "dis_jax",
            "estimate_type": "flow",
            "config": {
                "preset": 2,
                "jit": True,
                "preprocess": [],
                "use_temporal_propagation": False,
                "sequential_batch": True,
            },
        },
        shape,
    )


def _phase_sample(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    flow = np.asarray(_phase_estimator(a.shape)(jnp.asarray(a), jnp.asarray(b)))
    mask = cv2.GaussianBlur((a + b) / 2, (0, 0), 5) > 12
    mask[:24] = mask[-24:] = False
    mask[:, :24] = mask[:, -24:] = False
    y, x = np.mgrid[: a.shape[0], : a.shape[1]].astype(np.float32)
    qx, qy = x + flow[..., 0], y + flow[..., 1]
    mask &= (
        (qx >= 8) & (qx < a.shape[1] - 8) & (qy >= 8) & (qy < a.shape[0] - 8)
    )
    if mask.sum() < 100:
        raise ValueError(
            "Insufficient particle support for illumination phase."
        )
    warped = cv2.remap(b, qx, qy, cv2.INTER_LINEAR)
    aa, bb = a[mask], warped[mask]
    aa, bb = aa - aa.mean(), bb - bb.mean()
    ncc = float(
        np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12)
    )
    motion = float(np.median(np.linalg.norm(flow[mask], axis=-1)))
    return ncc, motion


def short_pair_indices(
    frames: np.ndarray, blocks: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Infer short-pulse parity from motion and image warping."""
    if (
        len(frames) < 7
        or len(blocks) != len(frames)
        or not np.all(np.diff(blocks) == 1)
    ):
        raise ValueError(
            "Pairing requires at least seven consecutive camera blocks."
        )
    images = [preprocess_pair_image(frame) for frame in frames[:7]]
    samples: dict[int, list] = {0: [], 1: []}
    for index in range(6):
        samples[int(blocks[index] % 2)].append(
            _phase_sample(*images[index : index + 2])
        )
    stats = {key: np.mean(value, axis=0) for key, value in samples.items()}
    phase = max(stats, key=lambda key: stats[key][0])
    other = 1 - phase
    if (
        stats[phase][0] < stats[other][0] + 0.03
        or stats[phase][1] > stats[other][1]
    ):
        raise ValueError(f"Ambiguous illumination phase: {stats}")
    return np.flatnonzero(blocks[:-1] % 2 == phase), dict(
        short_start_block_parity=phase,
        phase_stats={
            str(k): dict(ncc=float(v[0]), median_displacement=float(v[1]))
            for k, v in stats.items()
        },
    )


def _validate_camera_timing(config: dict, camera: dict | None = None) -> None:
    """Validate the camera's configured trigger timing."""
    for settings in (config["camera"], camera or config["camera"]):
        if (
            config["frame_rate"] != 60
            or settings["frame_rate"] != 60
            or settings["laser_freq"] != 60
            or settings["laser_interf"] != 2500
            or settings["triggered_mode"] is not True
        ):
            raise ValueError(
                "Published camera timing requires 60 Hz and 2500 us pulses."
            )


def _validate_timestamps(data: Any, config: dict) -> float:
    """Check sensor cadence separately from host delivery and clock drift."""
    stamps = np.asarray(data["timestamps_ns"])
    hosts = np.asarray(data["frame_host_unix"], dtype=float)
    count = config["frame_count"]
    if stamps.shape != (count,) or hosts.shape != (count,):
        raise ValueError("Camera and host timestamps must cover every frame.")
    if not np.isfinite(stamps).all() or not np.isfinite(hosts).all():
        raise ValueError("Frame timestamps must be finite.")
    intervals = np.diff(stamps).astype(float) / 1e9
    period = 1 / config["frame_rate"]
    tolerance = config["frame_interval_tolerance_fraction"]
    if not 0 < tolerance < 1:
        raise ValueError(
            "Frame interval tolerance must be between zero and one."
        )
    if np.any(np.abs(intervals - period) > period * tolerance):
        raise ValueError(
            "Irregular camera cadence or unexpected timestamp gap."
        )
    host_limit = config["host_timestamp_tolerance_seconds"]
    host_intervals = np.diff(hosts)
    if not np.isfinite(host_limit) or host_limit <= 0:
        raise ValueError(
            "Host timestamp tolerance must be positive and finite."
        )
    if np.any(host_intervals <= 0) or np.any(host_intervals > host_limit):
        raise ValueError(
            "Nonmonotonic host timestamps or excessive delivery gap."
        )
    camera_elapsed = (stamps - stamps[0]).astype(float) / 1e9
    if np.any(np.abs((hosts - hosts[0]) - camera_elapsed) > host_limit):
        raise ValueError("Host and camera elapsed times disagree.")
    return float(camera_elapsed[-1])


def _validate_feedback_times(
    samples: list[dict], hosts: np.ndarray, config: dict
) -> None:
    """Require ordered fresh samples spanning the complete recording."""
    if len(samples) < 2:
        raise ValueError(
            "Insufficient feedback coverage: at least two samples required."
        )
    stamps = np.array(
        [
            s.get("host_unix", s.get("updated_unix", float("nan")))
            for s in samples
        ],
        dtype=float,
    )
    limit = config["feedback_max_gap_seconds"]
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Feedback gap tolerance must be positive and finite.")
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError("Missing, nonfinite or unordered feedback timestamps.")
    if np.any(np.diff(stamps) > limit):
        raise ValueError("Feedback has an excessive timestamp gap.")
    if abs(stamps[0] - hosts[0]) > limit or abs(stamps[-1] - hosts[-1]) > limit:
        raise ValueError("Stale feedback or insufficient recording coverage.")


def _validate_motor_samples(data: Any, record: dict, config: dict) -> None:
    """Require constant labelled commands and feedback within tolerance."""
    count = config["frame_count"]
    setting = next(
        (s for s in config["settings"] if s["label"] == record["label"]), None
    )
    if setting is None or record["command_rpm"] != motor_command(
        setting, config
    ):
        raise ValueError("Recording label and motor command disagree.")
    if record["split"] not in ("train", "val", "test"):
        raise ValueError("Recording needs an explicit split.")
    command = np.asarray(record["command_rpm"])
    for key, value in (
        ("motor_ids", config["motor_ids"]),
        ("command_rpm", command),
        ("frame_command_rpm", np.tile(command, (count, 1))),
    ):
        if not np.array_equal(data[key], value):
            raise ValueError(f"Unexpected {key}.")
    feedback = json.loads(str(data["feedback_samples_json"]))
    if not feedback:
        raise ValueError("Missing motor feedback.")
    _validate_feedback_times(
        feedback, np.asarray(data["frame_host_unix"]), config
    )
    for sample in feedback:
        measured = np.array(
            [sample["measured_rpm"][str(mid)] for mid in config["motor_ids"]]
        )
        actual = [
            sample["command_rpm"][str(mid)] for mid in config["motor_ids"]
        ]
        if (
            actual != list(command)
            or not np.isfinite(measured).all()
            or np.max(np.abs(measured - command))
            > config["feedback_tolerance_rpm"]
        ):
            raise ValueError(
                "Motor command or measured feedback differs from the protocol."
            )


def _validate_pairing(
    frames: np.ndarray,
    blocks: np.ndarray,
    homography: np.ndarray | None,
    output_shape: tuple[int, int],
) -> tuple[np.ndarray, list[dict]]:
    # The vision package loads the estimator registry.
    from flowgames.vision.utils import rectify_image  # noqa: PLC0415

    count = len(frames)
    phases = []
    starts = np.linspace(0, count - 8, 5, dtype=int)
    for start in np.unique(starts):
        window = frames[start : start + 8]
        if homography is not None:
            window = np.stack(
                [
                    rectify_image(frame, homography, output_shape[::-1])
                    for frame in window
                ]
            )
        _, phase = short_pair_indices(window, blocks[start : start + 8])
        phases.append(dict(start=int(start), **phase))
    parities = {p["short_start_block_parity"] for p in phases}
    if len(parities) != 1:
        raise ValueError("Illumination phase changed within recording.")
    indices = np.flatnonzero(blocks[:-1] % 2 == parities.pop())
    if count % 2 and len(indices) != count // 2:
        raise ValueError(
            f"Expected {count // 2} complete pairs from {count} frames; "
            f"found {len(indices)}."
        )
    return indices, phases


def validate_record(
    data: Any,
    record: dict,
    config: dict,
    homography: np.ndarray | None = None,
    *,
    camera_config: dict | None = None,
) -> dict:
    """Reject dropped frames, phase changes and incorrect commands."""
    _validate_camera_timing(config, camera_config)
    frames, blocks = data["frames"], data["block_ids"]
    count = config["frame_count"]
    if frames.dtype != np.uint8 or frames.ndim != 3 or len(frames) != count:
        raise ValueError(
            f"Unexpected sensor frames: {frames.shape}, {frames.dtype}"
        )
    if camera_config is not None:
        expected = (camera_config["image_height"], camera_config["image_width"])
        if frames.shape[1:] != expected:
            raise ValueError("Sensor frames differ from calibrated dimensions.")
        output_shape = rectified_shape(camera_config)
    else:
        output_shape = frames.shape[1:]
        validate_image_shape(output_shape)
    if blocks.shape != (count,) or not np.all(np.diff(blocks) == 1):
        raise ValueError("Dropped camera blocks or incorrect metadata length.")
    duration = _validate_timestamps(data, config)
    _validate_motor_samples(data, record, config)
    indices, phases = _validate_pairing(
        frames, blocks, homography, output_shape
    )
    return dict(
        pair_indices=indices.tolist(),
        pair_count=len(indices),
        phase_checks=phases,
        duration_seconds=duration,
        configured_pulse_interval_us=config["camera"]["laser_interf"],
        pulse_timing_evidence=(
            "Configured separation; phase inferred from images, "
            "not frame timestamps"
        ),
    )


@contextmanager
def load_capture(archive: Path):
    """Read a completed capture directory or a legacy NPZ recording."""
    if archive.is_dir():
        metadata = json.loads((archive / "artifacts/capture.json").read_text())
        yield {
            key: np.load(archive / path, allow_pickle=False)
            for key, path in metadata["fields"].items()
        }
    else:
        with np.load(archive, allow_pickle=False) as data:
            yield data


def export_record(
    archive: Path, camera_config: dict, record: dict, config: dict, output: Path
) -> dict:
    """Keep sensor and rectified PNGs; pair only rectified frames."""
    # The vision package loads the estimator registry.
    from flowgames.vision.utils import rectify_image  # noqa: PLC0415

    if Path(record["record_id"]).name != record["record_id"]:
        raise ValueError("Recording ID must be a single directory name.")
    folder = output / "recordings" / record["record_id"]
    if folder.exists():
        raise FileExistsError(folder)
    homography = np.asarray(camera_config.get("homography"), dtype=float)
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("A finite calibrated homography is required.")
    output_shape = rectified_shape(camera_config)
    with load_capture(archive) as data:
        audit = validate_record(
            data, record, config, homography, camera_config=camera_config
        )
        metadata = []
        with RecordingWriter(folder) as writer:
            for index, raw in enumerate(data["frames"]):
                corrected = rectify_image(raw, homography, output_shape[::-1])
                frame_metadata = dict(
                    index=index,
                    block_id=int(data["block_ids"][index]),
                    camera_timestamp_ns=int(data["timestamps_ns"][index]),
                    host_unix=float(data["frame_host_unix"][index]),
                )
                hashes = {}
                for name, image in (("sensor_raw", raw), ("frames", corrected)):
                    writer.write(
                        "image",
                        f"{name}/frame{index:06d}",
                        image,
                        **frame_metadata,
                    )
                    hashes[name] = hashlib.sha256(image.tobytes()).hexdigest()
                metadata.append(dict(**frame_metadata, hashes=hashes))
            result = dict(
                **record,
                **audit,
                camera_config=camera_config,
                frames=metadata,
                frame_directory="images/frames",
                archive=str(archive.resolve()),
                protocol=config,
            )
            writer.write("artifact", "recording", result)
    return result


def write_manifest(output: Path) -> Path:
    """Write relative pairs from completed recording exports."""
    paths = [
        *output.glob("recordings/*/recording.json"),
        *output.glob("recordings/*/artifacts/recording.json"),
    ]
    records = [json.loads(path.read_text()) for path in sorted(paths)]
    temporary = output / "pairs.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            for index in record["pair_indices"]:
                frames = record.get("frame_directory", "frames")
                prefix = f"recordings/{record['record_id']}/{frames}"
                writer.writerow(
                    dict(
                        frame1=f"{prefix}/frame{index:06d}.png",
                        frame2=f"{prefix}/frame{index + 1:06d}.png",
                        label=record["label"],
                        split=record["split"],
                    )
                )
    path = output / "pairs.csv"
    temporary.replace(path)
    return path


def _stop_cylinders(motors: Any, config: dict) -> None:
    """Zero cylinders while retaining the two circulation setpoints."""
    motors.apply(
        dict(zip(config["motor_ids"], MOTOR_LAYOUT.reset_baseline, strict=True))
    )


def _sample_feedback(motors: Any, command: list, config: dict) -> dict:
    """Require fresh RPM feedback within the command tolerance."""
    measured = np.asarray(motors._get_feedback())
    if (
        measured.shape != (5,)
        or not np.isfinite(measured).all()
        or np.max(np.abs(measured - command)) > config["feedback_tolerance_rpm"]
    ):
        raise RuntimeError("Motor feedback differs from recording commands.")
    return dict(
        host_unix=time.time(),
        command_rpm=dict(zip(config["motor_ids"], command, strict=True)),
        measured_rpm=dict(
            zip(config["motor_ids"], measured.tolist(), strict=True)
        ),
    )


def _close_devices(motors: Any, camera: Any, config: dict) -> None:
    """Stop and release motors before possibly blocking laser cleanup."""
    try:
        if motors is not None:
            try:
                _stop_cylinders(motors, config)
            finally:
                motors.close()
    finally:
        if camera is not None:
            camera.close()


def _capture_record(
    camera, motors, record: dict, config: dict, output: Path
) -> Path:
    """Read raw SDK results because grab_image omits acquisition metadata."""
    # Planning and archive export do not load the native Basler SDK.
    from pypylon import pylon  # noqa: PLC0415

    try:
        command = record["command_rpm"]
        motors.apply(
            dict(
                zip(
                    config["motor_ids"],
                    np.asarray(command) / MOTOR_LAYOUT.max_actuation_speed,
                    strict=True,
                )
            )
        )
        deadline = time.monotonic() + config["settle_seconds"]
        while time.monotonic() < deadline:
            result = camera.camera.RetrieveResult(
                3000, pylon.TimeoutHandling_ThrowException
            )
            result.Release()
        frames, stamps, blocks, hosts, feedback = [], [], [], [], []
        next_feedback = 0.0
        for index in range(config["frame_count"]):
            if (
                index == config["frame_count"] - 1
                or time.monotonic() >= next_feedback
            ):
                feedback.append(_sample_feedback(motors, command, config))
                next_feedback = (
                    time.monotonic() + config["feedback_period_seconds"]
                )
            result = camera.camera.RetrieveResult(
                3000, pylon.TimeoutHandling_ThrowException
            )
            try:
                if not result.GrabSucceeded():
                    raise RuntimeError(result.ErrorDescription)
                frames.append(np.array(result.Array, copy=True))
                stamps.append(int(result.TimeStamp))
                blocks.append(int(result.BlockID))
                hosts.append(time.time())
            finally:
                result.Release()
    finally:
        _stop_cylinders(motors, config)
    archive = output / "captures" / record["record_id"]
    if archive.exists():
        raise FileExistsError(archive)
    values = dict(
        frames=np.stack(frames),
        timestamps_ns=np.asarray(stamps),
        block_ids=np.asarray(blocks),
        frame_host_unix=np.asarray(hosts),
        motor_ids=config["motor_ids"],
        command_rpm=command,
        frame_command_rpm=np.tile(command, (len(frames), 1)),
        feedback_samples_json=json.dumps(feedback),
    )
    with RecordingWriter(archive) as writer:
        fields = {
            key: str(
                writer.write(
                    "vector_field", key, np.asarray(value)
                ).relative_to(archive)
            )
            for key, value in values.items()
        }
        writer.write("artifact", "capture", dict(record=record, fields=fields))
    return archive


def acquire(config: dict, output: Path, *, test: bool = False) -> None:
    """Own camera and motors for a bounded collection; always close both."""
    if output.exists():
        raise FileExistsError("Acquisition requires a new session directory.")
    _validate_camera_timing(config)
    # Importing the actuator factory also probes for Kvaser CAN bindings.
    from flowgames.actuation.factory import (  # noqa: PLC0415
        get_actuator_config_from_dict,
    )

    # The motor driver imports the CAN bindings used to open its channel.
    from flowgames.actuation.myactuator.hw.actuator import (  # noqa: PLC0415
        ActuatorMyActuator,
    )

    # The vision package loads the estimator registry.
    from flowgames.vision.camera import TriggeredCameraConfig  # noqa: PLC0415

    # The camera driver loads the native Basler SDK on import.
    from flowgames.vision.optolution.hw.camera import (  # noqa: PLC0415
        OptolutionCamera,
    )

    motor_values = composition.load_shared_config("myactuator")
    if motor_values.get("actuation_mode") != "speed":
        raise ValueError("Collection requires speed actuation mode.")
    if motor_values.get("actuator_model") != "MyActuator":
        raise ValueError("Collection requires the MyActuator model.")
    camera_values = composition.load_shared_config("camera_optolution")[
        "camera_config"
    ]
    geometry = {
        key: camera_values.get(key)
        for key in (
            "image_width",
            "image_height",
            "rectified_width",
            "rectified_height",
            "homography",
            "offset_x",
            "offset_y",
        )
    }
    camera_values.update(config["camera"])
    camera_values.update(geometry)
    rectified_shape(camera_values)
    homography = np.asarray(camera_values.get("homography"), dtype=float)
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("Configure a finite calibrated homography first.")
    records = plan(config, test=test)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "collection_plan.json",
        dict(records=records, protocol=config, started_unix=time.time()),
    )
    write_json(output / "camera_config.json", camera_values)
    camera = motors = None

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("Collection interrupted.")

    previous_signal = signal.signal(signal.SIGTERM, interrupted)
    try:
        motor_values.update(
            motor_ids=config["motor_ids"],
            max_actuation_speed=MOTOR_LAYOUT.max_actuation_speed,
            feedback_motor_ids=config["motor_ids"],
        )
        settings = cast(
            "ActuatorConfigMyActuator",
            get_actuator_config_from_dict(motor_values),
        )
        motors = ActuatorMyActuator(settings)
        camera = OptolutionCamera(TriggeredCameraConfig(**camera_values))
        camera.start()
        for record in records:
            archive = _capture_record(camera, motors, record, config, output)
            export_record(archive, camera_values, record, config, output)
            write_manifest(output)
    finally:
        try:
            _close_devices(motors, camera, config)
        finally:
            signal.signal(signal.SIGTERM, previous_signal)


def main() -> None:
    """Inspect a plan, acquire a session, or export one archived recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "acquire", "export"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--camera-config", type=Path)
    parser.add_argument(
        "--record",
        type=Path,
        help="JSON record with ID, split, label, command_rpm",
    )
    args = parser.parse_args()
    config = read_config(args.config)
    if args.command == "plan":
        print(json.dumps(plan(config, test=args.test), indent=2))
    elif args.output is None:
        parser.error("--output is required")
    elif args.command == "acquire":
        acquire(config, args.output, test=args.test)
    else:
        if not all((args.archive, args.camera_config, args.record)):
            parser.error(
                "export requires --archive, --camera-config and --record"
            )
        export_record(
            args.archive,
            json.loads(args.camera_config.read_text()),
            json.loads(args.record.read_text()),
            config,
            args.output,
        )
        write_manifest(args.output)


if __name__ == "__main__":
    main()
