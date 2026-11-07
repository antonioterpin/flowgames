"""Offline recording and selector reproduction contracts."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from experiments.flow_tracking import art_of_piv, collect


def manifest(tmp_path, rows):
    """Create distinct recording directories and a four-column manifest."""
    path = tmp_path / "pairs.csv"
    for row in rows:
        for key in ("frame1", "frame2"):
            frame = tmp_path / row[key]
            frame.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.zeros((720, 768), dtype=np.uint8)).save(frame)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=collect.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def row(recording, split="train", label=0):
    """Describe one recording pair."""
    return dict(
        frame1=f"{recording}/frames/0.png",
        frame2=f"{recording}/frames/1.png",
        label=label,
        split=split,
    )


def test_paper_numbering_and_split_plans():
    """Paper numbering changes presentation, never RPM signs."""
    config = collect.read_config()
    records = collect.plan(config)
    assert (
        len(records) == 8
    ), "Three training and one validation recording per class"
    assert records[0]["command_rpm"] == [
        -150,
        -150,
        150,
        -200,
        200,
    ], "Paper A maps without sign changes"
    assert records[1]["command_rpm"] == [
        150,
        -150,
        0,
        -200,
        200,
    ], "Paper B maps without sign changes"
    assert {r["split"] for r in collect.plan(config, test=True)} == {
        "test"
    }, "Later test collection is separate"


def test_manifest_is_portable_and_rejects_frame_reuse(tmp_path):
    """Moving a dataset preserves identity; reuse is rejected."""
    path = manifest(tmp_path, [row("a"), row("b", "val", 1)])
    _, summary = art_of_piv.audit_manifest(path)
    assert summary["counts"] == {
        "train": [1, 0],
        "val": [0, 1],
    }, "Counts retain ordered labels"
    relocated = tmp_path / "moved"
    relocated.mkdir()

    shutil.copytree(tmp_path / "a", relocated / "a")
    shutil.copytree(tmp_path / "b", relocated / "b")
    shutil.copyfile(path, relocated / "pairs.csv")
    assert (
        art_of_piv.audit_manifest(relocated / "pairs.csv")[1] == summary
    ), "Relative manifests survive relocation"
    manifest(tmp_path, [row("a"), row("a", "val")])
    with pytest.raises(ValueError, match="reused"):
        art_of_piv.audit_manifest(path)


def test_manifest_rejects_recording_split_leakage(tmp_path):
    """Distinct frames from one recording cannot cross splits."""
    first = row("a")
    second = dict(
        frame1="a/frames/2.png", frame2="a/frames/3.png", label=0, split="val"
    )
    path = manifest(tmp_path, [first, second])
    with pytest.raises(ValueError, match="crosses splits"):
        art_of_piv.audit_manifest(path)


def test_library_order_and_crop_are_verified():
    """Reject incompatible deployment preprocessing."""
    art_of_piv.verify_library()
    config = art_of_piv.router_config()
    config["config"]["preprocess"][0]["fraction_v"] = 0
    with pytest.raises(ValueError, match="crop origin"):
        art_of_piv.verify_library(config)


def test_checkpoint_selection_uses_validation_and_earliest_tie(tmp_path):
    """Test results never determine checkpoint selection."""
    for step, error in ((0, 0.5), (500, 0), (1000, 0)):
        path = tmp_path / str(step)
        path.mkdir()
        (path / "_CHECKPOINT_METADATA").write_text(
            json.dumps({"metrics": {"mean_error": error}})
        )
    assert (
        art_of_piv.select_checkpoint(tmp_path).name == "500"
    ), "Earliest best validation checkpoint wins"


def test_record_validation_rejects_dropped_frames_and_command_changes(
    monkeypatch,
):
    """Reject data that breaks pairing or constant actuation."""
    config = collect.read_config()
    config["frame_count"] = 8
    record = collect.plan(config)[0]
    command = record["command_rpm"]
    data: dict = dict(
        frames=np.zeros((8, 896, 1028), np.uint8),
        block_ids=np.arange(8),
        timestamps_ns=np.arange(8) * 16666667,
        frame_host_unix=np.arange(8) / 60,
        motor_ids=config["motor_ids"],
        command_rpm=command,
        frame_command_rpm=np.tile(command, (8, 1)),
        feedback_samples_json=json.dumps(
            [
                dict(
                    host_unix=stamp,
                    command_rpm=dict(
                        zip(map(str, config["motor_ids"]), command)
                    ),
                    measured_rpm=dict(
                        zip(map(str, config["motor_ids"]), command)
                    ),
                )
                for stamp in (0.0, 7 / 60)
            ]
        ),
    )
    monkeypatch.setattr(
        collect,
        "short_pair_indices",
        lambda *_: (np.array([0, 2, 4, 6]), {"short_start_block_parity": 0}),
    )
    assert (
        collect.validate_record(data, record, config)["pair_count"] == 4
    ), "Only same-cycle parity pairs are retained"
    data["frame_command_rpm"][3, 0] = 0
    with pytest.raises(ValueError, match="frame_command"):
        collect.validate_record(data, record, config)
    data["frame_command_rpm"] = np.tile(command, (8, 1))
    data["block_ids"][4] += 1
    with pytest.raises(ValueError, match="Dropped"):
        collect.validate_record(data, record, config)


def test_pairing_refuses_missing_blocks():
    """Dropped triggers cannot silently change illumination phase."""
    with pytest.raises(ValueError, match="consecutive"):
        collect.short_pair_indices(
            np.zeros((8, 2, 2)), np.array([0, 1, 2, 3, 5, 6, 7, 8])
        )


@pytest.mark.parametrize("first_block", [0, 1])
def test_phase_detection_pairs_correlated_short_exposures(
    monkeypatch, first_block
):
    """Recover short pairs for either starting block parity."""
    rng = np.random.default_rng(7)
    frames = []
    for _ in range(4):
        first = rng.uniform(20, 200, (96, 96)).astype(np.float32)
        frames.extend((first, np.roll(first, 1, axis=1)))
    monkeypatch.setattr(collect, "preprocess_pair_image", lambda image: image)
    indices, phase = collect.short_pair_indices(
        np.stack(frames[:7]), np.arange(first_block, first_block + 7)
    )
    np.testing.assert_array_equal(indices, [0, 2, 4])
    assert (
        phase["short_start_block_parity"] == first_block
    ), "Short-pulse phase follows camera block parity."


@pytest.mark.parametrize("builder_fails", [False, True])
def test_prepare_uses_builder_and_preprocesses_only_once(
    tmp_path, monkeypatch, builder_fails
):
    """Training uses the builder outputs without a second crop."""
    rows = [
        row(f"{split}{label}", split, label)
        for split in ("train", "val")
        for label in (0, 1)
    ]
    path = manifest(tmp_path, rows)
    source = tmp_path / "source"
    (source / "experiments/real_labels/datasets").mkdir(parents=True)
    (source / "uv.lock").write_text("fixture lock")
    for split in ("train", "val"):
        (source / f"experiments/real_labels/datasets/{split}.yaml").write_text(
            "{}"
        )
    calls = []
    monkeypatch.setattr(art_of_piv, "source_command", lambda *args: [])

    def builder(*args):
        calls.append(args)
        if builder_fails:
            raise art_of_piv.subprocess.CalledProcessError(1, args[2])

    monkeypatch.setattr(art_of_piv, "_run_source", builder)
    recipe = yaml.safe_load(art_of_piv.CONFIG.read_text())
    output = tmp_path / "prepared"
    if builder_fails:
        original = path.read_bytes()
        with pytest.raises(art_of_piv.subprocess.CalledProcessError):
            art_of_piv.prepare(path, output, source, recipe)
        assert len(calls) == 1, "No command follows builder failure"
        assert path.read_bytes() == original, "Source manifest is preserved"
        assert not (output / "dataset").exists(), "No dataset is fabricated"
        return
    art_of_piv.prepare(path, output, source, recipe)
    training = yaml.safe_load((output / "router.yaml").read_text())
    dataset = yaml.safe_load((output / "train.yaml").read_text())
    assert (
        training["config"]["preprocess"] == []
    ), "Builder already applies deployment preprocessing"
    assert (
        dataset["validation"]["num_batches"] == "all"
    ), "Every validation pair is scored"
    assert (
        calls[0][2][0] == "scripts/build_label_dataset.py"
    ), "Use the upstream dataset builder"
    assert (
        dataset["photometric_augmentation"]
        == recipe["photometric_augmentation"]
    ), "Paper augmentation is explicit"


def test_source_requires_clean_pinned_revision(tmp_path, monkeypatch):
    """Reject an unrecorded training implementation."""
    recipe = yaml.safe_load(art_of_piv.CONFIG.read_text())
    monkeypatch.setattr(
        art_of_piv.subprocess,
        "check_output",
        lambda args, **_: "wrong" if "rev-parse" in args else "",
    )
    with pytest.raises(ValueError, match="pinned revision"):
        art_of_piv.source_command(tmp_path, recipe, [])


def test_export_bundle_uses_relative_artifact_paths(tmp_path):
    """Exported checkpoints have no private-home dependencies."""
    checkpoint = tmp_path / "source-checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights").write_bytes(b"fixture")
    output = tmp_path / "deployment"
    art_of_piv.export_deployment(checkpoint, output)
    config = yaml.safe_load((output / "estimator.yaml").read_text())
    assert (
        config["load_from"] == "checkpoint"
    ), "Checkpoint belongs to movable bundle"
    assert (
        config["config"]["estimators_list_path"] == "library.yaml"
    ), "Library belongs to movable bundle"
    assert (
        output / "checkpoint/weights"
    ).read_bytes() == b"fixture", "Checkpoint is copied without modification"


def test_acquisition_failure_releases_both_devices(tmp_path, monkeypatch):
    """Failed recording closes both devices without hardware access."""
    from experiments.shared import composition  # noqa: PLC0415 - mock only
    from flowgames.actuation.myactuator.hw import (  # noqa: PLC0415 - mock only
        actuator,
    )
    from flowgames.vision.optolution.hw import (  # noqa: PLC0415 - mock only
        camera,
    )

    config = collect.read_config()
    camera_values = dict(
        config["camera"],
        image_height=896,
        image_width=1028,
        homography=np.eye(3).tolist(),
    )
    monkeypatch.setattr(
        composition,
        "load_shared_config",
        lambda name: (
            {"camera_config": camera_values}
            if name == "camera_optolution"
            else {"actuator_model": "MyActuator", "actuation_mode": "speed"}
        ),
    )
    closed = []

    class Motors:
        def __init__(self, _config):
            pass

        def apply(self, command):
            assert command == {
                3: 0,
                4: 0,
                5: 0,
                8: -1,
                20: 1,
            }, "Cleanup retains circulation"
            closed.append("stop")

        def close(self):
            closed.append("motors")

    class Camera:
        def __init__(self, _config):
            pass

        def start(self):
            pass

        def close(self):
            closed.append("camera")

    monkeypatch.setattr(actuator, "ActuatorMyActuator", Motors)
    monkeypatch.setattr(camera, "OptolutionCamera", Camera)

    def fail(*_args):
        raise RuntimeError("fixture acquisition failure")

    monkeypatch.setattr(collect, "_capture_record", fail)
    with pytest.raises(RuntimeError, match="fixture acquisition"):
        collect.acquire(config, tmp_path / "session")
    assert closed == [
        "stop",
        "motors",
        "camera",
    ], "Motors stop before camera cleanup"


def test_deployment_bundle_survives_relocation(tmp_path):
    """Resolve both local artifacts relative to a moved estimator YAML."""
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    (checkpoint / "fixture").write_bytes(b"weights")
    bundle = tmp_path / "bundle"
    art_of_piv.export_deployment(checkpoint, bundle)
    moved = tmp_path / "new-location"
    shutil.move(bundle, moved)
    config = art_of_piv.load_deployment(moved / "estimator.yaml")
    assert (
        Path(config["load_from"]) == moved / "checkpoint"
    ), "No original bundle path is retained"
    assert (
        Path(config["config"]["estimators_list_path"]) == moved / "library.yaml"
    ), "The relocated library is used"


def test_training_uses_upstream_entrypoint_without_custom_optimizer(
    tmp_path, monkeypatch
):
    """The train command only delegates to the pinned supervised trainer."""
    calls = []
    monkeypatch.setattr(art_of_piv, "audit_dataset", lambda _: {})
    monkeypatch.setattr(
        art_of_piv, "_run_source", lambda *args: calls.append(args)
    )
    art_of_piv.train(
        tmp_path,
        tmp_path / "source",
        yaml.safe_load(art_of_piv.CONFIG.read_text()),
    )
    assert calls[-1][2][:3] == [
        "src/main.py",
        "--mode",
        "train-supervised",
    ], "Optimization stays upstream"
    assert (
        "--out-dir" not in calls[-1][2]
    ), "Output is declared in the upstream model configuration"


def test_failed_camera_result_is_released(tmp_path):
    """A failed SDK grab cannot leak its acquisition buffer."""
    from types import SimpleNamespace  # noqa: PLC0415 - test fixture

    released = []
    result = SimpleNamespace(
        GrabSucceeded=lambda: False,
        ErrorDescription="fixture camera failure",
        Release=lambda: released.append(True),
    )
    camera = SimpleNamespace(
        camera=SimpleNamespace(RetrieveResult=lambda *_: result)
    )
    motors = SimpleNamespace(
        apply=lambda _: None,
        _get_feedback=lambda: collect.plan(collect.read_config())[0][
            "command_rpm"
        ],
    )
    config = collect.read_config()
    config.update(settle_seconds=0, frame_count=8)
    with pytest.raises(RuntimeError, match="fixture camera"):
        collect._capture_record(
            camera, motors, collect.plan(config)[0], config, tmp_path
        )
    assert released == [True], "Failed grabs release their SDK result"


@pytest.mark.parametrize("capture_format", ["npz", "directory"])
def test_export_preserves_pixels_and_only_pairs_rectified_frames(
    tmp_path, monkeypatch, capture_format
):
    """Raw pixels survive export and pairing never references sensor images."""
    import cv2  # noqa: PLC0415 - image fixture

    config = collect.read_config()
    config["frame_count"] = 8
    record = collect.plan(config)[0]
    command = record["command_rpm"]
    raw = np.zeros((8, 896, 1028), np.uint8)
    raw[:, 200:205, 300:305] = 123
    feedback = [
        dict(
            host_unix=stamp,
            command_rpm=dict(zip(map(str, config["motor_ids"]), command)),
            measured_rpm=dict(zip(map(str, config["motor_ids"]), command)),
        )
        for stamp in (0.0, 7 / 60)
    ]
    archive = tmp_path / "capture.npz"
    values: dict = dict(
        frames=raw,
        block_ids=np.arange(8),
        timestamps_ns=np.arange(8) * 16666667,
        frame_host_unix=np.arange(8) / 60,
        motor_ids=config["motor_ids"],
        command_rpm=command,
        frame_command_rpm=np.tile(command, (8, 1)),
        feedback_samples_json=json.dumps(feedback),
    )
    if capture_format == "npz":
        np.savez(archive, **values)
    else:
        archive = tmp_path / "capture"
        with collect.RecordingWriter(archive) as writer:
            fields = {
                key: str(
                    writer.write(
                        "vector_field", key, np.asarray(value)
                    ).relative_to(archive)
                )
                for key, value in values.items()
            }
            writer.write("artifact", "capture", dict(fields=fields))
    monkeypatch.setattr(
        collect,
        "short_pair_indices",
        lambda *_: (np.arange(0, 7, 2), dict(short_start_block_parity=0)),
    )
    output = tmp_path / "export"
    collect.export_record(
        archive,
        dict(
            config["camera"],
            image_height=896,
            image_width=1028,
            homography=np.eye(3).tolist(),
        ),
        record,
        config,
        output,
    )
    path = output / "recordings" / record["record_id"]
    sensor = cv2.imread(str(path / "images/sensor_raw/frame000000.png"), 0)
    rectified = cv2.imread(str(path / "images/frames/frame000000.png"), 0)
    assert sensor is not None, "Sensor export must be readable"
    assert rectified is not None, "Rectified export must be readable"
    assert np.array_equal(sensor, raw[0]), "Sensor pixels are untouched"
    assert np.array_equal(rectified, raw[0]), "Identity warp preserves pixels"
    with Image.open(path / "images/frames/frame000000.png") as image:
        assert image.mode == "L", "Training inputs retain grayscale mode."
    events = [
        json.loads(line)
        for line in (path / "log.jsonl").read_text().splitlines()
    ]
    images = [event for event in events if event["kind"] == "image"]
    assert len(images) == 2 * len(
        raw
    ), "Every sensor and rectified frame is indexed."
    assert (
        images[0]["extra.block_id"] == 0
    ), "Image events retain camera block IDs."
    assert (
        images[-1]["extra.camera_timestamp_ns"] == 7 * 16666667
    ), "Image events retain sensor timestamps."
    manifest_path = collect.write_manifest(output)
    _, audit = art_of_piv.audit_manifest(manifest_path)
    assert audit["pairs"] == 4, "Only complete phase-matched pairs are listed"
    assert (
        "sensor_raw" not in manifest_path.read_text()
    ), "Training consumes rectified PNGs"


@pytest.mark.parametrize("failure_at", [1, 2])
def test_failed_external_training_stops_workflow(
    tmp_path, monkeypatch, failure_at
):
    """Failed audits and trainers propagate instead of reporting success."""
    calls = []

    def fail(*args):
        calls.append(args)
        if len(calls) == failure_at:
            raise art_of_piv.subprocess.CalledProcessError(1, args[2])

    monkeypatch.setattr(art_of_piv, "_run_source", fail)
    with pytest.raises(art_of_piv.subprocess.CalledProcessError):
        art_of_piv.train(tmp_path, tmp_path, {})
    assert len(calls) == failure_at, "No command follows the failing command"


def test_predictions_resolve_relative_to_export(tmp_path, monkeypatch):
    """Evaluation references survive a different invocation directory."""
    from types import SimpleNamespace  # noqa: PLC0415 - test fixture

    import flowgym.make  # noqa: PLC0415 - estimator fixture
    import jax.numpy as jnp  # noqa: PLC0415 - inference fixture
    from PIL import Image  # noqa: PLC0415 - image fixture

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    path = manifest(inputs, [row("record", "val")])
    with path.open() as handle:
        original = next(csv.DictReader(handle))
    for name in ("frame1", "frame2"):
        Image.fromarray(np.zeros((896, 1028), np.uint8)).save(
            inputs / original[name]
        )
    model = SimpleNamespace(
        q_estimate=lambda a, b, s: jnp.zeros((a.shape[0], 2))
    )
    monkeypatch.setattr(
        flowgym.make, "make_estimator", lambda **_: (None, None, None, model)
    )
    output = tmp_path / "results" / "evaluation"
    monkeypatch.chdir(tmp_path)
    result = art_of_piv.evaluate(
        path, tmp_path / "checkpoint", output, batch_size=2
    )
    with (output / "predictions.csv").open() as handle:
        prediction = next(csv.DictReader(handle))
    for name in ("frame1", "frame2"):
        assert (output / prediction[name]).resolve() == (
            inputs / original[name]
        ).resolve(), "Paths are based on the exported CSV"
    assert result["evaluated_pairs"] == 1, "The partial batch is evaluated"
