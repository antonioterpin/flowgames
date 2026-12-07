"""Offline recording and selector reproduction contracts."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import flowgym.make
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from PIL import Image

from experiments.flow_tracking import art_of_piv, collect


def manifest(tmp_path, rows, *, images=True):
    """Write a manifest with images only when the test opens them."""
    path = tmp_path / "pairs.csv"
    for row in rows:
        for key in ("frame1", "frame2"):
            frame = tmp_path / row[key]
            frame.parent.mkdir(parents=True, exist_ok=True)
            if images:
                Image.fromarray(np.zeros((720, 768), dtype=np.uint8)).save(
                    frame
                )
            else:
                frame.touch()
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


def test_manifest_resolves_relocated_frames(tmp_path):
    """Relative frame paths follow the manifest directory."""
    original = tmp_path / "original"
    original.mkdir()
    pair = row("a")
    manifest(original, [pair], images=False)
    moved = original.rename(tmp_path / "moved")
    rows, _ = art_of_piv.audit_manifest(moved / "pairs.csv")
    assert rows[0]["frame1"] == str(
        moved / pair["frame1"]
    ), "Frame references follow the manifest"


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (row("a", "val"), "reused"),
        (
            dict(
                row("a", "val"),
                frame1="a/frames/2.png",
                frame2="a/frames/3.png",
            ),
            "crosses splits",
        ),
    ],
)
def test_manifest_rejects_frame_reuse_and_split_leakage(
    tmp_path, second, message
):
    """Pairs cannot reuse a frame or split a recording."""
    path = manifest(tmp_path, [row("a"), second], images=False)
    with pytest.raises(ValueError, match=message):
        art_of_piv.audit_manifest(path)


def test_paper_library_order_and_central_crop():
    """Pin the ordered DIS definitions and crop used for the paper."""
    config = art_of_piv.router_config()["config"]
    library = yaml.safe_load(Path(config["estimators_list_path"]).read_text())
    keys = (
        "start_level",
        "levels",
        "patch_size",
        "patch_stride",
        "grad_desc_iters",
        "var_refine_iters",
        "use_temporal_propagation",
    )
    models = [
        (entry["estimator"], *(entry["config"][key] for key in keys))
        for entry in library["estimators"]
    ]
    assert models == [
        ("dis_jax", 0, 1, 19, 11, 4, 0, False),
        ("dis_jax", 1, 3, 13, 9, 4, 0, False),
    ], "Keep A before B with the published parameters"
    assert config["preprocess"][0] == dict(
        name="crop_special",
        target_height=720,
        target_width=768,
        fraction_v=0.5,
        fraction_h=0.5,
    ), "Use the central crop"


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
    templates = source / "experiments/real_labels/datasets"
    templates.mkdir(parents=True)
    (source / "uv.lock").touch()
    for split in ("train", "val"):
        (templates / f"{split}.yaml").write_text("{}")
    monkeypatch.setattr(art_of_piv, "source_command", lambda *args: [])

    def builder(_source, _recipe, arguments, workspace):
        assert (
            arguments[0] == "scripts/build_label_dataset.py"
        ), "Use the upstream builder"
        assert arguments[arguments.index("--preprocess") + 1] == str(
            workspace / "deployment.yaml"
        ), "Apply deployment preprocessing in the builder"
        if builder_fails:
            raise art_of_piv.subprocess.CalledProcessError(1, arguments)

    monkeypatch.setattr(art_of_piv, "_run_source", builder)
    recipe = yaml.safe_load(art_of_piv.CONFIG.read_text())
    output = tmp_path / "prepared"
    if builder_fails:
        with pytest.raises(art_of_piv.subprocess.CalledProcessError):
            art_of_piv.prepare(path, output, source, recipe)
        return
    art_of_piv.prepare(path, output, source, recipe)
    training = yaml.safe_load((output / "router.yaml").read_text())
    dataset = yaml.safe_load((output / "train.yaml").read_text())
    assert (
        training["config"]["require_cached_labels"] is True
    ), "Training requires cached expert labels"
    assert (
        training["config"]["preprocess"] == []
    ), "Builder already applies deployment preprocessing"
    assert (
        dataset["validation"]["num_batches"] == "all"
    ), "Every validation pair is scored"
    assert (
        dataset["photometric_augmentation"]
        == recipe["photometric_augmentation"]
    ), "Paper augmentation is explicit"


@pytest.mark.parametrize("missing_split", ["train", "val"])
def test_prepare_requires_both_labels_in_each_split(tmp_path, missing_split):
    """Refuse a preparation input with a single class in either split."""
    rows = [
        row("train"),
        row("val", "val"),
        row("b", "val" if missing_split == "train" else "train", 1),
    ]
    with pytest.raises(ValueError, match="each contain both labels"):
        art_of_piv.prepare(
            manifest(tmp_path, rows), tmp_path / "prepared", tmp_path, {}
        )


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


def test_export_bundle_survives_relocation(tmp_path):
    """A moved bundle uses its own ordered library and checkpoint."""
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    (checkpoint / "fixture").write_bytes(b"weights")
    bundle = tmp_path / "bundle"
    art_of_piv.export_deployment(checkpoint, bundle)
    moved = bundle.rename(tmp_path / "moved")
    config = art_of_piv.load_deployment(moved / "estimator.yaml")
    assert Path(config["load_from"]) == moved / "checkpoint", "Local checkpoint"
    library = Path(config["config"]["estimators_list_path"])
    assert library == moved / "library.yaml", "Local library"
    original = Path(
        art_of_piv.router_config()["config"]["estimators_list_path"]
    )
    assert (
        library.read_bytes() == original.read_bytes()
    ), "Preserve library order"
    assert (
        moved / "checkpoint/fixture"
    ).read_bytes() == b"weights", "Preserve weights"


def test_train_runs_pinned_supervised_command(tmp_path, monkeypatch):
    """Pass the prepared inputs to the trainer and propagate its failure."""
    recipe = yaml.safe_load(art_of_piv.CONFIG.read_text())
    (tmp_path / "uv.lock").touch()
    monkeypatch.setattr(
        art_of_piv.subprocess,
        "check_output",
        lambda command, **_: (
            recipe["flowgym_revision"] if "rev-parse" in command else ""
        ),
    )

    def run(command, *, cwd, env, check):
        assert command[:3] == [
            "uv",
            "run",
            "--frozen",
        ], "Use the pinned environment"
        assert command[command.index("python") + 1 :] == [
            "src/main.py",
            "--mode",
            "train-supervised",
            "--estimator",
            str(tmp_path / "router.yaml"),
            "--dataset",
            str(tmp_path / "train.yaml"),
        ], "Train on the prepared workspace"
        assert cwd == tmp_path, "Run in the pinned source"
        assert check, "Check subprocess failures"
        raise art_of_piv.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(art_of_piv.subprocess, "run", run)
    with pytest.raises(art_of_piv.subprocess.CalledProcessError):
        art_of_piv.train(tmp_path, tmp_path, recipe)


def test_failed_camera_result_is_released(tmp_path):
    """A failed SDK grab cannot leak its acquisition buffer."""
    config = collect.read_config()
    config.update(settle_seconds=0, frame_count=8)
    record = collect.plan(config)[0]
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
        apply=lambda _: None, _get_feedback=lambda: record["command_rpm"]
    )
    with pytest.raises(RuntimeError, match="fixture camera"):
        collect._capture_record(camera, motors, record, config, tmp_path)
    assert released == [True], "Failed grabs release their SDK result"


def test_predictions_resolve_relative_to_export(tmp_path, monkeypatch):
    """Evaluation references survive a different invocation directory."""
    inputs = tmp_path / "inputs"
    original = row("record", "val")
    path = manifest(inputs, [original])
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
