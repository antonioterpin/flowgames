"""Prepare, train and evaluate the published DIS selector without hardware.

FlowGym source tools run in their own frozen environment. Generated recipes
and results belong to a writable workspace, never the reference dataset.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import yaml

from experiments.flow_tracking.collect import (
    FIELDS,
    validate_image_shape,
    write_json,
)

CONFIG = Path(__file__).with_name("configs") / "art.yaml"
SHARED = Path(__file__).parents[1] / "shared/configs/flow_estimators"


def router_config() -> dict:
    """Resolve the shared deployment library from any working directory."""
    config = yaml.safe_load((SHARED / "pinball_dis_router.yaml").read_text())
    library = SHARED / config["config"]["estimators_list_path"]
    config["config"]["estimators_list_path"] = str(library.resolve())
    return config


def verify_library(config: dict | None = None) -> None:
    """Fail if the shared ordered library no longer represents paper DIS A/B."""
    config = config or router_config()
    library = yaml.safe_load(
        Path(config["config"]["estimators_list_path"]).read_text()
    )
    expected = [
        dict(
            start_level=0,
            levels=1,
            patch_size=19,
            patch_stride=11,
            grad_desc_iters=4,
        ),
        dict(
            start_level=1,
            levels=3,
            patch_size=13,
            patch_stride=9,
            grad_desc_iters=4,
        ),
    ]
    if len(library["estimators"]) != 2:
        raise ValueError(
            "The published library has exactly two members, A then B."
        )
    for member, values in zip(library["estimators"], expected, strict=True):
        actual = member["config"]
        if member["estimator"] != "dis_jax" or any(
            actual.get(k) != v for k, v in values.items()
        ):
            raise ValueError(
                "DIS parameters or library order differ from paper A/B."
            )
        if (
            actual.get("var_refine_iters") != 0
            or actual.get("use_temporal_propagation") is not False
        ):
            raise ValueError(
                "Published DIS disables refinement and temporal propagation."
            )
    steps = config["config"]["preprocess"]
    expected_processing = [
        {"name": "intensity_capping", "n": 3.0},
        {"name": "background_suppression", "threshold": 0.0},
        {"name": "stretch_contrast", "scale": 255.0},
    ]
    if steps[1:] != expected_processing:
        raise ValueError(
            "Intensity processing differs from the published recipe."
        )
    crop = steps[0]
    if (crop["name"], crop["target_height"], crop["target_width"]) != (
        "crop_special",
        720,
        768,
    ):
        raise ValueError("Published input is an unresized 720x768 crop.")
    if (crop["fraction_v"], crop["fraction_h"]) not in (
        (0.5, 0.5),
        (0.8863636363636364, 0.9807692307692307),
    ):
        raise ValueError("Unsupported central or legacy paper crop origin.")


def audit_manifest(manifest: Path) -> tuple[list[dict], dict]:
    """Verify image references, recording isolation and label order."""
    manifest = manifest.resolve()
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Expected manifest columns {FIELDS}.")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest.")
    used: set[Path] = set()
    recordings: dict[Path, tuple[str, int]] = {}
    counts: dict[str, list[int]] = {}
    resolved = []
    for row in rows:
        split, label = row["split"], int(row["label"])
        if split not in ("train", "val", "test") or label not in (0, 1):
            raise ValueError(
                "Expected explicit train/val/test splits and labels A=0,B=1."
            )
        paths = [
            (manifest.parent / row[key]).resolve()
            for key in ("frame1", "frame2")
        ]
        if paths[0].parent != paths[1].parent:
            raise ValueError("A pair crosses recording directories.")
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path in used:
                raise ValueError("A frame is reused across pairs or splits.")
            used.add(path)
        # All exported recordings keep their frames together in one directory.
        identity = paths[0].parent
        if identity in recordings and recordings[identity] != (split, label):
            raise ValueError("A recording crosses splits or labels.")
        recordings[identity] = (split, label)
        counts.setdefault(split, [0, 0])[label] += 1
        resolved.append(
            dict(
                frame1=str(paths[0]),
                frame2=str(paths[1]),
                label=label,
                split=split,
            )
        )
    summary = dict(
        pairs=len(rows),
        recordings=len(recordings),
        counts=counts,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        label_order=["A", "B"],
        semantics="Expert labels, not velocity ground truth",
    )
    return resolved, summary


def source_command(
    source: Path, recipe: dict, arguments: list[str]
) -> list[str]:
    """Require clean pinned source and use its frozen environment."""
    source = source.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(source),
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        text=True,
    )
    if revision != recipe["flowgym_revision"] or dirty.strip():
        raise ValueError(
            "FlowGym source must be clean and at the pinned revision."
        )
    if not (source / "uv.lock").is_file():
        raise FileNotFoundError(source / "uv.lock")
    command = ["uv", "run", "--frozen"]
    for extra in recipe["flowgym_extras"]:
        command += ["--extra", extra]
    return [*command, "python", *arguments]


def _run_source(
    source: Path, recipe: dict, arguments: list[str], workspace: Path
) -> None:
    command = source_command(source, recipe, arguments)
    environment = dict(
        os.environ,
        WANDB_MODE="offline",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        UV_PROJECT_ENVIRONMENT=str(workspace.resolve() / ".flowgym-env"),
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
    subprocess.run(command, cwd=source.resolve(), env=environment, check=True)


def _write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def prepare(
    manifest: Path,
    output: Path,
    source: Path,
    recipe: dict,
    *,
    workers: int = 1,
) -> None:
    """Audit inputs, materialize a recipe and invoke FlowGym's label builder."""
    from PIL import Image  # noqa: PLC0415 - inspect input geometry only

    verify_library()
    rows, audit = audit_manifest(manifest)
    for row in rows:
        for key in ("frame1", "frame2"):
            with Image.open(row[key]) as image:
                validate_image_shape((image.height, image.width))
                if image.mode != "L":
                    raise ValueError(
                        "Dataset expects rectified uint8 grayscale frames."
                    )
    if not {"train", "val"}.issubset(audit["counts"]) or any(
        0 in audit["counts"][s] for s in ("train", "val")
    ):
        raise ValueError(
            "Training and validation must each contain both labels."
        )
    # Reject incompatible source before creating outputs.
    source_command(source, recipe, [])
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Preparation requires a fresh output directory.")
    output.mkdir(parents=True)
    with (output / "pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    deployed = router_config()
    # Copy only experiment configs, not FlowGym implementation or source trees.
    library = yaml.safe_load(
        Path(deployed["config"]["estimators_list_path"]).read_text()
    )
    _write_yaml(output / "library.yaml", library)
    deployed["config"]["estimators_list_path"] = str(output / "library.yaml")
    _write_yaml(output / "deployment.yaml", deployed)
    training = copy.deepcopy(deployed)
    training["out_dir"] = str(output / "training")
    training["config"][
        "preprocess"
    ] = []  # Builder applies deployment preprocessing once.
    training["config"]["require_cached_labels"] = True
    _write_yaml(output / "router.yaml", training)
    train = yaml.safe_load(
        (source / "experiments/real_labels/datasets/train.yaml").read_text()
    )
    val = yaml.safe_load(
        (source / "experiments/real_labels/datasets/val.yaml").read_text()
    )
    for data, split in ((train, "train"), (val, "val")):
        data.update(
            image_shape=[720, 768],
            file_list=[str(output / "dataset" / split)],
            seed=recipe["seed"],
            batch_size=recipe["batch_size"],
            flow_fields_per_batch=recipe["batch_size"],
            worker_count=recipe["worker_count"],
        )
    val.update(loop=False, randomize=False, photometric_augmentation=None)
    train.update(
        num_batches=recipe["steps"],
        save_every=recipe["save_every"],
        photometric_augmentation=recipe["photometric_augmentation"],
        caching=dict(
            root_dir=str(output / "dataset/cache"),
            cache_id="art_of_piv",
            warm_start="all",
        ),
        validation=dict(
            interval=recipe["validation_interval"],
            num_batches="all",
            dataset=str(output / "val.yaml"),
        ),
    )
    _write_yaml(output / "train.yaml", train)
    _write_yaml(output / "val.yaml", val)
    write_json(
        output / "provenance.json",
        dict(
            **audit,
            recipe=recipe,
            source_revision=recipe["flowgym_revision"],
            source_lock_sha256=hashlib.sha256(
                (source / "uv.lock").read_bytes()
            ).hexdigest(),
            input_manifest=str(manifest.resolve()),
        ),
    )
    _run_source(
        source,
        recipe,
        [
            "scripts/build_label_dataset.py",
            "--labels",
            str(output / "pairs.csv"),
            "--library",
            str(output / "library.yaml"),
            "--out",
            str(output / "dataset"),
            "--preprocess",
            str(output / "deployment.yaml"),
            "--workers",
            str(workers),
        ],
        output,
    )


def audit_dataset(workspace: Path) -> dict:
    """Check all MAT paths and label caches; sample image values."""
    import scipy.io  # noqa: PLC0415 - initialize only for this operation
    from flowgym.flow.art_of_piv.estimator import (  # noqa: PLC0415 - operation only
        ArtOfPIVEstimator,
    )

    rows, summary = audit_manifest(workspace / "pairs.csv")
    router = ArtOfPIVEstimator(
        router_config={
            "encoder": {"features_list": [1]},
            "head": {"hidden_dims": [1]},
        },
        estimators_list_path=str(workspace / "library.yaml"),
        image_shape=(1, 64, 64),
        require_cached_labels=True,
    )
    router.preload_caches(str(workspace / "dataset/cache"))
    # FlowGym has no public API for inspecting categorical cache contents.
    entries = router._unified_epe_index
    if len(entries) != len(rows):
        raise ValueError("Label cache does not cover exactly the manifest.")
    for index, row in enumerate(rows):
        name = f"{index:06d}_{Path(row['frame1']).stem}.mat"
        path = workspace / "dataset" / row["split"] / name
        if not path.is_file():
            raise FileNotFoundError(path)
        key = int(hashlib.md5(name.encode()).hexdigest()[:16], 16)
        costs, mask = entries[key]
        if not np.array_equal(
            costs, np.arange(2) != row["label"]
        ) or not np.all(mask):
            raise ValueError(
                "Cache values are not the declared categorical labels."
            )
        if index % 500 == 0 or index == len(rows) - 1:
            pair = scipy.io.loadmat(path)
            for key in ("I0", "I1"):
                image = pair[key]
                if (
                    image.shape != (720, 768)
                    or image.dtype != np.float32
                    or not np.isfinite(image).all()
                    or image.min() < 0
                    or image.max() > 255.001
                ):
                    raise ValueError(
                        "Dataset image differs from deployment input."
                    )
            if pair["V"].shape != (720, 768, 2) or np.any(pair["V"]):
                raise ValueError(
                    "Expected placeholder zero flow, not velocity supervision."
                )
    for split in summary["counts"]:
        if len(list((workspace / "dataset" / split).glob("*.mat"))) != sum(
            summary["counts"][split]
        ):
            raise ValueError("Dataset contains unexpected MAT files.")
    return summary


def train(workspace: Path, source: Path, recipe: dict) -> None:
    """Invoke supervised training; FlowGym owns optimization and validation."""
    _run_source(
        source,
        recipe,
        [
            "-m",
            "experiments.flow_tracking.art",
            "audit-dataset",
            "--workspace",
            str(workspace.resolve()),
        ],
        workspace,
    )
    _run_source(
        source,
        recipe,
        [
            "src/main.py",
            "--mode",
            "train-supervised",
            "--estimator",
            str((workspace / "router.yaml").resolve()),
            "--dataset",
            str((workspace / "train.yaml").resolve()),
        ],
        workspace,
    )


def select_checkpoint(root: Path) -> Path:
    """Select minimum validation error, breaking ties by earliest step."""
    candidates = []
    for metadata in root.glob("**/_CHECKPOINT_METADATA"):
        values = json.loads(metadata.read_text()).get("metrics") or {}
        legacy = metadata.parent / "metrics/metrics"
        if not values and legacy.exists():
            values = json.loads(legacy.read_text())
        error = values.get("mean_error")
        if error is not None and np.isfinite(error):
            candidates.append(
                (float(error), int(metadata.parent.name), str(metadata.parent))
            )
    if not candidates:
        raise ValueError("No checkpoint with validation mean_error metadata.")
    return Path(min(candidates)[2])


def evaluate(  # noqa: PLR0912, PLR0915 - one bounded scoring pass
    manifest: Path,
    checkpoint: Path,
    output: Path,
    *,
    split: str = "val",
    batch_size: int = 16,
    limit: int | None = None,
) -> dict:
    """Score each selected pair once with deployed processing and weights."""
    import jax  # noqa: PLC0415 - initialize only for this operation
    import jax.numpy as jnp  # noqa: PLC0415 - initialize only for this operation
    from flowgym.common.preprocess import (  # noqa: PLC0415 - operation only
        build_preprocessing_steps,
    )
    from flowgym.make import (  # noqa: PLC0415 - operation only
        make_estimator,
    )
    from PIL import Image  # noqa: PLC0415 - initialize only for this operation

    verify_library()
    rows, audit = audit_manifest(manifest)
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError(f"No {split} pairs.")
    total = len(selected)
    if limit is not None:
        if limit <= 0:
            raise ValueError("Limit must be positive.")
        selected = selected[:limit]
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    config = router_config()
    transforms = build_preprocessing_steps(config["config"].pop("preprocess"))
    state, _, _, model = make_estimator(
        estimator_config=config,
        image_shape=(1, 720, 768),
        load_from=str(checkpoint.resolve()),
        rng=jax.random.PRNGKey(0),
    )
    from flowgym.common.base import (  # noqa: PLC0415 - typed router state
        NNEstimatorTrainableState,
    )
    from flowgym.flow.art_of_piv.estimator import (  # noqa: PLC0415 - model check
        ArtOfPIVEstimator,
    )

    model = cast(ArtOfPIVEstimator, model)
    state = cast(NNEstimatorTrainableState, state)
    score = jax.jit(lambda a, b: model.q_estimate(a, b, state))
    confusion = np.zeros((2, 2), dtype=np.int64)
    recordings: dict[str, dict] = {}
    output.mkdir(parents=True)
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                *FIELDS,
                "prediction",
                "probability_a",
                "probability_b",
            ],
        )
        writer.writeheader()
        for start in range(0, len(selected), batch_size):
            batch = selected[start : start + batch_size]
            images = []
            for key in ("frame1", "frame2"):
                arrays = [np.asarray(Image.open(row[key])) for row in batch]
                processed = []
                for array in arrays:
                    validate_image_shape(array.shape)
                    if array.dtype != np.uint8:
                        raise ValueError(
                            "Evaluation expects rectified uint8 frames."
                        )
                    image = jnp.asarray(array, dtype=jnp.float32)[None]
                    for transform in transforms:
                        image = transform(image)
                    processed.append(image[0])
                image = jnp.stack(processed)
                if len(batch) < batch_size:
                    image = jnp.pad(
                        image, ((0, batch_size - len(batch)), (0, 0), (0, 0))
                    )
                images.append(image)
            logits = np.asarray(score(*images))[: len(batch)]
            if logits.shape != (len(batch), 2) or not np.isfinite(logits).all():
                raise ValueError(
                    "Nonfinite or incorrectly shaped router logits."
                )
            probabilities = np.asarray(jax.nn.softmax(logits, axis=-1))
            for row, prediction, probability in zip(
                batch, logits.argmax(axis=-1), probabilities, strict=True
            ):
                label = row["label"]
                confusion[label, prediction] += 1
                recording = str(Path(row["frame1"]).parent.parent)
                entry = recordings.setdefault(
                    recording, dict(correct=0, total=0, label=label)
                )
                entry["correct"] += int(label == prediction)
                entry["total"] += 1
                # Preserve portable manifest references in result exports.
                portable = {
                    **row,
                    **{
                        k: os.path.relpath(row[k], output)
                        for k in ("frame1", "frame2")
                    },
                }
                writer.writerow(
                    dict(
                        **portable,
                        prediction=int(prediction),
                        probability_a=float(probability[0]),
                        probability_b=float(probability[1]),
                    )
                )
    result = dict(
        **audit,
        split=split,
        evaluated_pairs=int(confusion.sum()),
        available_pairs=total,
        complete=len(selected) == total,
        accuracy=float(confusion.trace() / confusion.sum()),
        confusion_matrix=confusion.tolist(),
        per_recording=recordings,
        checkpoint=str(checkpoint.resolve()),
        runtime_semantics="Label agreement, not velocity accuracy",
    )
    write_json(output / "results.json", result)
    return result


def export_deployment(checkpoint: Path, output: Path) -> None:
    """Export a movable estimator bundle with a local checkpoint copy."""
    import shutil  # noqa: PLC0415 - initialize only for this operation

    verify_library()
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    shutil.copytree(checkpoint, output / "checkpoint")
    config = router_config()
    shutil.copyfile(
        config["config"]["estimators_list_path"], output / "library.yaml"
    )
    config["config"]["estimators_list_path"] = "library.yaml"
    config["config"]["require_cached_labels"] = False
    config["load_from"] = "checkpoint"
    _write_yaml(output / "estimator.yaml", config)
    write_json(
        output / "provenance.json",
        dict(
            source_checkpoint=str(checkpoint.resolve()),
            label_order=["A", "B"],
            checkpoint_files={
                str(p.relative_to(output / "checkpoint")): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in (output / "checkpoint").rglob("*")
                if p.is_file()
            },
        ),
    )


def load_deployment(path: Path) -> dict:
    """Resolve a moved bundle's library and checkpoint relative to its YAML."""
    path = path.resolve()
    config = yaml.safe_load(path.read_text())
    config["load_from"] = str((path.parent / config["load_from"]).resolve())
    config["config"]["estimators_list_path"] = str(
        (path.parent / config["config"]["estimators_list_path"]).resolve()
    )
    verify_library(config)
    return config


def main() -> None:
    """Expose offline operations; training is only run by the train command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "audit",
            "prepare",
            "audit-dataset",
            "train",
            "evaluate",
            "select",
            "export",
        ],
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--split", choices=["train", "val", "test"], default="val"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--limit",
        type=int,
        help="Smoke check only; results are marked incomplete",
    )
    args = parser.parse_args()
    required = {
        "audit": ["manifest"],
        "prepare": ["manifest", "output", "source"],
        "audit-dataset": ["workspace"],
        "train": ["workspace", "source"],
        "evaluate": ["manifest", "checkpoint", "output"],
        "select": ["checkpoint"],
        "export": ["checkpoint", "output"],
    }
    for name in required[args.command]:
        if getattr(args, name) is None:
            parser.error(f"--{name} is required")
    recipe = yaml.safe_load(args.config.read_text())
    if args.command == "audit":
        verify_library()
        print(json.dumps(audit_manifest(args.manifest)[1], indent=2))
    elif args.command == "prepare":
        prepare(
            args.manifest,
            args.output,
            args.source,
            recipe,
            workers=args.workers,
        )
    elif args.command == "audit-dataset":
        if args.source is not None:
            _run_source(
                args.source,
                recipe,
                [
                    "-m",
                    "experiments.flow_tracking.art",
                    "audit-dataset",
                    "--workspace",
                    str(args.workspace.resolve()),
                ],
                args.workspace,
            )
        else:
            print(json.dumps(audit_dataset(args.workspace), indent=2))
    elif args.command == "train":
        train(args.workspace, args.source, recipe)
    elif args.command == "evaluate":
        print(
            json.dumps(
                evaluate(
                    args.manifest,
                    args.checkpoint,
                    args.output,
                    split=args.split,
                    batch_size=args.batch_size,
                    limit=args.limit,
                ),
                indent=2,
            )
        )
    elif args.command == "select":
        print(select_checkpoint(args.checkpoint))
    else:
        export_deployment(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
