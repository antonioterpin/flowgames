"""Evaluate frozen tracking estimators on common recorded image pairs."""

import argparse
import gc
import shutil
from pathlib import Path

import cv2
import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np

from experiments.channel_tracking.config import load
from experiments.channel_tracking.iterative_study import (
    CachedDataset,
    deployment_directory,
    read,
)
from experiments.channel_tracking.storage import write_json
from experiments.channel_tracking.training import load_selector
from flowgames.vision.estimators import make_pair_estimator

logger = gg.get_logger(__name__, scope="flowgames.channel_tracking")


def study_roots(root):
    """Use the explicitly selected completed procedures."""
    if read(root / "state.json")["stage"] != "Complete":
        raise ValueError("The repeated study must be complete")
    if set(read(root / "protocol.json")["methods"]) != {"fixed", "art"}:
        raise ValueError("Common evaluation requires both tuning procedures")
    return {"fixed": root, "art": root}


def evaluate(root, repetition):
    """Predict all validation pairs once per distinct deployed selector."""
    sources = study_roots(root)
    output = root / f"analysis/paper/validation-{repetition}.json"
    if output.exists():
        return
    updates = read(root / "protocol.json")["updates"]
    datasets = []
    for method, source in sources.items():
        base = source / f"repetitions/{repetition}"
        for batch in range(updates + 1):
            name = (
                f"datasets/initial/{method}/validation"
                if batch == 0
                else f"datasets/collection/{batch}/{method}/validation"
            )
            manifest = read(base / name / "manifest.json")
            datasets.append(
                dict(
                    source_method=method,
                    batch=batch,
                    name=name,
                    root=str(base),
                    pairs=manifest["pairs"],
                )
            )
    models, predictions = [], {}
    for method, source in sources.items():
        base = source / f"repetitions/{repetition}"
        for update in range(updates + 1):
            directory = deployment_directory(base, f"models/{method}/{update}")
            spec, selected = (
                read(directory / "spec.json"),
                read(directory / "selected.json"),
            )
            key = str(directory)
            if key not in predictions:
                selector = None
                if selected["selector"] is not None:
                    selector, _ = load_selector(
                        load(directory / "config.yaml"),
                        base / selected["selector"],
                    )
                choices = []
                for dataset in datasets:
                    data = CachedDataset(
                        Path(dataset["root"]),
                        [dataset["name"]],
                        spec["library"],
                    )
                    chosen = np.zeros(len(data.errors), dtype=np.int32)
                    if selector is not None:
                        for i in range(len(chosen)):
                            pair = data.pairs([i])[0]
                            chosen[i] = int(selector(pair[0], pair[1]))
                    choices.append([spec["library"][i] for i in chosen])
                    del data
                predictions[key] = choices
                del selector
                jax.clear_caches()
                gc.collect()
            models.append(
                dict(
                    method=method,
                    update=update,
                    source_update=spec["iteration"],
                    library=spec["library"],
                    choices=predictions[key],
                )
            )
            logger.info(
                str(f"repetition={repetition} method={method} update={update}")
            )
    write_json(
        output, dict(repetition=repetition, datasets=datasets, models=models)
    )


def snapshots(root, repetition):
    """Reconstruct saved evaluation pairs through the estimator API."""
    sources = study_roots(root)
    output = root / "analysis/paper/snapshots"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "fields.npz").exists():
        return
    updates = read(root / "protocol.json")["updates"]
    art_root = sources["art"] / f"repetitions/{repetition}"
    fixed_root = sources["fixed"] / f"repetitions/{repetition}"
    recorded = next(art_root.glob(f"evaluation/{updates}/art/*/result.json"))
    record = read(recorded)
    fixed = read(
        deployment_directory(fixed_root, f"models/fixed/{updates}")
        / "spec.json"
    )["library"][0]
    candidates = {x["id"]: x["config"] for x in read(root / "candidates.json")}
    size = record["config"]["camera"]["size"]
    steps = [0, 200, 600, 800, 1000]
    archive = np.load(recorded.parent / "trajectory.npz")
    selected = [record["library"][int(archive["choice"][i])] for i in steps]
    functions = {
        name: make_pair_estimator(
            dict(estimator="dis_jax", config=candidates[name]), (size, size)
        )
        for name in {fixed, *selected}
    }
    fields, metadata = {}, []
    for step, choice in zip(steps, selected, strict=True):
        pair = []
        for i in (step, step + 1):
            source = recorded.parent / f"images/frame_{i}.png"
            shutil.copyfile(source, output / source.name)
            pair.append(
                jnp.asarray(cv2.imread(str(source), 0), dtype=jnp.float32)
            )
        truth = np.broadcast_to(
            archive["displacement_profile"][step, :, None], (size, size)
        )
        fields[f"truth_{step}"] = np.asarray(
            jax.image.resize(
                jnp.asarray(truth), (128, 128), "linear", antialias=True
            )
        )
        for method, candidate in [("fixed", fixed), ("art", choice)]:
            flow = functions[candidate](*pair)
            if method == "art":
                np.testing.assert_allclose(
                    np.asarray(flow)[..., 0].mean(axis=1),
                    archive["estimated_profile"][step],
                    atol=1e-4,
                    rtol=1e-4,
                )
            fields[f"{method}_{step}"] = np.asarray(
                jax.image.resize(flow, (128, 128, 2), "linear", antialias=True)
            )
        metadata.append(
            dict(
                step=step,
                time_s=float(archive["time"][step]),
                target_speed_m_s=float(archive["target_center_speed"][step]),
                selected=choice,
                fixed=fixed,
                source=str(recorded.parent),
                repetition=repetition,
            )
        )
    np.savez_compressed(output / "fields.npz", **fields)
    write_json(output / "metadata.json", metadata)


def main():
    """Export common-pair predictions or representative flow snapshots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    output = args.root / "analysis/paper"
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, output / "evaluate.py")
    (snapshots if args.snapshots else evaluate)(
        args.root.resolve(), args.repetition
    )


if __name__ == "__main__":
    main()
