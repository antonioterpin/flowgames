"""Collect, label and compare iterative AEPE-based estimator updates."""

import argparse
import gc
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import cv2
import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from flowgames.vision.estimators import make_pair_estimator

from .config import Study, load
from .storage import digest, local_logging, write_json
from .training import train

logger = gg.get_logger(__name__, scope="flowgames.channel_tracking")


def read(path: Path) -> Any:
    """Read one JSON configuration or result."""
    return json.loads(Path(path).read_text())


def deployment_directory(root: Path, directory: Path | str) -> Path:
    """Resolve a retained selector without changing its library ordering."""
    root = Path(root).resolve()
    current = Path(directory)
    if not current.is_absolute():
        current = root / current
    visited = set()
    while True:
        current = current.resolve()
        if current in visited or not current.is_relative_to(root):
            raise ValueError("Invalid retained selector reference")
        visited.add(current)
        source = read(current / "selected.json").get("deployment_source")
        if source is None:
            return current
        current = root / source


def save_study(path: Path, study: Study) -> None:
    """Save the resolved study configuration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(asdict(study), sort_keys=False))


def configured(root: Path, ids: list[str]) -> Study:
    """Bind an ordered candidate subset to the study configuration."""
    base = load(root / "base.yaml")
    candidates = {c["id"]: c["config"] for c in read(root / "candidates.json")}
    estimators = tuple(
        dict(name=c, estimator="dis_jax", config=candidates[c]) for c in ids
    )
    return replace(
        base,
        estimators=estimators,
        selectable_count=len(ids),
    )


def build_dataset(
    directory: Path,
    recordings: list[Path],
    *,
    pair_indices: dict[str, list[int]] | None = None,
) -> None:
    """Cache recorded image pairs with exact displacement and provenance."""
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        return
    rows, profiles, scales = [], [], []
    for recording in recordings:
        folder = Path(recording).resolve()
        result = read(folder / "result.json")
        with np.load(folder / "trajectory.npz") as data:
            truth = data["displacement_profile"]
            targets = data["target_center_speed"]
        allowed = (
            None if pair_indices is None else set(pair_indices[str(folder)])
        )
        if allowed is not None and any(
            i < 0 or i >= len(truth) for i in allowed
        ):
            raise ValueError("Selected pair index is outside the recording")
        stride = result.get("config", {}).get("recording_stride", 1)
        for pair, profile in enumerate(truth):
            if pair % stride or (allowed is not None and pair not in allowed):
                continue
            rows.append(
                dict(recording=str(folder), pair=pair, seed=result["seed"])
            )
            profiles.append(profile)
            config = result["config"]
            scales.append(
                abs(targets[pair])
                * config["camera"]["size"]
                / config["task"]["length"]
                * config["task"]["cadence"]
            )
    if not rows:
        raise ValueError("A dataset needs at least one recorded image pair")
    first_image = cv2.imread(
        str(Path(rows[0]["recording"]) / "images/frame_0.png"), 0
    )
    if first_image is None:
        raise ValueError("The recording's first image is missing")
    size = first_image.shape[0]
    images = np.lib.format.open_memmap(
        directory / "images.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(rows), 2, size, size),
    )
    for index, row in enumerate(rows):
        for offset in range(2):
            path = (
                Path(row["recording"])
                / f"images/frame_{row['pair'] + offset}.png"
            )
            image = cv2.imread(str(path), 0)
            if image is None or image.shape != (size, size):
                raise ValueError(f"Invalid image: {path}")
            images[index, offset] = image
    images.flush()
    np.save(directory / "profiles.npy", np.asarray(profiles, dtype=np.float32))
    np.save(directory / "target_displacement.npy", np.asarray(scales))
    write_json(
        directory / "manifest.json", dict(pairs=rows, shape=list(images.shape))
    )
    logger.info(str(f"Dataset {directory}: {len(rows)} image pairs"))


def error_file(directory: Path, candidate: str, config: dict[str, Any]) -> Path:
    """Name cached errors by candidate and estimator configuration."""
    return directory / "errors" / f"{candidate}-{digest(config)[:12]}.npy"


def score_candidates(
    root: Path,
    datasets: list[str],
    ids: list[str],
    shard: int,
    shards: int,
    reject_nonfinite: bool = False,
) -> None:
    """Cache full-field AEPE; no control score enters candidate selection."""
    pool = {c["id"]: c["config"] for c in read(root / "candidates.json")}
    chunks = []
    for name in datasets:
        directory = root / name
        (directory / "errors").mkdir(exist_ok=True)
        chunks.append(
            (
                directory,
                np.load(directory / "images.npy", mmap_mode="r"),
                np.load(directory / "profiles.npy", mmap_mode="r"),
            )
        )
    for candidate in ids[shard::shards]:
        rejection = root / "rejected_candidates" / f"{candidate}.json"
        if reject_nonfinite and rejection.exists():
            continue
        missing = [
            x
            for x in chunks
            if not error_file(x[0], candidate, pool[candidate]).exists()
        ]
        if not missing:
            continue
        size = missing[0][1].shape[-1]
        estimator = make_pair_estimator(
            dict(estimator="dis_jax", config=pool[candidate]), (size, size)
        )

        @jax.jit
        def epe(images: np.ndarray, profile: np.ndarray) -> jax.Array:
            images = images.astype(jnp.float32)
            flow = estimator(images[0], images[1])
            return jnp.mean(
                jnp.sqrt(
                    (flow[..., 0] - profile[:, None]) ** 2 + flow[..., 1] ** 2
                )
            )

        @jax.jit
        def score_chunk(images: np.ndarray, profiles: np.ndarray) -> jax.Array:
            # Sequential mapping preserves single-pair patch arithmetic.
            return jax.lax.map(
                lambda pair: epe(pair[0], pair[1]), (images, profiles)
            )

        for directory, images, truth in missing:
            values = np.empty(len(images), dtype=np.float32)
            batch = min(128, max(1, 64 * 1024**2 // (2 * size**2)))
            for start in range(0, len(images), batch):
                stop = min(start + batch, len(images))
                chunk = np.asarray(images[start:stop])
                profiles = truth[start:stop]
                padding = batch - len(chunk)
                if padding:
                    chunk = np.pad(
                        chunk,
                        ((0, padding), (0, 0), (0, 0), (0, 0)),
                        mode="edge",
                    )
                    profiles = np.pad(
                        profiles, ((0, padding), (0, 0)), mode="edge"
                    )
                values[start:stop] = np.asarray(
                    score_chunk(jnp.asarray(chunk), jnp.asarray(profiles))
                )[: stop - start]
            if not np.isfinite(values).all():
                if reject_nonfinite:
                    rejection.parent.mkdir(exist_ok=True)
                    write_json(
                        rejection,
                        dict(
                            candidate=candidate,
                            dataset=str(directory),
                            nonfinite_pairs=np.flatnonzero(
                                ~np.isfinite(values)
                            ).tolist(),
                            reason="Nonfinite full-field displacement error",
                        ),
                    )
                    break
                raise FloatingPointError(
                    f"Nonfinite EPE: {candidate}, {directory}"
                )
            destination = error_file(directory, candidate, pool[candidate])
            temporary = destination.with_suffix(".tmp.npy")
            np.save(temporary, values)
            temporary.replace(destination)
            logger.info(
                str(
                    json.dumps(
                        dict(
                            dataset=str(directory),
                            candidate=candidate,
                            pairs=len(values),
                            mean_epe=float(values.mean()),
                        )
                    )
                )
            )
        jax.clear_caches()
        gc.collect()


def error_matrix(
    root: Path, datasets: list[str], ids: list[str], *, relative: bool = False
) -> np.ndarray:
    """Load raw AEPE or normalize each pair by its target displacement."""
    pool = {c["id"]: c["config"] for c in read(root / "candidates.json")}
    errors = np.concatenate(
        [
            np.stack(
                [np.load(error_file(root / name, c, pool[c])) for c in ids],
                axis=1,
            )
            for name in datasets
        ]
    )
    if relative:
        errors = errors / target_displacements(root, datasets)[:, None]
    return errors


def target_displacements(root: Path, datasets: list[str]) -> np.ndarray:
    """Read positive normalization scales without changing cached errors."""
    scales = np.concatenate(
        [np.load(root / name / "target_displacement.npy") for name in datasets]
    )
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Relative AEPE requires positive target displacement")
    return scales


def select_library(errors: np.ndarray, candidates: list[str]) -> list[str]:
    """Pick the single candidate minimizing average EPE."""
    errors = np.asarray(errors)
    if (
        errors.ndim != 2
        or errors.shape[1] != len(candidates)
        or not len(errors)
    ):
        raise ValueError(
            "A nonempty pair-by-candidate error matrix is required"
        )
    if not np.isfinite(errors).all():
        raise ValueError("Candidate errors must be finite")
    return [candidates[int(np.argmin(errors.mean(axis=0)))]]


def greedy_reselect(
    errors: np.ndarray, candidates: list[str], maximum_size: int
) -> list[str]:
    """Rebuild a bounded library, stopping when no candidate reduces AEPE."""
    if not isinstance(maximum_size, int) or maximum_size < 1:
        raise ValueError("maximum_size must be a positive integer")
    library = select_library(errors, candidates)
    values = np.asarray(errors, dtype=np.float64)
    current = values[:, candidates.index(library[0])]
    while len(library) < min(maximum_size, len(candidates)):
        gains = np.maximum(current[:, None] - values, 0).mean(axis=0)
        chosen = int(np.argmax(gains))
        if gains[chosen] <= 0:
            break
        library.append(candidates[chosen])
        current = np.minimum(current, values[:, chosen])
    return library


class CachedDataset:
    """Image pairs and AEPE labels from a declared sequence of datasets."""

    def __init__(
        self,
        root: Path,
        names: list[str],
        library: list[str],
        *,
        relative: bool = False,
    ) -> None:
        """Load cached pairs, errors, and exposure identities."""
        self.images = [
            np.load(root / name / "images.npy", mmap_mode="r") for name in names
        ]
        self.offsets = np.r_[0, np.cumsum([len(x) for x in self.images])]
        self.errors = error_matrix(root, names, library, relative=relative)
        rows = [
            row
            for name in names
            for row in read(root / name / "manifest.json")["pairs"]
        ]
        self.seeds = {row["seed"] for row in rows}
        self.frame_ids = {
            (str(Path(row["recording"]).resolve()), row["pair"] + offset)
            for row in rows
            for offset in (0, 1)
        }

    def pairs(self, indices: np.ndarray) -> jax.Array:
        """Gather indexed grayscale pairs in training input order."""
        chunks = np.searchsorted(self.offsets[1:], indices, side="right")
        local = indices - self.offsets[chunks]
        return jnp.asarray(
            np.stack(
                [self.images[c][i] for c, i in zip(chunks, local, strict=True)]
            ),
            dtype=jnp.float32,
        )


def fit(root: Path, model_name: str, seed: int) -> None:
    """Train a library and retain its selected checkpoint."""
    directory = root / model_name
    spec = read(directory / "spec.json")
    study = load(directory / "config.yaml")
    destination = directory / "training" / f"seed{seed}"
    if (destination / "summary.json").exists():
        return
    relative = spec.get("error_normalization") == "target_displacement"
    training = CachedDataset(
        root, spec["train"], spec["library"], relative=relative
    )
    validation = CachedDataset(
        root, spec["validation"], spec["library"], relative=relative
    )
    warm_start = None
    if (
        read(root / "protocol.json").get("warm_start_selector")
        and spec["iteration"] > 1
    ):
        previous = deployment_directory(
            root, f"models/art/{spec['iteration'] - 1}"
        )
        selected = read(previous / "selected.json")
        if selected["selector"] is not None:
            warm_start = (
                load(previous / "config.yaml"),
                root / selected["selector"],
            )
    with local_logging(
        destination, f"iterative.{model_name.replace('/', '.')}.{seed}"
    ) as logger:
        result = train(
            study,
            training,
            validation,
            seed,
            destination,
            logger=logger,
            validation_unit=spec.get("validation_unit", "recordings"),
            warm_start=warm_start,
        )
    write_json(destination / "summary.json", result)


def select_updates(
    root: Path,
    iteration: int,
    branch: str,
    train_names: list[str],
    validation_names: list[str],
) -> dict[str, Any]:
    """Select fixed DIS or a greedy library on the accumulated training data."""
    protocol = read(root / "protocol.json")
    update = protocol.get("library_update", "greedy_reselect")
    if update != "greedy_reselect":
        raise ValueError(f"Unknown library_update: {update}")
    pool = read(root / "eligible.json")
    normalization = protocol.get("error_normalization")
    if normalization not in {None, "target_displacement"}:
        raise ValueError(f"Unknown error normalization: {normalization}")
    relative = normalization == "target_displacement"
    errors = error_matrix(root, train_names, pool, relative=relative)
    validation = error_matrix(root, validation_names, pool, relative=relative)
    if branch == "art" and iteration > 0:
        library = greedy_reselect(
            errors, pool, protocol["maximum_library_size"]
        )
    else:
        library = select_library(errors, pool)
    cols = [pool.index(c) for c in library]
    spec = dict(
        iteration=iteration,
        branch=branch,
        library_update=update if branch == "art" else "fixed",
        library=library,
        error_normalization=normalization,
        validation_unit=protocol.get("validation_unit", "recordings"),
        train=train_names,
        validation=validation_names,
        training_pairs=len(errors),
        validation_pairs=len(validation),
        training_oracle_epe=float(errors[:, cols].min(axis=1).mean()),
        validation_oracle_epe=float(validation[:, cols].min(axis=1).mean()),
        per_candidate_training_epe={
            c: float(v) for c, v in zip(pool, errors.mean(axis=0), strict=True)
        },
        selected_at=time.time(),
        criterion=(
            "Mean library-oracle EPE on accumulated training pairs"
            if branch == "art"
            else "Mean whole-field EPE on accumulated training pairs"
        ),
        training_label_counts=np.bincount(
            errors[:, cols].argmin(axis=1), minlength=len(cols)
        ).tolist(),
        validation_label_counts=np.bincount(
            validation[:, cols].argmin(axis=1), minlength=len(cols)
        ).tolist(),
    )
    directory = root / f"models/{branch}/{iteration}"
    save_study(directory / "config.yaml", configured(root, library))
    write_json(directory / "spec.json", spec)
    return spec


def choose_model(root: Path, name: str) -> dict[str, Any]:
    """Choose the trained checkpoint with lowest validation relative AEPE."""
    directory = root / name
    if (directory / "selected.json").exists():
        reviewed = read(directory / "selected.json")
        if "validation_comparison" in reviewed:
            return reviewed
    spec = read(directory / "spec.json")
    if len(spec["library"]) == 1:
        result = dict(
            selector=None,
            seed=None,
            validation_epe=spec["validation_oracle_epe"],
        )
    else:
        seeds = spec.get(
            "training_seeds", read(root / "protocol.json")["training_seeds"]
        )
        values = {
            seed: read(directory / f"training/seed{seed}/summary.json")
            for seed in seeds
        }
        chosen = min(seeds, key=lambda seed: values[seed]["validation_epe"])
        result = dict(
            seed=chosen,
            selector=f"{name}/training/seed{chosen}",
            **values[chosen],
        )
    write_json(directory / "selected.json", result)
    return result


def main() -> None:
    """Dispatch offline candidate scoring or selection-agent training."""
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", choices=["score", "train"], required=True)
    p.add_argument("--jobs")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--candidates", nargs="*")
    p.add_argument("--reject-nonfinite", action="store_true")
    p.add_argument("--model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    root = args.root.resolve()
    if args.stage == "score":
        score_candidates(
            root,
            args.datasets,
            args.candidates or read(root / "eligible.json"),
            args.shard,
            args.shards,
            args.reject_nonfinite,
        )
    elif args.stage == "train":
        fit(root, args.model, args.seed)


if __name__ == "__main__":
    main()
