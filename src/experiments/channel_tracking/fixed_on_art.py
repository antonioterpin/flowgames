"""Tune one fixed estimator on recordings from final ART selectors."""

import argparse
import copy
from pathlib import Path

from experiments.channel_tracking.iterative_study import (
    build_dataset,
    choose_model,
    read,
)
from experiments.channel_tracking.storage import write_json

from .repeated_tracking import split_pairs
from .study import Study, deployment


def run(root: Path) -> None:
    """Pool final ART recordings, tune fixed DIS, and evaluate new episodes."""
    study = Study(root)
    source = Path(study.protocol["art_source"])
    if read(source / "state.json")["stage"] != "Complete":
        raise ValueError("The ART repetitions must be complete")
    if (source / "candidates.json").read_bytes() != (
        root / "candidates.json"
    ).read_bytes():
        raise ValueError("The candidate pool must remain unchanged")
    jobs, datasets = [], {"train": [], "validation": []}
    count = study.protocol["repetitions"]
    seeds = study.rollout_seeds("art-recordings", [0] * count)
    for repetition, seed in enumerate(seeds):
        raw, library = deployment(
            source / f"repetitions/{repetition}",
            "art",
            study.protocol["updates"],
        )
        raw["recording_stride"] = study.raw["recording_stride"]
        jobs.append(
            study.make_job(
                raw, library, seed, f"art_recordings/{repetition}/{seed}"
            )
        )
    study.recordings(jobs, "collect-art")
    for repetition, job in enumerate(jobs):
        folder = root / job["output"]
        task = job["config"]["task"]
        indices = split_pairs(
            round(task["horizon"] / task["cadence"]),
            task["cadence"],
            job["config"]["recording_stride"],
            study.protocol["validation_period_s"],
            study.protocol["validation_duration_s"],
            study.protocol["validation_gap_s"],
        )
        for split, pairs in indices.items():
            name = f"datasets/art/{repetition}/{split}"
            build_dataset(
                root / name, [folder], pair_indices={str(folder): pairs}
            )
            datasets[split].append(name)
    study.score([*datasets["train"], *datasets["validation"]], "score-art")
    study.select(0, "fixed", datasets["train"], datasets["validation"])
    choose_model(root, "models/fixed/0")
    raw, library = deployment(root, "fixed", 0)
    raw = copy.deepcopy(raw)
    raw["recording_stride"] = study.protocol["evaluation_recording_stride"]
    seeds = study.rollout_seeds("fixed-evaluation", [0] * count)
    jobs = [
        study.make_job(raw, library, seed, f"evaluation/{i}/{seed}")
        for i, seed in enumerate(seeds)
    ]
    study.recordings(jobs, "evaluate-fixed")
    write_json(
        root / "summary.json",
        dict(
            fixed=library[0],
            training_datasets=datasets["train"],
            validation_datasets=datasets["validation"],
            evaluations=[
                read(root / job["output"] / "result.json") for job in jobs
            ],
        ),
    )
    study.status("Complete")


def main() -> None:
    """Run the frozen complementary comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve())


if __name__ == "__main__":
    main()
