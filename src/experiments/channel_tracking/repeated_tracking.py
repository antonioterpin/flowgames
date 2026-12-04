"""Repeat iterative DIS tuning with one new episode per method and update."""

import argparse
import copy
import json
import signal
import time
from pathlib import Path

import numpy as np
import psutil

from experiments.channel_tracking.iterative_study import (
    build_dataset,
    choose_model,
    deployment_directory,
    read,
)
from experiments.channel_tracking.storage import write_json

from .study import Study, deployment


def split_pairs(count, cadence, stride, period=10, duration=2, gap=0.2):
    """Reserve time blocks and keep training frames away from their edges."""
    pairs = np.arange(0, count, stride)
    phase = np.remainder(pairs * cadence, period)
    validation = phase >= period - duration - 1e-10
    training = (phase >= gap - 1e-10) & (
        phase < period - duration - gap - 1e-10
    )
    return dict(
        train=pairs[training].tolist(), validation=pairs[validation].tolist()
    )


def fixed_pool(candidates, timings, budget, count):
    """Keep the random ordering and exclude configurations over budget."""
    selected = [
        row
        for row in candidates
        if row["id"] in timings and timings[row["id"]]["p95_ms"] <= budget
    ][:count]
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} candidates meet the budget")
    if (
        len({json.dumps(row["config"], sort_keys=True) for row in selected})
        != count
    ):
        raise ValueError("The candidate pool contains duplicate configurations")
    return selected


def compare_validation(rows, iteration, branch="art"):
    """Compare candidate and incumbent on exactly the same validation pairs."""
    groups = {}
    for update in (iteration - 1, iteration):
        group = [
            r
            for r in rows
            if r["branch"] == branch and r["iteration"] == update
        ]
        if not group or len({r["dataset"] for r in group}) != len(group):
            raise ValueError("Validation batches must be present and unique")
        groups[update] = {r["dataset"]: r for r in group}
    old, new = groups[iteration - 1], groups[iteration]
    if old.keys() != new.keys() or any(
        old[k]["pairs"] != new[k]["pairs"] for k in old
    ):
        raise ValueError(
            "Candidate and incumbent need identical validation pairs"
        )
    means = []
    for group in (old, new):
        values = [r["relative_aepe"] for r in group.values()]
        weights = [r["pairs"] for r in group.values()]
        if not np.isfinite(values).all() or min(weights) <= 0:
            raise ValueError("Validation errors and pair counts must be valid")
        means.append(float(np.average(values, weights=weights)))
    return dict(
        incumbent_relative_aepe=means[0],
        candidate_relative_aepe=means[1],
        accepted=means[1] < means[0],
        pairs=sum(r["pairs"] for r in old.values()),
        datasets=sorted(old),
    )


def review_update(root, iteration, branch="art"):
    """Retain the incumbent unless its replacement improves validation."""
    directory = root / f"models/{branch}/{iteration}"
    selected = read(directory / "selected.json")
    if "validation_comparison" in selected:
        return selected["validation_comparison"]
    comparison = compare_validation(
        read(root / f"audits/{iteration}.json"), iteration, branch
    )
    selected["validation_comparison"] = comparison
    if not comparison["accepted"]:
        previous = deployment_directory(
            root, f"models/{branch}/{iteration - 1}"
        )
        selected["deployment_source"] = str(
            previous.relative_to(root.resolve())
        )
    write_json(directory / "selected.json", selected)
    return comparison


class RepeatedTracking(Study):
    """Share a frozen pool while keeping each repetition's data separate."""

    @property
    def methods(self):
        """Procedures assigned to this coordinator."""
        return self.protocol.get("methods", ["fixed", "art"])

    def prepare_pool(self):
        """Require the same frozen candidate pool for every update."""
        candidates = read(self.root / "candidates.json")
        ids = [row["id"] for row in candidates]
        if (
            len(ids) != self.protocol["pool_size"]
            or len(set(ids)) != len(ids)
            or len(
                {
                    json.dumps(row["config"], sort_keys=True)
                    for row in candidates
                }
            )
            != len(ids)
        ):
            raise ValueError(
                "The study needs its declared distinct fixed candidate pool"
            )
        if read(self.root / "eligible.json") != ids:
            raise ValueError(
                "Eligibility must preserve the frozen candidate ordering"
            )

    def prepare_repetitions(self):
        """Give each repetition its own datasets and selected models."""
        studies = []
        for repeat in range(self.protocol["repetitions"]):
            folder = self.root / "repetitions" / str(repeat)
            folder.mkdir(parents=True, exist_ok=True)
            for name in (
                "candidates.json",
                "eligible.json",
                "environment.yaml",
                "base.yaml",
            ):
                source = self.root / name
                target = folder / name
                if not target.exists():
                    target.write_bytes(source.read_bytes())
                elif target.read_bytes() != source.read_bytes():
                    raise ValueError(
                        f"Frozen repetition configuration changed: {target}"
                    )
            if not (folder / "protocol.json").exists():
                write_json(folder / "protocol.json", self.protocol)
            studies.append(Study(folder))
        return studies

    def episode(self, raw, library, repeat, phase, branch=None, update=None):
        """Assign one new seed to a recording used by exactly one deployment."""
        parts = ["repetitions", str(repeat), phase]
        if update is not None:
            parts.append(str(update))
        if branch is not None:
            parts.append(branch)
        group = "/".join(parts)
        seed = self.rollout_seeds(group, [0])[0]
        return self.make_job(raw, library, seed, f"{group}/{seed}")

    def cache_recordings(self, jobs):
        """Append separate training and validation blocks from each episode."""
        names = []
        for job in jobs:
            folder = self.root / job["output"]
            parts = Path(job["output"]).parts
            study_root = self.root.joinpath(*parts[:2])
            group = Path(*parts[2:-1])
            raw = job["config"]
            task = raw["task"]
            indices = split_pairs(
                round(task["horizon"] / task["cadence"]),
                task["cadence"],
                raw["recording_stride"],
                self.protocol["validation_period_s"],
                self.protocol["validation_duration_s"],
                self.protocol["validation_gap_s"],
            )
            for split, values in indices.items():
                destination = study_root / "datasets" / group / split
                build_dataset(
                    destination, [folder], pair_indices={str(folder): values}
                )
                names.append(str(destination.relative_to(self.root)))
        return names

    def initial_models(self, studies):
        """Choose the initial DIS from one uncontrolled recording."""
        raw = copy.deepcopy(self.raw)
        raw["feedback_source"] = "none"
        raw["task"].update(
            target_speeds=[0.02],
            target_center_speed=0.02,
            target_switch_range=None,
        )
        jobs = [
            self.episode(raw, ["initial"], repeat, "initial", branch=branch)
            for repeat in range(len(studies))
            for branch in self.methods
        ]
        self.recordings(jobs, "initial-recordings")
        names = self.cache_recordings(jobs)
        self.score(names, "score-initial")
        for study in studies:
            for branch in self.methods:
                study.select(
                    0,
                    branch,
                    [f"datasets/initial/{branch}/train"],
                    [f"datasets/initial/{branch}/validation"],
                )
                choose_model(study.root, f"models/{branch}/0")

    def collect_update(self, studies, update, final=False):
        """Measure each preceding deployment before its next tuning update."""
        jobs = []
        for repeat, study in enumerate(studies):
            for branch in self.methods:
                model_update = update if final else update - 1
                raw, library = deployment(study.root, branch, model_update)
                if final:
                    raw["recording_stride"] = self.protocol[
                        "evaluation_recording_stride"
                    ]
                jobs.append(
                    self.episode(
                        raw,
                        library,
                        repeat,
                        "evaluation" if final else "collection",
                        branch=branch,
                        update=update,
                    )
                )
        self.recordings(jobs, f"{'final' if final else 'collect'}-{update}")
        return jobs

    def run_tasks(self, tasks, label):
        """Use every available GPU without overlapping workers on a device."""
        pending, running = list(tasks), {}
        slots = len(self.protocol["gpu_ids"])
        self.status(label)
        while pending or running:
            for slot in range(slots):
                if slot not in running and pending:
                    module, arguments, name = pending.pop(0)
                    running[slot] = self.launch(module, arguments, name, slot)
            for slot, worker in list(running.items()):
                code = worker.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(
                        f"{label} worker exited with status {code}"
                    )
                del running[slot]
            time.sleep(1)

    def tune_update(self, studies, update):
        """Reselect estimators and train a router on the accumulated data."""
        tasks = []
        for repeat, study in enumerate(studies):
            for branch in self.methods:
                previous = read(
                    study.root / f"models/{branch}/{update - 1}/spec.json"
                )
                train = [
                    *previous["train"],
                    f"datasets/collection/{update}/{branch}/train",
                ]
                validation = [
                    *previous["validation"],
                    f"datasets/collection/{update}/{branch}/validation",
                ]
                study.select(update, branch, train, validation)
                model = f"models/{branch}/{update}"
                if branch == "fixed":
                    choose_model(study.root, model)
                    continue
                spec_path = study.root / model / "spec.json"
                spec = read(spec_path)
                seed = (
                    self.protocol.get("training_seed_start", 0)
                    + repeat * self.protocol["updates"]
                    + update
                    - 1
                )
                spec["training_seeds"] = [seed]
                write_json(spec_path, spec)
                if (
                    len(spec["library"]) > 1
                    and not (study.root / model / "selected.json").exists()
                ):
                    tasks.append(
                        (
                            "experiments.channel_tracking.iterative_study",
                            [
                                "--root",
                                str(study.root),
                                "--stage",
                                "train",
                                "--model",
                                model,
                                "--seed",
                                str(seed),
                            ],
                            f"train-r{repeat}-u{update}",
                        )
                    )
        if "art" in self.methods:
            self.run_tasks(tasks, f"Training selectors for update {update}")
            for study in studies:
                choose_model(study.root, f"models/art/{update}")
        tasks = [
            (
                "experiments.channel_tracking.study",
                [
                    "--root",
                    str(study.root),
                    "--stage",
                    "audit",
                    "--iteration",
                    str(update),
                ],
                f"audit-r{repeat}-u{update}",
            )
            for repeat, study in enumerate(studies)
        ]
        self.run_tasks(tasks, f"Auditing update {update}")
        if self.protocol.get("require_validation_improvement"):
            for study in studies:
                for branch in self.methods:
                    review_update(study.root, update, branch)

    def run(self):
        """Run the configured repetitions and accumulated-data updates."""
        if (self.root / "state.json").exists() and read(
            self.root / "state.json"
        )["stage"] == "Complete":
            return
        self.prepare_pool()
        studies = self.prepare_repetitions()
        self.initial_models(studies)
        for update in range(1, self.protocol["updates"] + 1):
            jobs = self.collect_update(studies, update)
            names = self.cache_recordings(jobs)
            self.score(names, f"score-{update}")
            self.tune_update(studies, update)
        self.collect_update(studies, self.protocol["updates"], final=True)
        self.status("Complete")


def main():
    """Start or resume the declared repeated tracking experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    study = RepeatedTracking(args.root.resolve())

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        study.run()
    except KeyboardInterrupt:
        study.status("Stopped by user")
    except Exception as error:
        study.status("Stopped with error", error=str(error))
        raise
    finally:
        children = psutil.Process().children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        alive = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            alive = [
                p
                for p in children
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE
            ]
            if not alive:
                break
            time.sleep(0.1)
        for child in alive if children else []:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass


if __name__ == "__main__":
    main()
