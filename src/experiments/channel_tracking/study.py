"""Compare fixed-DIS retuning and library expansion on recordings."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import goggles as gg
import jax
import numpy as np
import yaml

from experiments.channel_tracking.config import load
from experiments.channel_tracking.iterative_study import (
    CachedDataset,
    deployment_directory,
    read,
    select_updates,
    target_displacements,
)
from experiments.channel_tracking.storage import (
    local_logging,
    read_artifact,
    write_json,
)
from experiments.channel_tracking.training import load_selector

from .environment import run

logger = gg.get_logger(__name__, scope="flowgames.channel_tracking")


def collect(root, jobs_path, shard, shards):
    """Run each recording through the simulation environment."""
    groups = {}
    for job in read(root / jobs_path)[shard::shards]:
        destination = root / job["output"]
        if (destination / "result.json").exists():
            continue
        if (destination / "images/frame_0.png").exists():
            raise RuntimeError(
                f"Rollout seed {job['seed']} has an incomplete recording; "
                "reserve a new seed before retrying"
            )
        key = json.dumps(job["config"], sort_keys=True)
        groups.setdefault(key, []).append(job)
    for key, batch in groups.items():
        raw = json.loads(key)
        with ExitStack() as stack:
            jobs = []
            for job in batch:
                destination = root / job["output"]
                scope = job["output"].replace("/", ".")
                stack.enter_context(local_logging(destination, scope))
                jobs.append(
                    dict(
                        seed=job["seed"],
                        scope=scope,
                        directory=str(destination.resolve()),
                    )
                )
            run(raw, jobs)
        for job in batch:
            destination = root / job["output"]
            summary = read_artifact(destination, "summary")
            with np.load(destination / "trajectory.npz") as data:
                counts = np.bincount(
                    data["choice"].clip(0), minlength=len(job["library"])
                )
                summary.update(
                    mean_rms=float(data["rms"][:, 1:].mean()),
                    mean_aepe=(
                        float(data["aepe"].mean())
                        if np.isfinite(data["aepe"]).all()
                        else None
                    ),
                    usage=counts.tolist(),
                )
            write_json(
                destination / "result.json",
                dict(
                    **job,
                    metrics=summary,
                ),
            )


def deployment(root, branch, iteration):
    """Restore the validation-selected configuration through FlowGym."""
    directory = deployment_directory(root, f"models/{branch}/{iteration}")
    spec = read(directory / "spec.json")
    selected = read(directory / "selected.json")
    raw = yaml.safe_load((root / "environment.yaml").read_text())
    if selected["selector"] is None:
        pool = {c["id"]: c["config"] for c in read(root / "candidates.json")}
        raw["estimator"] = dict(
            estimator="dis_jax", config=pool[spec["library"][0]]
        )
    else:
        training = root / selected["selector"]
        estimator = yaml.safe_load(
            (Path(__file__).parent / "configs/estimator/art.yaml").read_text()
        )
        estimator["load_from"] = str(
            training / "checkpoints" / str(selected["best_step"])
        )
        estimator["config"]["estimators_list_path"] = str(
            training / "estimators.yaml"
        )
        raw["estimator"] = estimator
    return raw, spec["library"]


def audit(root, iteration):
    """Compare both updated estimates on every accumulated validation batch."""
    branches = read(root / "protocol.json").get("methods", ["fixed", "art"])
    models = [root / f"models/{branch}/{iteration}" for branch in branches]
    names = sorted(
        {
            name
            for directory in models
            for name in read(directory / "spec.json")["validation"]
        }
    )
    if iteration:
        models += [
            root / f"models/{branch}/{iteration - 1}" for branch in branches
        ]
    rows = []
    for requested in models:
        model_iteration = int(requested.name)
        directory = deployment_directory(root, requested)
        spec = read(directory / "spec.json")
        selected = read(directory / "selected.json")
        selector = None
        if selected["selector"]:
            selector, _ = load_selector(
                load(directory / "config.yaml"), root / selected["selector"]
            )
        for name in names:
            dataset = CachedDataset(root, [name], spec["library"])
            choices = np.zeros(len(dataset.errors), dtype=np.int32)
            if selector is not None:
                for i in range(len(choices)):
                    pair = dataset.pairs([i])[0]
                    choices[i] = int(selector(pair[0], pair[1]))
            errors = dataset.errors[np.arange(len(choices)), choices]
            scales = (
                target_displacements(root, [name])
                if spec.get("error_normalization") == "target_displacement"
                else np.ones(len(errors))
            )
            pair_output = (
                root
                / "audits"
                / "pairs"
                / str(model_iteration)
                / spec["branch"]
                / Path(name.removeprefix("datasets/")).with_suffix(".npz")
            )
            pair_output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                pair_output,
                choice=choices,
                aepe=errors,
                oracle_aepe=dataset.errors.min(axis=1),
                error_scale=scales,
            )
            rows.append(
                dict(
                    iteration=model_iteration,
                    source_iteration=spec["iteration"],
                    audit_iteration=iteration,
                    branch=spec["branch"],
                    dataset=name,
                    pairs=len(errors),
                    aepe=float(errors.mean()),
                    oracle_aepe=float(dataset.errors.min(axis=1).mean()),
                    relative_aepe=float((errors / scales).mean()),
                    relative_oracle_aepe=float(
                        (dataset.errors.min(axis=1) / scales).mean()
                    ),
                    usage=np.bincount(
                        choices, minlength=len(spec["library"])
                    ).tolist(),
                )
            )
        del selector
        jax.clear_caches()
    write_json(root / f"audits/{iteration}.json", rows)


class Study:
    """Resume frozen collection, tuning, and evaluation stages."""

    def __init__(self, root):
        """Load the frozen protocol and resume existing outputs."""
        self.root = root.resolve()
        self.protocol = read(root / "protocol.json")
        self.raw = yaml.safe_load((root / "environment.yaml").read_text())
        for name in ("logs", "jobs", "audits", "site"):
            (root / name).mkdir(exist_ok=True)

    def status(self, stage, **details):
        """Publish the active stage for inspection."""
        value = dict(stage=stage, updated=time.time(), **details)
        write_json(self.root / "state.json", value)
        logger.info(str(json.dumps(value)))

    def rollout_seeds(self, name, configured):
        """Reserve unique consecutive seeds for a recording batch."""
        policy = self.protocol.get("rollout_seed_policy", "configured")
        if policy == "configured":
            return list(configured)
        if policy != "unique_sequential":
            raise ValueError(f"Unknown rollout seed policy: {policy}")
        if self.protocol.get("reuse_identical_fixed_evaluations", False):
            raise ValueError("Unique rollout seeds cannot reuse evaluations")
        path = Path(
            self.protocol.get(
                "rollout_seed_registry", self.root / "rollout_seeds.json"
            )
        ).resolve()
        namespace = self.protocol.get("rollout_seed_namespace", "")
        name = f"{namespace}/{name}" if namespace else name
        first = self.protocol.get("rollout_seed_start", 0)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = (
                read(path)
                if path.exists()
                else dict(first_seed=first, next_seed=first, batches={})
            )
            allocated = [
                seed for seeds in ledger["batches"].values() for seed in seeds
            ]
            if sorted(allocated) != list(range(first, ledger["next_seed"])):
                raise ValueError(
                    "Rollout seed ledger has repeated or missing seeds"
                )
            batches = ledger["batches"]
            if name in batches:
                if len(batches[name]) != len(configured):
                    raise ValueError(
                        "A reserved batch cannot change its rollout count"
                    )
                return list(batches[name])
            seeds = list(
                range(
                    ledger["next_seed"], ledger["next_seed"] + len(configured)
                )
            )
            batches[name] = seeds
            ledger["next_seed"] += len(seeds)
            write_json(path, ledger)
            return seeds

    def launch(self, module, args, label, gpu, cpus=None):
        """Start one worker with a dedicated GPU and recording scope."""
        devices = self.protocol.get("gpu_ids", [0, 1, 2, 3])
        device = devices[gpu % len(devices)]
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES=str(device),
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            GOGGLES_SOCKET=f"/tmp/{self.root.name}-{label}-{gpu}.sock",
        )
        command = [
            sys.executable,
            "-m",
            module,
            "--root",
            str(self.root),
            *args,
        ]
        if cpus:
            command = [
                "taskset",
                "--cpu-list",
                ",".join(map(str, cpus)),
                *command,
            ]
        with (self.root / f"logs/{label}-{gpu}.log").open("a") as log:
            return subprocess.Popen(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    def wait(self, processes, label):
        """Wait for all workers and stop the study if a worker fails."""
        write_json(
            self.root / f"jobs/{label}_pids.json", [p.pid for p in processes]
        )
        while any(p.poll() is None for p in processes):
            time.sleep(5)
        if any(p.returncode for p in processes):
            raise RuntimeError(
                f"{label} failed: {[p.returncode for p in processes]}"
            )

    def stage(self, stage, args, label):
        """Distribute independent recordings or candidates across GPUs."""
        self.status(label)
        module = (
            "experiments.channel_tracking.study"
            if stage == "collect"
            else "experiments.channel_tracking.iterative_study"
        )
        workers = (
            self.protocol.get("collection_workers", 4)
            if stage == "collect"
            else len(self.protocol.get("gpu_ids", [0, 1, 2, 3]))
        )
        if stage == "collect":
            workers = min(workers, len(read(self.root / args[1])))
        available_cpus = sorted(os.sched_getaffinity(0))
        if stage == "collect":
            workers = min(workers, len(available_cpus))
        width = max(1, len(available_cpus) // workers)
        jobs = [
            self.launch(
                module,
                [
                    "--stage",
                    stage,
                    *args,
                    "--shard",
                    str(shard),
                    "--shards",
                    str(workers),
                ],
                f"{label}-worker{shard}",
                shard,
                cpus=(
                    available_cpus[shard * width : (shard + 1) * width]
                    if stage == "collect"
                    else None
                ),
            )
            for shard in range(workers)
        ]
        self.wait(jobs, label)

    def recordings(self, jobs, label):
        """Save and execute the recording jobs."""
        write_json(self.root / f"jobs/{label}.json", jobs)
        self.stage("collect", ["--jobs", f"jobs/{label}.json"], label)

    def score(self, names, label):
        """Cache each candidate's AEPE on the newly collected pairs."""
        self.stage("score", ["--datasets", *names], label)

    def make_job(self, raw, library, seed, output):
        """Associate an episode seed with its configuration and destination."""
        return dict(config=raw, library=library, seed=seed, output=output)

    def select(self, iteration, branch, training, validation):
        """Preserve completed tuning decisions when resuming the study."""
        directory = self.root / f"models/{branch}/{iteration}"
        if (directory / "selected.json").exists():
            spec = read(directory / "spec.json")
            if spec["train"] != training or spec["validation"] != validation:
                raise ValueError("Completed model has different datasets")
            return
        select_updates(self.root, iteration, branch, training, validation)


def main():
    """Dispatch a study or a collection/validation worker."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=["collect", "audit"], required=True)
    parser.add_argument("--jobs")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "collect":
        collect(root, args.jobs, args.shard, args.shards)
    elif args.stage == "audit":
        audit(root, args.iteration)


if __name__ == "__main__":
    main()
