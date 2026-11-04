"""Collect, train, evaluate and export the quieting experiment.

Run from the repository root with:
    uv run python -m experiments.quieting.pipeline --stage all
"""

import argparse
from pathlib import Path
from typing import Any

import goggles as gg

from .artifacts import prepare_run, read_episode
from .campaign import local_logging, run_episode
from .config import Study, load_study
from .episode import BASELINES
from .metrics import summarize
from .recording import SCOPE
from .training import (
    Dataset,
    select_seed,
    selected_checkpoint,
    train,
)

HERE = Path(__file__).resolve().parent


def report(
    study: Study,
    root: Path,
    *,
    run_identity: str,
    logger: gg.GogglesLogger,
) -> dict[str, Any]:
    """Export paired closed-loop results and ART of PIV seed intervals.

    Args:
        study: Expected episode and training seeds.
        root: Completed run directory.
        run_identity: Expected campaign identity.
        logger: Caller-configured destination for the report artifact.

    Returns:
        Machine-readable results with signed percentage-point differences.
    """
    names = [*BASELINES, *(f"art{seed}" for seed in study.training.seeds)]
    selected = f"art{select_seed(study, root)}"
    checkpoints = {
        f"art{seed}": selected_checkpoint(
            study, root / "training" / f"seed{seed}"
        )[1]
        for seed in study.training.seeds
    }
    records = {}
    for name in names:
        records[name] = []
        for seed in study.splits["test"]:
            path = root / "evaluation" / f"{seed}-{name}"
            summary = read_episode(
                path,
                run_identity,
                seed,
                name,
                checkpoint=checkpoints.get(name),
                save_fields=seed == study.splits["test"][0]
                and name == selected,
            )
            records[name].append(summary["metrics"])
    per_method = summarize(records)
    art = [per_method[f"art{seed}"] for seed in study.training.seeds]
    interval_keys = (
        "cost_delta_pp",
        "usable_delta_pp",
        "settled",
        "lower_cost_episodes",
    )
    methods = {name: per_method[name] for name in BASELINES}
    methods["art_of_piv"] = {
        key: [min(row[key] for row in art), max(row[key] for row in art)]
        for key in interval_keys
    }
    result = {
        "schema_version": 1,
        "key": "quieting",
        "episode_seeds": list(study.splits["test"]),
        "router_seeds": list(study.training.seeds),
        "methods": methods,
        "per_router_seed": {
            str(seed): per_method[f"art{seed}"] for seed in study.training.seeds
        },
        "numbers": {
            f"art_{key}_{bound}": {
                "value": methods["art_of_piv"][key][i],
                "format": "pp2",
            }
            for key in ("cost_delta_pp", "usable_delta_pp")
            for i, bound in enumerate(("min", "max"))
        },
    }
    logger.artifact(
        result, step=0, name="results", format="json", async_mode=False
    )
    return result


def run(
    study: Study, root: Path, stage: str, shard: int = 0, shards: int = 1
) -> dict[str, Any]:
    """Execute a restartable stage using the same resolved study throughout.

    Args:
        study: Experiment configuration.
        root: Persistent output directory.
        stage: collect, train, evaluate, report or all.
        shard: Zero-based episode/training-seed partition.
        shards: Number of nonoverlapping worker partitions.

    Returns:
        Results when reporting, otherwise an empty mapping.

    Raises:
        ValueError: If the stage or worker partition is invalid.
    """
    if stage not in ("collect", "train", "evaluate", "report", "all"):
        raise ValueError(f"Unknown pipeline stage: {stage}")
    if not 0 <= shard < shards or (shards != 1 and stage in ("all", "report")):
        raise ValueError(
            "Use separate stages for sharded work; report with one worker"
        )
    root = root.resolve()
    with local_logging(root, f"{SCOPE}.metadata") as logger:
        identity = prepare_run(study, root, logger=logger)
    if stage in ("collect", "all"):
        for split in ("train", "validation"):
            for seed in study.splits[split][shard::shards]:
                for method in study.teachers:
                    path = root / "data" / split / f"{seed}-{method}"
                    run_episode(
                        study,
                        method,
                        seed,
                        path,
                        identity,
                        save_images=True,
                    )
                    with local_logging(root, f"{SCOPE}.metadata") as logger:
                        logger.info(f"Collected {split}/{seed}-{method}")
    if stage in ("train", "all"):
        training, validation = (
            Dataset(study, root, split, identity)
            for split in ("train", "validation")
        )
        for seed in study.training.seeds[shard::shards]:
            directory = root / "training" / f"seed{seed}"
            with local_logging(
                directory, f"{SCOPE}.training.seed{seed}"
            ) as logger:
                train(
                    study, training, validation, seed, directory, logger=logger
                )
    if stage in ("evaluate", "all"):
        selected = f"art{select_seed(study, root)}"
        selectors = {
            f"art{seed}": (
                root / "training" / f"seed{seed}",
                selected_checkpoint(study, root / "training" / f"seed{seed}")[
                    1
                ],
            )
            for seed in study.training.seeds
        }
        for seed in study.splits["test"][shard::shards]:
            for method in [*BASELINES, *selectors]:
                selector, checkpoint = selectors.get(method, (None, None))
                run_episode(
                    study,
                    method,
                    seed,
                    root / "evaluation" / f"{seed}-{method}",
                    identity,
                    selector=selector,
                    checkpoint=checkpoint,
                    save_fields=seed == study.splits["test"][0]
                    and method == selected,
                )
                with local_logging(root, f"{SCOPE}.metadata") as logger:
                    logger.info(f"Evaluated {seed}-{method}")
    if stage in ("report", "all"):
        with local_logging(root, f"{SCOPE}.metadata") as logger:
            return report(study, root, run_identity=identity, logger=logger)
    return {}


def main() -> None:
    """Run one stage or the full quieting pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "configs/nominal.yaml"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/quieting/nominal")
    )
    parser.add_argument(
        "--stage",
        choices=("collect", "train", "evaluate", "report", "all"),
        default="all",
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    run(
        load_study(args.config),
        args.output,
        args.stage,
        args.shard,
        args.shards,
    )


if __name__ == "__main__":
    main()
