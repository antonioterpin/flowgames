"""One-factor task sensitivity and rescoring of unchanged trajectories."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import goggles as gg
import jax
import numpy as np

from .artifacts import digest, prepare_run, read_episode
from .campaign import local_logging, run_episode
from .config import Study, load_study
from .episode import BASELINES
from .metrics import score, summarize
from .recording import SCOPE, read_trajectory
from .storage import read_artifact
from .training import select_seed, selected_checkpoint

HERE = Path(__file__).resolve().parent
METHODS = {
    "original": (*BASELINES, "window_oracle", "uncontrolled"),
    "screen": ("reference", "whole_frame_oracle"),
}


def _record_suite(
    study: Study,
    suite: dict[str, Any],
    root: Path,
    *,
    logger: gg.GogglesLogger,
) -> None:
    payload = {"study": asdict(study), "suite": suite}
    try:
        existing = read_artifact(root, "suite")
    except FileNotFoundError:
        logger.artifact(
            payload, step=0, name="suite", format="json", async_mode=False
        )
        return
    if digest(existing) != digest(payload):
        raise ValueError(f"Sensitivity settings changed: {root}")


def configure(study: Study, parameter: str, value: float | int) -> Study:
    """Apply one declared parameter change without changing physical units.

    Args:
        study: Nominal study.
        parameter: Dotted task, controller or camera field.
        value: Numerical intervention.

    Returns:
        Independent case configuration.

    Raises:
        ValueError: If the parameter path is not an experiment setting.
    """
    parts = parameter.split(".")
    if parts[0] not in ("task", "controller", "camera") or len(parts) not in (
        2,
        3,
    ):
        raise ValueError(f"Unsupported sensitivity parameter: {parameter}")
    section = getattr(study, parts[0])
    if parameter == "task.window_width":
        return replace(
            study,
            task=replace(
                study.task,
                window_width=float(value),
                normalization_width=study.task.normalization_width
                or study.task.window_width,
                feedback_width=study.task.feedback_width
                or study.task.window_width,
            ),
        )
    replacement: Any = value
    if len(parts) == 3:
        if parts[:2] != ["controller", "bounds"] or parts[2] not in ("0", "1"):
            raise ValueError(f"Unsupported sensitivity parameter: {parameter}")
        bounds = list(section.bounds)
        bounds[int(parts[2])] = value
        replacement = tuple(bounds)
    return replace(
        study, **{parts[0]: replace(section, **{parts[1]: replacement})}
    )


def run_cases(
    study: Study,
    suite: dict[str, Any],
    root: Path,
    phase: str,
    *,
    shard: int = 0,
    shards: int = 1,
) -> dict[str, Any]:
    """Run paired baselines and the whole-frame oracle for each intervention.

    Args:
        study: Nominal physical task and fixed estimator library.
        suite: Sensitivity YAML contents.
        root: Output directory for the phase.
        phase: original or screen.
        shard: Zero-based case partition.
        shards: Number of workers partitioning cases.

    Returns:
        Completed case summaries for this worker.

    Raises:
        ValueError: If the phase or worker partition is invalid.
    """
    if phase not in METHODS or not 0 <= shard < shards:
        raise ValueError("Invalid sensitivity phase or worker partition")
    with local_logging(root, f"{SCOPE}.metadata") as logger:
        _record_suite(study, suite, root, logger=logger)
    seeds = tuple(suite[f"{phase}_seeds"])
    cases = [("nominal", study, None, None)]
    methods = METHODS[phase]
    for parameter, values in suite.get(phase, {}).items():
        for value in values:
            cases.append(
                (
                    f"{parameter}-{value}",
                    configure(study, parameter, value),
                    parameter,
                    value,
                )
            )
    results = {}
    for name, configuration, parameter, value in cases[shard::shards]:
        directory = root / phase / name
        case = replace(
            configuration, splits={**configuration.splits, "test": seeds}
        )
        with local_logging(directory, f"{SCOPE}.metadata") as logger:
            identity = prepare_run(case, directory, logger=logger)
        records: dict[str, list[dict[str, Any]]] = {
            method: [] for method in methods
        }
        diagnostics = []
        result: dict[str, Any] = {
            "parameter": parameter,
            "value": value,
            "seeds": list(seeds),
        }
        try:
            for seed in seeds:
                for method in methods:
                    record = run_episode(
                        case,
                        method,
                        seed,
                        directory / f"{seed}-{method}",
                        identity,
                    )
                    records[method].append(record["metrics"])
                    diagnostics.append(
                        {"seed": seed, "method": method, **record["numerics"]}
                    )
            result["methods"] = summarize(records)
            result["numerics"] = diagnostics
            resolved = all(
                row["divergence"] < suite["max_divergence"]
                and row["enstrophy_tail"] < suite["max_enstrophy_tail"]
                for row in diagnostics
            )
            result["status"] = "complete" if resolved else "unresolved"
        except FloatingPointError as error:
            result.update(status="nonfinite", error=str(error))
        with local_logging(directory, f"{SCOPE}.metadata") as logger:
            logger.artifact(
                result, step=0, name="results", format="json", async_mode=False
            )
        results[name] = result
        print(f"{phase}/{name}: {result['status']}", flush=True)
        jax.clear_caches()
    return results


def rescore(
    study: Study,
    suite: dict[str, Any],
    source: Path,
    output: Path,
    *,
    original: bool = False,
) -> dict[str, Any]:
    """Vary scoring parameters on stored own-loop trajectories.

    Args:
        study: Configuration that generated the source trajectories.
        suite: Declared scoring ranges.
        source: Completed nominal run directory.
        output: Destination Goggles log directory.
        original: Rescore sensitivity baselines instead of ART evaluation.

    Returns:
        Paired outcomes for each scoring intervention.

    Raises:
        ValueError: If a rescoring horizon exceeds the recorded trajectory.
    """
    with local_logging(output, f"{SCOPE}.metadata") as logger:
        _record_suite(study, suite, output, logger=logger)
    if original:
        study = replace(
            study,
            splits={**study.splits, "test": tuple(suite["original_seeds"])},
        )
    with local_logging(source, f"{SCOPE}.metadata") as logger:
        identity = prepare_run(study, source, logger=logger)
    checkpoints = (
        {}
        if original
        else {
            f"art{seed}": selected_checkpoint(
                study, source / "training" / f"seed{seed}"
            )[1]
            for seed in study.training.seeds
        }
    )
    methods = METHODS["screen"] if original else (*BASELINES, *checkpoints)
    selected = None if original else f"art{select_seed(study, source)}"
    trajectories = {}
    for method in methods:
        trajectories[method] = []
        for seed in study.splits["test"]:
            parent = source if original else source / "evaluation"
            directory = parent / f"{seed}-{method}"
            read_episode(
                directory,
                identity,
                seed,
                method,
                checkpoint=checkpoints.get(method),
                save_fields=seed == study.splits["test"][0]
                and method == selected,
            )
            data = read_trajectory(directory)
            trajectories[method].append((data["rms"], data["commands"]))
    results = {}
    for parameter, values in suite["rescore"].items():
        for value in values:
            objective = (
                study.objective
                if parameter == "horizon"
                else replace(study.objective, **{parameter: value})
            )
            horizon = (
                float(value) if parameter == "horizon" else study.task.horizon
            )
            intervals = round(horizon / study.task.cadence)
            if (
                intervals > study.task.intervals
                or intervals < 1
                or not np.isclose(intervals * study.task.cadence, horizon)
            ):
                raise ValueError(
                    "Rescoring horizon must fit whole recorded intervals"
                )
            records: dict[str, list[dict[str, Any]]] = {
                method: [] for method in methods
            }
            for method in methods:
                for rms, commands in trajectories[method]:
                    result = score(
                        rms[:intervals],
                        commands[:intervals],
                        study.task.dt,
                        np.asarray(study.controller.bounds),
                        objective,
                    )
                    records[method].append(result)
            results[f"{parameter}-{value}"] = summarize(records)
    with local_logging(output, f"{SCOPE}.metadata") as logger:
        logger.artifact(
            results, step=0, name="rescored", format="json", async_mode=False
        )
    return results


def main() -> None:
    """Run a sensitivity phase or rescore completed trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*METHODS, "rescore"))
    parser.add_argument(
        "--config", type=Path, default=HERE / "configs/nominal.yaml"
    )
    parser.add_argument(
        "--suite", type=Path, default=HERE / "configs/sensitivity.yaml"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/quieting/sensitivity")
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    study = load_study(args.config)
    suite = dict(gg.load_configuration(str(args.suite)))
    if args.phase == "rescore":
        source = args.source or (
            args.output / "original/nominal"
            if args.original
            else Path("results/quieting/nominal")
        )
        rescore(
            study,
            suite,
            source,
            args.output,
            original=args.original,
        )
    else:
        run_cases(
            study,
            suite,
            args.output,
            args.phase,
            shard=args.shard,
            shards=args.shards,
        )


if __name__ == "__main__":
    main()
