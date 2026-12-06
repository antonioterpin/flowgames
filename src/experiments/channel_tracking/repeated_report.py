"""Export tracking errors and estimator usage for every completed episode."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np

from .iterative_study import read
from .storage import write_json

logger = gg.get_logger(__name__, scope="flowgames.channel_tracking")


def summarize(root: Path) -> list[dict[str, Any]]:
    """Associate independent episodes with their deployed updates."""
    rows, usage = [], []
    for result_path in sorted(root.glob("repetitions/*/*/*/*/*/result.json")):
        result = read(result_path)
        relative = result_path.relative_to(root).parts
        _, repetition, phase, update, method, _, _ = relative
        if phase not in {"collection", "evaluation"}:
            continue
        model_update = int(update) - (phase == "collection")
        with np.load(result_path.parent / "trajectory.npz") as data:
            error = data["rms"][:, 1:].mean(axis=1)
            targets = data["target_center_speed"]
            choices = data["choice"]
        if not np.isfinite(error).all() or np.any(targets <= 0):
            raise ValueError(
                f"Invalid tracking errors or targets: {result_path}"
            )
        identity = dict(
            repetition=int(repetition),
            method=method,
            update=model_update,
            seed=result["seed"],
            phase=phase,
        )
        rows.append(
            dict(
                **identity,
                mean_rms_m_s=float(error.mean()),
                mean_relative_rms=float((error / targets).mean()),
            )
        )
        for index, candidate in enumerate(result["library"]):
            usage.append(
                dict(
                    **identity,
                    estimator=candidate,
                    fraction=float(np.mean(choices == index)),
                )
            )
    if not rows:
        raise ValueError("No completed controlled episodes")
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    for name, values in [("episodes", rows), ("usage", usage)]:
        with (output / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    groups = []
    for method in sorted({r["method"] for r in rows}):
        for update in sorted({r["update"] for r in rows}):
            values = [
                r
                for r in rows
                if r["method"] == method and r["update"] == update
            ]
            if values:
                errors = [r["mean_rms_m_s"] for r in values]
                groups.append(
                    dict(
                        method=method,
                        update=update,
                        episodes=len(values),
                        mean_rms_m_s=float(np.mean(errors)),
                        std_rms_m_s=float(np.std(errors)),
                    )
                )
    write_json(output / "tracking.json", groups)
    return groups


def main() -> None:
    """Write per-episode metrics and selection fractions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    logger.info(str(json.dumps(summarize(args.root.resolve()), indent=2)))


if __name__ == "__main__":
    main()
