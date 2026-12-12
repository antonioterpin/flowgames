"""Measure synchronized full-field inference against an estimation budget."""

import argparse
import gc
import time
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np

from flowgames.vision.estimators import make_pair_estimator

from .iterative_study import read
from .storage import local_logging, write_json


def benchmark(root: Path, image_folder: Path, budget: float) -> None:
    """Measure the frozen pool on one pair and reject over-budget candidates."""
    directory = root / "timing"
    directory.mkdir(parents=True, exist_ok=True)
    pair = tuple(
        jnp.asarray(
            cv2.imread(str(image_folder / f"frame_{i}.png"), 0),
            dtype=jnp.float32,
        )
        for i in [0, 1]
    )
    with local_logging(directory, "channel_tracking.benchmark") as logger:
        for candidate in read(root / "candidates.json"):
            destination = directory / f"{candidate['id']}.json"
            if destination.exists():
                continue
            fn = make_pair_estimator(
                dict(estimator="dis_jax", config=candidate["config"]),
                (pair[0].shape[0], pair[0].shape[1]),
            )
            for _ in range(20):
                fn(*pair).block_until_ready()
            blocks = []
            for _ in range(3):
                times = []
                for _ in range(100):
                    start = time.perf_counter()
                    fn(*pair).block_until_ready()
                    times.append(1000 * (time.perf_counter() - start))
                blocks.append(
                    dict(
                        p50_ms=float(np.median(times)),
                        p95_ms=float(np.percentile(times, 95)),
                    )
                )
            maximum = max(block["p95_ms"] for block in blocks)
            result = dict(
                id=candidate["id"],
                blocks=blocks,
                p95_ms=maximum,
                qualified=maximum <= budget,
                budget_ms=budget,
                device=str(jax.devices()[0]),
                shape=list(pair[0].shape),
            )
            logger.artifact(
                result,
                step=0,
                name=f"candidate/{candidate['id']}",
                format="json",
                async_mode=False,
            )
            write_json(destination, result)
            del fn
            jax.clear_caches()
            gc.collect()
        eligible = [
            c["id"]
            for c in read(root / "candidates.json")
            if read(directory / f"{c['id']}.json")["qualified"]
        ]
        write_json(root / "eligible.json", eligible)
        logger.info(f"{len(eligible)} configurations satisfy {budget} ms")


def main() -> None:
    """Time independent-pair inference on the selected device."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=2)
    args = parser.parse_args()
    benchmark(args.root, args.images, args.budget)


if __name__ == "__main__":
    main()
