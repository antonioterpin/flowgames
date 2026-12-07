"""Run image-feedback regulation with configurable physics and estimation."""

from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.channel_tracking.storage import local_logging

from .environment import run


@hydra.main(version_base=None, config_path="configs", config_name="tracking")
def main(cfg: DictConfig) -> None:
    """Record one independent episode per configured seed."""
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
    )
    root = Path(raw["output"])
    root.mkdir(parents=True, exist_ok=False)
    if not raw["seeds"] or len(set(raw["seeds"])) != len(raw["seeds"]):
        raise ValueError("Select a nonempty list of distinct episode seeds")
    with ExitStack() as stack:
        jobs = []
        for seed in raw["seeds"]:
            scope = f"channel_tracking.seed{seed}"
            stack.enter_context(local_logging(root / str(seed), scope))
            jobs.append(
                {
                    "seed": seed,
                    "scope": scope,
                    "directory": str((root / str(seed)).resolve()),
                }
            )
        run(raw, jobs)


if __name__ == "__main__":
    main()
