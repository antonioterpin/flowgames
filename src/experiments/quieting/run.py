"""Hydra entry point for quieting simulation data collection."""

from pathlib import Path
from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf

from .collect import collect
from .config import from_config


@hydra.main(version_base=None, config_path="configs", config_name="nominal")
def main(cfg: DictConfig) -> None:
    """Collect the configured split/teacher episodes and finish recording."""
    raw = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    study = from_config(raw)
    collect(study, Path(raw["output"]), splits=tuple(raw["collect_splits"]))


if __name__ == "__main__":
    main()
