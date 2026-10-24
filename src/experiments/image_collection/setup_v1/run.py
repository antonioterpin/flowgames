"""Dispatch image collection in an isolated process group."""

import hydra
from omegaconf import DictConfig

from experiments.shared.isolated_run import run_resolved_config


def dispatch(cfg: DictConfig) -> None:
    """Execute a resolved configuration with ordered teardown on interruption.

    Resolve the results root before Hydra's configuration is serialized for
    the isolated child process.

    Args:
        cfg: Hydra-composed image collection configuration.
    """
    cfg.logging.results_root = hydra.utils.to_absolute_path(
        str(cfg.logging.results_root)
    )
    run_resolved_config(
        cfg,
        run_one_module="experiments.image_collection.setup_v1.run_one",
        temp_prefix="image_collection_",
        grace_s=180.0,
        label="image_collection",
    )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Compose and dispatch one image collection experiment.

    Args:
        cfg: Hydra configuration including command-line overrides.
    """
    dispatch(cfg)


if __name__ == "__main__":
    main()
