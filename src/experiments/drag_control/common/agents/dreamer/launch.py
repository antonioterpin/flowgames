"""Dreamer agent launcher for dreamer_drag_control experiment."""

from __future__ import annotations

import signal
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from experiments.drag_control.common.agents.dreamer import runner
from experiments.drag_control.common.agents.dreamer.utils import input_checks
from flowgames.agents.types import AgentsConfig
from flowgames.logging import attach_console


def launch_dreamer_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch Dreamer training.

    This launcher validates the configuration, resolves the Dreamer config
    from the selected blocks (see ``runner.build_config``), and runs the
    fork's parallel training on the FlowGames environment.

    Args:
        config: Configuration dictionary containing:
            - env_wrapper_config: FlowGames environment wrapper configuration
            - dreamer_configs: List of Dreamer config names to merge
            (e.g.,["flowgames", "size25m"])
            - dreamer_overrides: Dotted Dreamer config keys applied last
            (optional)
            - logdir: Logdir template
            - total_timesteps: Total training timesteps
            - verbose: Verbosity level
            - model_save_path: Path to save trained model
            - steps: Training duration in steps (optional)
            - save_every: Checkpoint save frequency (optional)
            - model_load_path: Checkpoint to resume from (optional)
        agents_config: FlowGames agents configuration
        network_config: FlowGames network configuration
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    input_checks(config)

    attach_console()

    logger = gg.get_logger(
        "flowgames.experiments.dreamer_drag_control",
        scope="flowgames.experiments.dreamer_drag_control",
        with_metrics=True,
    )

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]

    try:
        logger.info("Starting Dreamer drag control training...")
        logger.info(
            f"Environment: FlowGames (agent={env_wrapper_config['agent_id']})"
        )
        logger.info(f"Dreamer configs: {config['dreamer_configs']}")
        logger.info(f"Logdir template: {config['logdir']}")

        # Extract Dreamer config selections and environment configs
        dreamer_config_dict = {
            "dreamer_configs": config["dreamer_configs"],
            "dreamer_overrides": config.get("dreamer_overrides") or {},
            "logdir": config["logdir"],
        }
        if dreamer_config_dict["dreamer_overrides"]:
            logger.info(
                f"Dreamer overrides: {dreamer_config_dict['dreamer_overrides']}"
            )

        # Pass steps limit if provided (for limited episode runs on real
        # hardware)
        if "steps" in config:
            dreamer_config_dict["steps"] = config["steps"]
            logger.info(f"Training will run for {config['steps']} steps")

        # Pass save_every if provided (to control checkpoint frequency)
        if "save_every" in config:
            dreamer_config_dict["save_every"] = config["save_every"]
            logger.info(f"Checkpoint save_every set to {config['save_every']}")

        # Resume from a previous run's checkpoint when requested.
        if config.get("model_load_path"):
            dreamer_config_dict["from_checkpoint"] = config["model_load_path"]
            logger.info(f"Resuming from checkpoint {config['model_load_path']}")

        dreamer_config = runner.build_config(dreamer_config_dict)
        logger.info(f"Dreamer logdir: {dreamer_config.logdir}")
        runner.run(
            dreamer_config,
            env_wrapper_config,
            agents_config,
            network_config,
        )

        logger.info("Dreamer drag control training completed successfully!")

    except Exception as e:
        logger.error(
            f"Error during training: {type(e).__name__}: {e}", exc_info=True
        )
        raise
