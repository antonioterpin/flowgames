"""Dreamer agent launcher for dreamer_drag_control experiment."""

from __future__ import annotations

import signal
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from experiments.drag_control.common.agents.dreamer.dreamerv3.main import main
from experiments.drag_control.common.agents.dreamer.utils import input_checks
from flowgames.agents.types import AgentsConfig
from flowgames.logging import attach_console


def launch_dreamer_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Launch Dreamer training.

    This launcher is a wrapper around the Dreamer main training loop that:
    - Validates the configuration
    - Loads and merges selected Dreamer configs (e.g., size25m, flowgames)
    - Creates the appropriate gym environment
    - Runs Dreamer training

    Args:
        config: Configuration dictionary containing:
            - env_wrapper_config: FlowGames environment wrapper configuration
            - dreamer_configs: List of Dreamer config names to merge
            (e.g.,["flowgames", "size25m"])
            - logdir: Logdir template
            - total_timesteps: Total training timesteps
            - verbose: Verbosity level
            - model_save_path: Path to save trained model
            - steps: Training duration in steps (optional)
            - save_every: Checkpoint save frequency (optional)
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
            "logdir": config["logdir"],
        }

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

        # Call main() with config selections and environment configuration
        # The main function will:
        # 1. Load and merge selected Dreamer configs (e.g., flowgames, size25m)
        # 2. Set up the logdir and training checkpoint directory
        # 3. Create the world model, actor, and critic
        # 4. Use make_env with our FlowGames environment
        # 5. Run the training loop
        main(
            dreamer_config_dict,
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
