"""Run the pinball spatial flow-tracking experiment with Dreamer."""

import os
from collections.abc import Mapping
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.flow_tracking.build_config import (
    build_env_config,
    build_process_configs,
    build_viewer_config,
)
from experiments.flow_tracking.configs.network import (
    Topics,
    build_network_config,
)
from experiments.flow_tracking.task import FlowTrackingTask, configure_tracking
from experiments.shared.agents_config import Agents, build_single_agent_config
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.launcher_fns import launcher_fns
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.run_storage import attach_run_storage
from experiments.shared.viewer import maybe_add_viewer
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME = "flow_tracking"


def build_run(config: Mapping[str, Any], *, output_dir: str) -> dict[str, Any]:
    """Compose process, network, and agent settings for tracking.

    Args:
        config: Resolved Hydra settings owned by this experiment.
        output_dir: Directory for learning logs and checkpoints.

    Returns:
        Arguments for the shared experiment lifecycle.
    """
    task = FlowTrackingTask.from_config(config)
    previous_action = "previous_action" in task.observations
    observations = []
    if task.observation_parts:
        observations.append(Topics.VISION_FLOW)
    if "motor_speeds" in task.observations:
        observations.append(Topics.MOTOR_SPEED)
    if previous_action:
        observations.append(Topics.PREVIOUS_ACTION)
    layout = build_motor_layout(
        prop_ids=list(config["propellers"]["prop_ids"]),
        prop_speeds_rpm=list(config["propellers"]["prop_speeds_rpm"]),
        cylinder_ids=list(config["cylinders"]["cylinder_ids"]),
        cylinder_max_rpm=float(config["cylinder_max_rpm"]),
    )
    training_run_name = (
        f"dreamer_flow_{main_process_timestamp('%Y%m%d_%H%M%S')}"
    )
    processes = build_process_configs(
        config,
        layout,
        output_dir=output_dir,
        observations=observations,
        previous_action=previous_action,
    )
    registry, rewards, viewer_obs, viewer_reward = maybe_add_viewer(
        (
            build_viewer_config(layout, config["viewer_views"])
            if config["viewer"]
            else None
        ),
        process_configs=processes,
        launcher_fns=launcher_fns,
        reward_fns={"flow_tracking": task},
    )
    agents = build_single_agent_config(
        topics=Topics,
        observations=observations,
        reward_spec=[Topics.VISION_FLOW_REFERENCE],
        viewer_obs_spec=viewer_obs,
        viewer_reward_key=viewer_reward,
    )
    agents = agents.update(
        agents={
            **agents.agents,
            Agents.AGENT_0: agents.agents[Agents.AGENT_0].update(
                reward_fn="flow_tracking"
            ),
        }
    )
    return dict(
        experiment_name=EXPERIMENT_NAME,
        training_run_name=training_run_name,
        network_config=build_network_config(previous_action),
        process_configs=processes,
        env_config=build_env_config(
            config,
            layout,
            training_run_name=training_run_name,
            previous_action=previous_action,
        ),
        launcher_fns=registry,
        reward_fns=rewards,
        agents_config=configure_tracking(task, processes, agents, layout),
        wandb_extras={
            "agent": "dreamer",
            "mode": "flow_tracking",
            "estimator": config["flow_estimator"],
            "n_cylinders": layout.n_cylinders,
            "n_props": layout.n_props,
        },
        log_tag=EXPERIMENT_NAME,
    )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Compose the experiment and launch it through the shared lifecycle."""
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(
        resolved, dict
    ), "The experiment config must be a mapping."
    config = cast(dict[str, Any], resolved)
    output_dir = HydraConfig.get().runtime.output_dir
    experiment = build_run(config, output_dir=output_dir)
    if config["storage"]["enabled"]:
        attach_run_storage(output_dir, experiment=EXPERIMENT_NAME)
    run_flowgames_experiment(**experiment)


if __name__ == "__main__":
    main()
