"""Run wing learning, pose search or replay with selected force objectives."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import goggles as gg
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.multielementwing_control.setup_v1.build_config import (
    build_env_config,
    build_propeller_layout,
    home_command,
)
from experiments.multielementwing_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
)
from experiments.multielementwing_control.setup_v1.configs.build_agent import (
    build_agent_process,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Topics,
)
from experiments.multielementwing_control.setup_v1.filters import (
    check_active_elements,
)
from experiments.multielementwing_control.setup_v1.forces import WingForces
from experiments.multielementwing_control.setup_v1.launcher_fns import (
    launcher_fns,
)
from experiments.multielementwing_control.setup_v1.observations import (
    resolve_observations,
)
from experiments.multielementwing_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.multielementwing_control.setup_v1.reward_fns import (
    build_reward_fns,
)
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.observations import observation_vision_config
from experiments.shared.run_storage import attach_run_storage
from flowgames.logging import attach_console
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "multielementwing_control"
_LOG_TAG: str = "multielementwing_control"
logger = gg.get_logger(
    __name__, scope="flowgames.experiments.multielementwing_control"
)


def _container(node: Any) -> dict[str, Any]:
    """A resolved Hydra section as a plain dict."""
    return cast(dict[str, Any], OmegaConf.to_container(node, resolve=True))


def build_run(cfg: DictConfig, output_dir: str) -> dict[str, Any]:
    """Build the arguments of ``run_flowgames_experiment`` from the config.

    Args:
        cfg: The composed Hydra config.
        output_dir: The run's output directory; the model and the Dreamer
            logs are written under it.

    Returns:
        The keyword arguments of :func:`run_flowgames_experiment`.
    """
    agent = cfg.agent
    active_elements = check_active_elements(cfg.active_elements)
    max_episodes = agent.max_episodes
    max_steps_per_episode = cfg.max_steps_per_episode
    for name, value in (
        ("agent.max_episodes", max_episodes),
        ("max_steps_per_episode", max_steps_per_episode),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    control_hz = cfg.control_hz
    reward_config = _container(cfg.reward)
    selection = WingForces.make(
        active_elements,
        reward_config.get("elements"),
        lift_sign=reward_config["lift_sign"],
        drag_sign=reward_config["drag_sign"],
    )
    mode = str(cfg.mode)
    reward_fns = build_reward_fns(
        agent_id=Agents.AGENT_0,
        active_elements=active_elements,
        control_hz=control_hz,
        **reward_config,
    )
    if mode not in reward_fns:
        raise ValueError(
            f"Unknown wing reward mode {mode!r}; select objective=<name>"
        )
    observations = resolve_observations(
        _container(agent), max_steps_per_episode, active_elements
    )
    vision_config = observation_vision_config(
        _container(cfg),
        names=observations.names,
        zero=observations.zero,
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
    )
    if vision_config is not None:
        observations = replace(
            observations,
            flow_shape=(
                int(vision_config["flow_height"]),
                int(vision_config["flow_width"]),
                2,
            ),
        )
    if "flow" in observations.zero:
        vision_config = None
    agents_config = build_agents_config(
        control_hz=control_hz,
        rpc_port=cfg.agent_rpc_port,
        mode=mode,
        force_selection=selection if agent.type == "beacon" else None,
        observations=observations if agent.type in {"ppo", "dreamer"} else None,
    )
    wing = _container(cfg.multielementwing)
    layout = build_propeller_layout(
        prop_ids=list(cfg.propellers.prop_ids),
        prop_speeds_rpm=list(cfg.propellers.prop_speeds_rpm),
    )
    training_run_name = (
        f"{agent.type}_multielementwing_"
        f"{main_process_timestamp(fmt='%Y%m%d_%H%M%S')}"
    )
    home_values = home_command(
        wing["home_pose"], wing["coord_min"], wing["coord_max"]
    )
    agent_process = build_agent_process(
        _container(agent),
        active_elements=active_elements,
        control_hz=control_hz,
        max_steps_per_episode=max_steps_per_episode,
        output_dir=output_dir,
        home_values=home_values,
        min_drag=reward_config["min_drag"],
        observations=observations,
    )
    process_configs = build_process_configs(
        active_elements=active_elements,
        layout=layout,
        control_hz=control_hz,
        multielementwing=wing,
        agent_process=agent_process,
        vision_config=vision_config,
    )
    env_config = build_env_config(
        training_run_name=training_run_name,
        layout=layout,
        home_values=home_values,
        reset_agent=Agents.AGENT_0 if agent.type == "beacon" else None,
        reset_pose=(
            agent_process["config"].get("action")
            if agent.type == "replay"
            else None
        ),
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        reset_settle_s=cfg.reset_settle_s,
        experiment_name=EXPERIMENT_NAME,
        observe_flow=vision_config is not None,
    )
    return {
        "experiment_name": EXPERIMENT_NAME,
        "training_run_name": training_run_name,
        "network_config": NETWORK_CONFIG,
        "process_configs": process_configs,
        "env_config": env_config,
        "launcher_fns": launcher_fns,
        "reward_fns": reward_fns,
        "agents_config": agents_config,
        "wandb_extras": {
            "agent": str(agent.type),
            "active_elements": active_elements,
            "reward_elements": list(selection.elements),
            "force_units": "mN",
            "mode": mode,
            "reward": reward_config,
            "observations": {
                "selected": list(observations.names),
                "zero": sorted(observations.zero),
                "shapes": observations.shapes,
                "elements": list(observations.forces.elements),
                "sum_forces": observations.sum_forces,
                **(
                    {"estimator": agent.estimator}
                    if "flow" in observations.names
                    else {}
                ),
            },
            "prop_ids": layout.motor_ids,
            "home_pose": wing["home_pose"],
        },
        "log_tag": _LOG_TAG,
    }


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one configured multielementwing experiment.

    Args:
        cfg: Hydra config selecting the agent and the propeller preset.
    """
    output_dir = HydraConfig.get().runtime.output_dir
    run = build_run(cfg, output_dir)
    attach_console()
    if cfg.storage.enabled:
        attach_run_storage(output_dir, experiment=EXPERIMENT_NAME)
    logger.info(
        f"[{_LOG_TAG}] agent={cfg.agent.type} "
        f"active_elements={cfg.active_elements} "
        f"episodes={cfg.agent.max_episodes} "
        f"steps={cfg.max_steps_per_episode} "
        f"props={list(cfg.propellers.prop_ids)}"
    )
    run_flowgames_experiment(**run)


if __name__ == "__main__":
    main()
