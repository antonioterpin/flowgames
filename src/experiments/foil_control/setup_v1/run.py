r"""Hydra entry point for the foil_control experiment (setup_v1).

The agent is selected with the ``agent=`` group: each preset in
``configs/agent/`` names its agent's type and settings.

Usage:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.run agent=static
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import goggles as gg

from flowgames.logging import attach_console

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.foil_control.setup_v1.build_config import build_env_config
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_ldmax_analysis_agent_config,
    build_pose_replay_config,
    build_ppo_agent_config,
    build_repeatability_agent_config,
    build_static_agent_config,
    build_unsteady_search_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import reward_fns
from experiments.shared.composition import load_shared_config
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.run_storage import attach_run_storage
from experiments.shared.sim_channel import maybe_start_channel
from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.agents.types import AgentsConfig
from flowgames.utils import main_process_timestamp

progress = gg.get_logger(__name__, scope="flowgames.experiments")

EXPERIMENT_NAME: str = "foil_control"
_LOG_TAG: str = "foil_control"


_EPISODE_PER_POSE_AGENTS = frozenset({"ldmax_analysis", "unsteady_search"})

# Run configuration keys excluded from the BEACON solver settings.
_BEACON_RUN_KEYS: frozenset[str] = frozenset(
    {"type", "max_episodes", "objective"}
)


_LDMAX_ANALYSIS_RUN_KEYS = frozenset({"type", "warm_start", "max_episodes"})
# The unsteady search preset's keys that set up the run; the rest go to
# BEACON.
_UNSTEADY_SEARCH_RUN_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "reject_deg",
        "max_episodes",
        "average_readings",
        "window_readings",
    }
)


@dataclass(frozen=True)
class FoilRun:
    """Everything a foil_control run hands the environment.

    Attributes:
        training_run_name: The run's name, its agent and start time.
        process_configs: The foil, the load cell and the agent.
        env_config: The environment's config.
        agents_config: The agent's observations and reward.
        wandb_extras: Agent, reward mode and actuator settings for W&B.
        store_locally: Whether the run keeps its log, every event, in its
            output folder's ``log.jsonl``.
    """

    training_run_name: str
    process_configs: dict[str, dict[str, Any]]
    env_config: dict[str, Any]
    agents_config: AgentsConfig
    wandb_extras: dict[str, Any]
    store_locally: bool


def _agent_config(  # noqa: PLR0911 - one return per supported agent type
    agent: Mapping[str, Any],
    *,
    max_steps_per_episode: int,
    output_dir: str,
    obs_polling_freq: float,
    foil_config: Mapping[str, Any],
) -> dict[str, Any]:
    """The agent's process config, from its preset.

    Args:
        agent: The run config's ``agent`` section.
        max_steps_per_episode: Steps per episode.
        output_dir: The run's output folder.
        obs_polling_freq: Configured observation polling rate.
        foil_config: Resolved actuator settings shared with the foil node.

    Returns:
        The agent's process config.

    Raises:
        ValueError: On an agent type the experiment does not build.
    """
    agent_type = str(agent["type"])
    if agent_type == "ppo":
        load_model = agent.get("load_model")
        return build_ppo_agent_config(
            obs_polling_freq=obs_polling_freq,
            max_episodes=int(agent["max_episodes"]),
            max_steps_per_episode=max_steps_per_episode,
            train_epochs_per_episode=int(agent["train_epochs_per_episode"]),
            train_batch_size=int(agent["train_batch_size"]),
            model_save_path=os.path.join(output_dir, "model"),
            model_load_path=None if load_model is None else str(load_model),
            eval_only=bool(agent.get("eval", False)),
        )
    if agent_type == "dreamer":
        load_model = agent.get("load_model")
        return build_dreamer_agent_config(
            obs_polling_freq=obs_polling_freq,
            max_episodes=int(agent["max_episodes"]),
            max_steps_per_episode=max_steps_per_episode,
            logdir=os.path.join(output_dir, "logs"),
            dreamer_configs=[str(name) for name in agent["dreamer_configs"]],
            dreamer_overrides=dict(agent.get("dreamer_overrides") or {}),
            model_load_path=None if load_model is None else str(load_model),
        )
    if agent_type == "static":
        return build_static_agent_config(
            obs_polling_freq=obs_polling_freq,
            pose_deg=[float(angle) for angle in agent["pose_deg"]],
            foil_config=foil_config,
        )
    if agent_type == "beacon":
        return build_beacon_agent_config(
            obs_polling_freq=obs_polling_freq,
            foil_config=foil_config,
            artifacts_dir=output_dir,
            objective=agent.get("objective"),
            beacon={
                k: v for k, v in agent.items() if k not in _BEACON_RUN_KEYS
            },
        )
    if agent_type == "replay":
        if "beacon_run" in agent:
            beacon_run = agent["beacon_run"]
            if beacon_run is None:
                raise ValueError("agent.beacon_run must name a measured run")
            return build_repeatability_agent_config(
                beacon_run=str(beacon_run),
                foil_config=foil_config,
                obs_polling_freq=obs_polling_freq,
            )
        return build_pose_replay_config(
            obs_polling_freq=obs_polling_freq,
            pose_deg=[float(angle) for angle in agent["pose_deg"]],
            foil_config=foil_config,
        )
    if agent_type == "ldmax_analysis":
        return _ldmax_analysis_config(
            agent, output_dir, foil_config, obs_polling_freq
        )
    if agent_type == "unsteady_search":
        return _unsteady_search_config(
            agent,
            output_dir,
            foil_config,
            obs_polling_freq,
        )
    raise ValueError(
        f"Unknown agent type {agent_type!r}; foil_control builds 'ppo', "
        "'dreamer', 'beacon', 'static', 'replay', "
        "'ldmax_analysis' and 'unsteady_search'."
    )


def _unsteady_search_config(
    agent: Mapping[str, Any],
    output_dir: str,
    foil_config: Mapping[str, Any],
    obs_polling_freq: float,
) -> dict[str, Any]:
    """The config of an agent that measures one pose per episode.

    Args:
        agent: The run config's ``agent`` section: the L/D analysis's or
            the unsteady search's.
        output_dir: The run's output folder, where its files go.
        foil_config: Resolved actuator configuration.
        obs_polling_freq: Observation polling rate.

    Returns:
        The agent's process config.
    """
    return build_unsteady_search_agent_config(
        reject_deg=float(agent["reject_deg"]),
        foil_config=foil_config,
        obs_polling_freq=obs_polling_freq,
        artifacts_dir=output_dir,
        log_path=os.path.join(output_dir, "log.jsonl"),
        average_readings=int(agent["average_readings"]),
        window_readings=int(agent["window_readings"]),
        beacon={
            k: v for k, v in agent.items() if k not in _UNSTEADY_SEARCH_RUN_KEYS
        },
    )


def _ldmax_analysis_config(
    agent: Mapping[str, Any],
    output_dir: str,
    foil_config: Mapping[str, Any],
    obs_polling_freq: float,
) -> dict[str, Any]:
    """The L/D analysis's config, its files in the run's own folder.

    Args:
        agent: The run config's ``agent`` section.
        output_dir: The run's output folder.
        foil_config: Resolved actuator settings.
        obs_polling_freq: Configured polling rate.

    Returns:
        The analysis's process config.

    Raises:
        ValueError: If no warm start is named.
    """
    warm_start = agent.get("warm_start")
    if warm_start is None:
        raise ValueError(
            "agent=ldmax_analysis needs agent.warm_start=<an earlier L/D "
            "search's output folder>, whose trials BEACON starts from."
        )
    return build_ldmax_analysis_agent_config(
        warm_start=str(warm_start),
        foil_config=foil_config,
        obs_polling_freq=obs_polling_freq,
        artifacts_dir=output_dir,
        beacon={
            k: v for k, v in agent.items() if k not in _LDMAX_ANALYSIS_RUN_KEYS
        },
    )


def build_run(config: Mapping[str, Any], *, output_dir: str) -> FoilRun:
    """Build everything a run hands the environment, starting nothing.

    Args:
        config: The resolved run config.
        output_dir: The run's output folder.

    Returns:
        The run's processes, environment config, agents config, W&B
        identity and whether it stores its log locally.

    Raises:
        ValueError: If the actuator configuration is invalid.
    """
    agent = config["agent"]
    agent_type = str(agent["type"])
    if agent_type == "unsteady_search" and not config["storage"]["enabled"]:
        raise ValueError("unsteady_search requires storage.enabled=true")
    mode = str(config["mode"])
    max_episodes = int(agent["max_episodes"])
    max_steps_per_episode = int(config["max_steps_per_episode"])
    timestamp = main_process_timestamp(fmt="%Y%m%d_%H%M%S")
    training_run_name = f"{agent_type}_foil_{timestamp}"
    foil_config = load_shared_config(
        "kstx06plus", overrides=config.get("foil", {})
    )
    foil = ActuatorConfigKstx06Plus.from_config(foil_config)
    load_cell_config = load_shared_config(
        "load_cell", overrides=config.get("load_cell", {})
    )
    propeller_config = load_shared_config(
        "myactuator", overrides=config["propellers"].get("actuator", {})
    )
    obs_polling_freq = float(config["obs_polling_freq"])

    agent_config = _agent_config(
        agent,
        max_steps_per_episode=max_steps_per_episode,
        output_dir=output_dir,
        obs_polling_freq=obs_polling_freq,
        foil_config=foil_config,
    )
    if agent_type == "beacon":
        max_episodes = int(agent["budget"])
    reset_home = agent_type not in _EPISODE_PER_POSE_AGENTS
    reset_settle_s = float(config["reset_settle_s"])
    if agent_type in _EPISODE_PER_POSE_AGENTS:
        max_episodes = int(agent["budget"])
    # Configure the propellers that drive the foil's inflow.
    propellers = build_motor_layout(
        prop_ids=[int(i) for i in config["propellers"]["prop_ids"]],
        prop_speeds_rpm=config["propellers"]["prop_speeds_rpm"],
        cylinder_ids=[],
        cylinder_max_rpm=0.0,
    )
    return FoilRun(
        training_run_name=training_run_name,
        process_configs=build_process_configs(
            agent_type=agent_type,
            agent_config=agent_config,
            propellers=propellers,
            foil_config=foil_config,
            load_cell_config=load_cell_config,
            propeller_config=propeller_config,
        ),
        env_config=build_env_config(
            training_run_name=training_run_name,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            reset_settle_s=reset_settle_s,
            reset_home=reset_home,
            reset_foil_targets=(
                agent_config.get("pose_action")
                if agent_type == "replay"
                else None
            ),
            reset_agent=(
                Agents.AGENT_0
                if agent_type in {"beacon", "static", *_EPISODE_PER_POSE_AGENTS}
                else None
            ),
            reset_neutral_s=float(config.get("reset_neutral_s", 0.0)),
            experiment_name=EXPERIMENT_NAME,
            propellers=propellers,
        ),
        agents_config=build_agents_config(mode),
        wandb_extras={
            "agent": agent_type,
            "mode": mode,
            **(
                {"source_trial": agent_config["source_trial"]}
                if "source_trial" in agent_config
                else {}
            ),
            "foil": {
                "on_overcurrent": foil.on_overcurrent,
                "max_overcurrent_trips": foil.max_overcurrent_trips,
                "max_angle_deg": foil.max_angle_deg,
                "wall_limit_mm": foil.wall_limit_mm,
            },
        },
        store_locally=bool(config["storage"]["enabled"]),
    )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run a single foil_control experiment.

    Args:
        cfg: Hydra config selecting the agent and the reward mode.
    """
    attach_console()
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    output_dir = HydraConfig.get().runtime.output_dir
    run = build_run(config, output_dir=output_dir)
    if run.store_locally:
        attach_run_storage(output_dir, experiment=EXPERIMENT_NAME)
    progress.info(
        f"[{_LOG_TAG}] agent={run.wandb_extras['agent']} "
        f"mode={run.wandb_extras['mode']} run={run.training_run_name}"
    )

    channel = maybe_start_channel(config)
    try:
        run_flowgames_experiment(
            experiment_name=EXPERIMENT_NAME,
            training_run_name=run.training_run_name,
            network_config=NETWORK_CONFIG,
            process_configs=run.process_configs,
            env_config=run.env_config,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
            agents_config=run.agents_config,
            wandb_extras=run.wandb_extras,
            log_tag=_LOG_TAG,
        )
    finally:
        if channel is not None:
            channel.close()


if __name__ == "__main__":
    main()
