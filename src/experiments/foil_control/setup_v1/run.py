r"""Hydra entry point for the foil_control experiment (setup_v1).

The agent is selected with the ``agent=`` group: each preset in
``configs/agent/`` names its agent's type and settings.

Usage:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.run agent=oracle
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.foil_control.setup_v1.build_config import build_env_config
from experiments.foil_control.setup_v1.configs.agents import (
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_pose_oracle_config,
    build_ppo_agent_config,
    build_repeatability_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import NETWORK_CONFIG
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.repeatability import REPEATABILITY_DIR
from experiments.foil_control.setup_v1.reward_fns import reward_fns
from experiments.shared.composition import load_shared_config
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.run_storage import attach_run_storage
from experiments.shared.sim_channel import maybe_start_channel
from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.agents.types import AgentsConfig
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "foil_control"
_LOG_TAG: str = "foil_control"

# The pose oracle's per-episode summary, in the run's output folder.
ORACLE_SUMMARY: str = "oracle_episodes.jsonl"
RAW_LOADCELL_LOG = "loadcell_raw/log.jsonl"
_MEASURING_AGENTS = frozenset({"beacon", "repeatability"})


# Run configuration keys excluded from the BEACON solver settings.
_BEACON_RUN_KEYS: frozenset[str] = frozenset(
    {"type", "max_episodes", "settle_s", "window_s"}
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


def _agent_config(
    agent: Mapping[str, Any],
    *,
    max_steps_per_episode: int,
    output_dir: str,
    obs_polling_freq: float,
    sample_hz: float,
    foil_config: Mapping[str, Any],
    raw_log_path: str | None = None,
) -> dict[str, Any]:
    """The agent's process config, from its preset.

    Args:
        agent: The run config's ``agent`` section.
        max_steps_per_episode: Steps per episode.
        output_dir: The run's output folder.
        obs_polling_freq: Configured observation polling rate.
        sample_hz: Rate of the slowest observed publisher, capped by polling.
        foil_config: Resolved actuator settings shared with the foil node.
        raw_log_path: Optional Goggles event file of raw force readings.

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
            model_save_path=os.path.join(output_dir, "model"),
            logdir=os.path.join(output_dir, "logs"),
            dreamer_configs=[str(name) for name in agent["dreamer_configs"]],
            dreamer_overrides=dict(agent.get("dreamer_overrides") or {}),
            model_load_path=None if load_model is None else str(load_model),
        )
    if agent_type == "oracle":
        return build_pose_oracle_config(
            obs_polling_freq=obs_polling_freq,
            pose_deg=[float(angle) for angle in agent["pose_deg"]],
            foil_config=foil_config,
            summary_path=os.path.join(output_dir, ORACLE_SUMMARY),
        )
    if agent_type == "beacon":
        return build_beacon_agent_config(
            obs_polling_freq=obs_polling_freq,
            settle_s=float(agent["settle_s"]),
            window_s=float(agent["window_s"]),
            sample_hz=sample_hz,
            foil_config=foil_config,
            artifacts_dir=output_dir,
            raw_log_path=raw_log_path,
            beacon={
                k: v for k, v in agent.items() if k not in _BEACON_RUN_KEYS
            },
        )
    if agent_type == "repeatability":
        return _repeatability_config(
            agent,
            output_dir,
            foil_config,
            obs_polling_freq,
            sample_hz,
            raw_log_path,
        )
    raise ValueError(
        f"Unknown agent type {agent_type!r}; foil_control builds 'ppo', "
        "'dreamer', 'oracle', 'beacon' and 'repeatability'."
    )


def _repeatability_config(
    agent: Mapping[str, Any],
    output_dir: str,
    foil_config: Mapping[str, Any],
    obs_polling_freq: float,
    sample_hz: float,
    raw_log_path: str | None,
) -> dict[str, Any]:
    """Build repeatability settings and paths under the source BEACON run.

    Args:
        agent: The run config's ``agent`` section.
        output_dir: The run's output folder.
        foil_config: Resolved actuator settings.
        obs_polling_freq: Configured observation polling rate.
        sample_hz: Effective observation rate for phase durations.
        raw_log_path: The load cell's raw log.

    Returns:
        The test's process config.

    Raises:
        ValueError: If no BEACON run is named.
    """
    beacon_run = agent.get("beacon_run")
    if beacon_run is None or raw_log_path is None:
        raise ValueError(
            "agent=repeatability needs agent.beacon_run=<a BEACON run's "
            "output folder>, whose best pose it measures again."
        )
    test_name = os.path.basename(os.path.normpath(output_dir))
    return build_repeatability_agent_config(
        beacon_run=str(beacon_run),
        trials=agent["trials"],
        settle_s=float(agent["settle_s"]),
        window_s=float(agent["window_s"]),
        neutral_s=float(agent["neutral_s"]),
        rpm=float(agent["rpm"]),
        foil_config=foil_config,
        obs_polling_freq=obs_polling_freq,
        sample_hz=sample_hz,
        raw_log_path=raw_log_path,
        out_dir=os.path.join(str(beacon_run), REPEATABILITY_DIR, test_name),
        run_dir=output_dir,
    )


def _propeller_speeds(
    config: Mapping[str, Any], agent: Mapping[str, Any]
) -> list[float]:
    """Resolve propeller speeds, preserving the preset's rotation directions.

    Repeatability uses ``agent.rpm`` as the magnitude for each propeller.

    Args:
        config: The resolved run config.
        agent: Its ``agent`` section.

    Returns:
        One signed speed per propeller, RPM.

    Raises:
        ValueError: If the test's rpm is not a positive speed.
    """
    speeds = [float(s) for s in config["propellers"]["prop_speeds_rpm"]]
    if str(agent["type"]) != "repeatability":
        return speeds
    rpm = float(agent["rpm"])
    if not (math.isfinite(rpm) and rpm > 0):
        raise ValueError(
            f"agent.rpm must be a positive speed, got {agent['rpm']!r}: the "
            "propellers preset sets which way each turns."
        )
    return [math.copysign(rpm, s) for s in speeds]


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
    raw_log_path = None
    if agent_type in _MEASURING_AGENTS:
        raw_log_path = os.path.join(output_dir, RAW_LOADCELL_LOG)
        load_cell_config["raw_log_path"] = raw_log_path
    propeller_config = load_shared_config(
        "myactuator", overrides=config["propellers"].get("actuator", {})
    )
    obs_polling_freq = float(config["obs_polling_freq"])
    sample_hz = min(
        float(foil_config["sampling_hz"]),
        float(load_cell_config["sampling_hz"]),
        obs_polling_freq,
    )

    agent_config = _agent_config(
        agent,
        max_steps_per_episode=max_steps_per_episode,
        output_dir=output_dir,
        obs_polling_freq=obs_polling_freq,
        sample_hz=sample_hz,
        foil_config=foil_config,
        raw_log_path=raw_log_path,
    )
    if agent_type == "beacon":
        # Each candidate runs one episode. The terminal step repeats the
        # last observation and is excluded from measurement.
        steps_per_pose = (
            agent_config["settle_steps"] + agent_config["window_steps"]
        )
        max_steps_per_episode = steps_per_pose + 1
        max_episodes = int(agent["budget"])
    if agent_type == "repeatability":
        # Each repeat runs in its own episode, including its neutral rest.
        steps_per_trial = sum(
            agent_config[k]
            for k in ("settle_steps", "window_steps", "neutral_steps")
        )
        max_steps_per_episode = steps_per_trial + 1
        max_episodes = int(agent["trials"])
    # The propellers alone: the agent commands the foil, not cylinders.
    propellers = build_motor_layout(
        prop_ids=[int(i) for i in config["propellers"]["prop_ids"]],
        prop_speeds_rpm=_propeller_speeds(config, agent),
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
            reset_settle_s=float(config["reset_settle_s"]),
            experiment_name=EXPERIMENT_NAME,
            propellers=propellers,
        ),
        agents_config=build_agents_config(mode),
        wandb_extras={
            "agent": agent_type,
            "mode": mode,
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
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    output_dir = HydraConfig.get().runtime.output_dir
    run = build_run(config, output_dir=output_dir)
    if run.store_locally:
        attach_run_storage(output_dir, experiment=EXPERIMENT_NAME)
    print(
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
