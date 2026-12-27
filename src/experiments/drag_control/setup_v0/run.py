r"""Hydra entry point for the drag_control experiment (setup_v0).

Unified runner that merges the legacy ``ppo_drag_control`` and
``dreamer_drag_control`` experiments. The agent (PPO / Dreamer) is
selected via the Hydra ``agent=`` group. The hardware layout is fixed
for setup_v0 (3 Apisqueen propellers + 1 Maxon EPOS2 cylinder motor),
so no ``cylinders=`` / ``propellers=`` groups are exposed.
"""

from __future__ import annotations

import os
from typing import Any, cast

import goggles as gg

from flowgames.logging import attach_console

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.drag_control.setup_v0.build_config import (
    build_env_config,
    build_viewer_config,
)
from experiments.drag_control.setup_v0.configs.agents import (
    Agents,
    build_agents_config,
)
from experiments.drag_control.setup_v0.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.drag_control.setup_v0.launcher_fns import launcher_fns
from experiments.drag_control.setup_v0.process_configs import (
    build_process_configs,
)
from experiments.drag_control.setup_v0.reward_fns import reward_fns
from experiments.drag_control.shared.agents_config import (
    drag_control_observations,
    select_feedback_observations,
)
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.sim_channel import maybe_start_channel
from experiments.shared.viewer import maybe_add_viewer
from flowgames.agents.types import AgentsConfig
from flowgames.utils import main_process_timestamp

progress = gg.get_logger(__name__, scope="flowgames.experiments")

EXPERIMENT_NAME: str = "drag_control_v0"
_LOG_TAG: str = "drag_control_v0"


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run a single drag_control training experiment.

    Args:
        cfg: Hydra config selecting the agent (PPO / Dreamer), reward
            mode, the agent's observations, and the flow estimator.
    """
    attach_console()
    agent_type: str = str(cfg.agent.type)
    max_episodes: int = int(cfg.agent.max_episodes)
    observation_names: list[str] = [
        str(name) for name in cfg.agent.get("observations") or []
    ]
    observations: frozenset[str] = drag_control_observations(
        topics=Topics, names=observation_names
    )
    estimator: str = str(cfg.agent.estimator)
    reward_mode: str = str(cfg.mode)
    viewer_enabled: bool = bool(cfg.viewer)
    max_steps_per_episode: int = int(cfg.max_steps_per_episode)
    vision_container = OmegaConf.to_container(cfg.vision, resolve=True)
    assert isinstance(
        vision_container, dict
    ), "The vision section must be a mapping."
    vision_overrides = cast(dict[str, Any], vision_container)
    agent_load_model = (
        str(cfg.agent.load_model)
        if cfg.agent.get("load_model") is not None
        else None
    )
    agent_eval = bool(cfg.agent.get("eval", False))
    dreamer_configs: list[str] | None = (
        [str(name) for name in cfg.agent.dreamer_configs]
        if cfg.agent.get("dreamer_configs") is not None
        else None
    )
    dreamer_overrides: dict[str, Any] | None = None
    if cfg.agent.get("dreamer_overrides") is not None:
        dreamer_overrides = cast(
            dict[str, Any],
            OmegaConf.to_container(cfg.agent.dreamer_overrides, resolve=True),
        )
    phase_clock_hz = (
        cfg.agent.phase_clock_hz
        if cfg.agent.get("phase_clock_hz") is not None
        else None
    )
    oracle_sine: dict[str, Any] | None = None
    if "sine" in cfg.agent:
        oracle_sine = cast(
            dict[str, Any],
            OmegaConf.to_container(cfg.agent.sine, resolve=True),
        )

    timestamp: str = main_process_timestamp(fmt="%Y%m%d_%H%M%S")
    training_run_name: str = f"{agent_type}_drag_v0_{timestamp}"

    output_dir: str = HydraConfig.get().runtime.output_dir
    model_save_path: str = os.path.join(output_dir, "model")
    logdir: str = os.path.join(output_dir, "logs")

    progress.info(
        f"[{_LOG_TAG}] agent={agent_type} mode={reward_mode} "
        f"observations={sorted(observation_names)} estimator={estimator}"
    )

    channel = maybe_start_channel(
        cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    )
    try:
        process_configs: dict[str, dict[str, Any]] = build_process_configs(
            agent_type=agent_type,
            observations=observations,
            estimator=estimator,
            vision_overrides=vision_overrides,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            train_epochs_per_episode=int(
                cfg.agent.get("train_epochs_per_episode", 10)
            ),
            train_batch_size=int(cfg.agent.get("train_batch_size", 64)),
            sac_learning_starts=int(cfg.agent.get("learning_starts", 100)),
            sac_gradient_steps=int(cfg.agent.get("gradient_steps", -1)),
            sac_buffer_size=int(cfg.agent.get("buffer_size", 1_000_000)),
            model_save_path=model_save_path,
            logdir=logdir,
            oracle_sine=oracle_sine,
            agent_load_model=agent_load_model,
            agent_eval=agent_eval,
            dreamer_configs=dreamer_configs,
            dreamer_overrides=dreamer_overrides,
        )
        env_config: dict[str, Any] = build_env_config(
            training_run_name=training_run_name,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            prop_baseline=float(cfg.prop_baseline),
            reset_settle_s=float(cfg.reset_settle_s),
            experiment_name=EXPERIMENT_NAME,
            reset_sim=channel is not None,
            vision_required=Nodes.VISION in process_configs,
        )

        (
            launcher_registry,
            reward_registry,
            viewer_obs_spec,
            viewer_reward_key,
        ) = maybe_add_viewer(
            build_viewer_config() if viewer_enabled else None,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
        )

        base_agents_config: AgentsConfig = build_agents_config(
            observations,
            viewer_obs_spec=viewer_obs_spec,
            viewer_reward_key=viewer_reward_key,
        )
        base_agents_config = select_feedback_observations(
            topics=Topics,
            names=cfg.feedback_observations,
            agents_config=base_agents_config,
            process_configs=process_configs,
        )
        agents_config: AgentsConfig = base_agents_config.update(
            agents={
                **base_agents_config.agents,
                Agents.AGENT_0: base_agents_config.agents[
                    Agents.AGENT_0
                ].update(
                    reward_fn=reward_mode,
                    phase_clock_hz=phase_clock_hz,
                ),
            }
        )

        run_flowgames_experiment(
            experiment_name=EXPERIMENT_NAME,
            training_run_name=training_run_name,
            network_config=NETWORK_CONFIG,
            process_configs=process_configs,
            env_config=env_config,
            launcher_fns=launcher_registry,
            reward_fns=reward_registry,
            agents_config=agents_config,
            wandb_extras={
                "agent": agent_type,
                "mode": reward_mode,
                "observations": sorted(observation_names),
                "estimator": estimator,
            },
            log_tag=_LOG_TAG,
        )
    finally:
        if channel is not None:
            channel.close()


if __name__ == "__main__":
    main()
