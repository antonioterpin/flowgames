r"""Hydra entry point for the drag_control experiment (setup_v1).

Unified runner that merges the setup_v0 ``ppo_drag_control`` and
``dreamer_drag_control`` experiments. The agent (PPO / Dreamer) is
selected via the Hydra ``agent=`` group and the motor layout via
``cylinders=`` and ``propellers=`` groups (shared with the open-loop
experiments).
"""

from __future__ import annotations

import os
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
import goggles as gg
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.drag_control.setup_v1.build_config import (
    MotorLayout,
    build_env_config,
    build_motor_layout,
    build_viewer_config,
    fill_simulation_defaults,
)
from experiments.drag_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
)
from experiments.drag_control.setup_v1.configs.network import (
    Nodes,
    Topics,
    build_network_config,
)
from experiments.drag_control.setup_v1.launcher_fns import launcher_fns
from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.drag_control.setup_v1.reward_fns import reward_fns
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask
from experiments.drag_control.shared.viewer import maybe_add_viewer
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.sim_channel import maybe_start_channel
from flowgames.agents.types import AgentsConfig
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "drag_control"
_LOG_TAG: str = "drag_control"


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run a single drag_control training experiment.

    Args:
        cfg: Hydra config selecting the agent, reward mode, and motor
            layout (cylinders/propellers groups).
    """
    agent_type: str = str(cfg.agent.type)
    max_episodes: int = int(cfg.agent.max_episodes)
    flow_field: bool = bool(cfg.agent.flow)
    estimator: str = str(cfg.agent.estimator)
    reward_mode: str = str(cfg.mode)
    tracking_config = (
        cast(dict[str, Any], OmegaConf.to_container(cfg.flow_tracking, resolve=True))
        if reward_mode == "flow_tracking" else None
    )
    tracking_task = FlowTrackingTask.from_config(tracking_config) if tracking_config else None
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
    error_only = bool(tracking_config and tracking_config.get("observation_mode") == "normalized_error_only")
    if error_only and phase_clock_hz is not None:
        raise ValueError("Error-only observations require agent.phase_clock_hz=null.")
    oracle_sine: dict[str, Any] | None = None
    if "sine" in cfg.agent:
        oracle_sine = cast(
            dict[str, Any],
            OmegaConf.to_container(cfg.agent.sine, resolve=True),
        )

    layout: MotorLayout = build_motor_layout(
        prop_ids=list[int](cfg.propellers.prop_ids),
        prop_speeds_rpm=list[float](cfg.propellers.prop_speeds_rpm),
        cylinder_ids=list[int](cfg.cylinders.cylinder_ids),
        cylinder_max_rpm=float(cfg.cylinder_max_rpm),
    )

    timestamp: str = main_process_timestamp(fmt="%Y%m%d_%H%M%S")
    training_run_name: str = f"{agent_type}_drag_{timestamp}"

    output_dir: str = HydraConfig.get().runtime.output_dir
    model_save_path: str = os.path.join(output_dir, "model")
    logdir: str = os.path.join(output_dir, "logs")

    # Retain raw metric/media payloads locally as well as the W&B run.
    gg.attach(
        gg.LocalStorageHandler(
            path=os.path.join(output_dir, "goggles"),
            name="drag_control.local",
        ),
        scopes=["flowgames"],
    )

    print(
        f"[{_LOG_TAG}] agent={agent_type} mode={reward_mode} "
        f"flow={flow_field} estimator={estimator} "
        f"n_cylinders={layout.n_cylinders} n_props={layout.n_props}"
    )

    channel = maybe_start_channel(
        fill_simulation_defaults(
            cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
            prop_speeds_rpm=list[float](cfg.propellers.prop_speeds_rpm),
        )
    )
    try:
        process_configs: dict[str, dict[str, Any]] = build_process_configs(
            agent_type=agent_type,
            layout=layout,
            flow_field=flow_field,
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
            flow_tracking=tracking_config,
            flow_encoder=str(cfg.agent.get("flow_encoder", "cnn")),
            control_hz=float(cfg.get("control_hz", 30.0)),
            action_space=str(cfg.get("action_space", "continuous")),
            qrdqn_overrides=(OmegaConf.to_container(cfg.agent.qrdqn_overrides, resolve=True)
                             if cfg.agent.get("qrdqn_overrides") is not None else None),
        )
        env_config: dict[str, Any] = build_env_config(
            training_run_name=training_run_name,
            layout=layout,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            reset_settle_s=float(cfg.reset_settle_s),
            experiment_name=EXPERIMENT_NAME,
            reset_sim=channel is not None,
            vision_required=Nodes.VISION in process_configs,
            torque_required=tracking_task is None,
        )

        (
            launcher_registry,
            reward_registry,
            viewer_obs_spec,
            viewer_reward_key,
        ) = maybe_add_viewer(
            build_viewer_config(layout) if viewer_enabled else None,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns={**reward_fns, **({"flow_tracking": tracking_task} if tracking_task else {})},
        )

        base_agents_config: AgentsConfig = build_agents_config(
            flow_field,
            viewer_obs_spec=viewer_obs_spec,
            viewer_reward_key=viewer_reward_key,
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
        if tracking_task is not None:
            agent = agents_config.agents[Agents.AGENT_0]
            agents_config = agents_config.update(agents={
                **agents_config.agents,
                Agents.AGENT_0: agent.update(
                    obs_spec=[
                        *(topic for topic in agent.obs_spec
                          if topic != Topics.TORQUE_FILTERED),
                        tracking_task.reference_topic,
                    ],
                    obs_filters={**agent.obs_filters, tracking_task.reference_topic: tracking_task.observation},
                    # The standard async path still requires every topic to
                    # be fresh for a complete step, but accumulates arrivals
                    # during policy inference instead of discarding them.
                    async_obs=True,
                ),
            })
            if error_only:
                agent = agents_config.agents[Agents.AGENT_0]
                agents_config = agents_config.update(agents={
                    **agents_config.agents,
                    Agents.AGENT_0: agent.update(
                        obs_spec=[Topics.PREVIOUS_ACTION, Topics.VISION_FLOW_REFERENCE],
                        obs_filters={Topics.VISION_FLOW_REFERENCE: tracking_task.normalized_error_observation},
                    ),
                })

        run_flowgames_experiment(
            experiment_name=EXPERIMENT_NAME,
            training_run_name=training_run_name,
            network_config=build_network_config(
                torque_required=tracking_task is None
            ),
            process_configs=process_configs,
            env_config=env_config,
            launcher_fns=launcher_registry,
            reward_fns=reward_registry,
            agents_config=agents_config,
            wandb_extras={
                "agent": agent_type,
                "mode": reward_mode,
                "flow": flow_field,
                "estimator": estimator,
                "n_cylinders": layout.n_cylinders,
                "n_props": layout.n_props,
            },
            log_tag=_LOG_TAG,
        )
    finally:
        if channel is not None:
            channel.close()


if __name__ == "__main__":
    main()
