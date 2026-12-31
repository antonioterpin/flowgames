"""Process configs builder for drag_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.dreamer_agent import (
    build_dreamer_agent_config,
)
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.drag_control.setup_v1.configs.oracle_agent import (
    build_oracle_agent_config,
)
from experiments.drag_control.setup_v1.configs.pontryagin_agent import (
    build_pontryagin_agent_config,
)
from experiments.drag_control.setup_v1.configs.ppo_agent import (
    build_ppo_agent_config,
)
from experiments.drag_control.setup_v1.configs.sac_agent import (
    build_sac_agent_config,
)
from experiments.shared.agent_spec import resolve_agent_launcher
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import MotorLayout
from experiments.shared.node_configs import (
    load_filter_bank_config,
    load_vision_config,
    resolve_vision_config_demand,
)
from experiments.shared.sim_channel import torque_sensor_config
from experiments.shared.sine import parse_sine


def _motors_config(layout: MotorLayout) -> dict[str, Any]:
    """Load the MyActuator config and inject the resolved motor layout.

    Args:
        layout: Resolved motor layout supplying the CAN ids and per-motor
            max actuation speeds.

    Returns:
        The MyActuator config dict with ``motor_ids`` and
        ``max_actuation_speed`` set from the layout.
    """
    cfg = load_shared_config("myactuator")
    cfg["motor_ids"] = list[int](layout.motor_ids)
    cfg["max_actuation_speed"] = list[float](layout.max_actuation_speed)
    return cfg


def build_process_configs(
    *,
    agent_type: str,
    layout: MotorLayout,
    observations: Collection[str],
    estimator: str,
    vision_overrides: dict[str, Any] | None,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    train_epochs_per_episode: int = 10,
    train_batch_size: int = 64,
    sac_learning_starts: int = 100,
    sac_gradient_steps: int = -1,
    sac_buffer_size: int = 1_000_000,
    oracle_sine: dict[str, Any] | None = None,
    agent_load_model: str | None = None,
    agent_eval: bool = False,
    dreamer_configs: Sequence[str] | None = None,
    dreamer_overrides: Mapping[str, Any] | None = None,
    pontryagin_seed: int = 42,
    pontryagin_initial_std: float = 0.1,
    pontryagin_lr: float = 0.001,
    pontryagin_std: float = 0.001,
    pontryagin_s0: float = 0.001,
    pontryagin_alpha: float = 0.95,
    pontryagin_reward_augmentation: str = "instantaneous",
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs for a drag_control run.

    Args:
        agent_type: ``"ppo"``, ``"sac"``, ``"dreamer"``, or ``"oracle"``.
        layout: Resolved motor layout (sets the agent action dim and the
            width of the cylinder-speed observation).
        observations: Selected observation topics; observing the flow launches
            the vision node.
        estimator: Flow-field estimator name (a variant under
            ``shared/configs/flow_estimators`` or the shared default).
        vision_overrides: Edits applied to the composed vision config
            (the experiment's ``vision`` section).
        max_episodes: Episodes per run.
        max_steps_per_episode: Steps per episode.
        model_save_path: Path to persist the trained model.
        logdir: Dreamer log directory (unused for PPO).
        train_epochs_per_episode: PPO optimization passes over each episode.
        train_batch_size: PPO or SAC minibatch size used during training.
        sac_learning_starts: Transitions collected before SAC optimization.
        sac_gradient_steps: SAC updates per training round; -1 uses the
            collected transition count.
        sac_buffer_size: SAC replay-buffer capacity (also the size of the
            replay file a run persists for resuming).
        oracle_sine: The oracle's ``sine`` section (``amp``,
            ``freq_hz``, optional ``bias``); required exactly for
            ``agent_type="oracle"``.
        agent_load_model: Optional saved model/checkpoint the agent
            evaluates or resumes from.
        agent_eval: Run the loaded model deterministically instead of
            training (PPO, SAC and Dreamer).
        dreamer_configs: Dreamer config blocks merged in order (Dreamer
            only); the shared default selection when omitted.
        dreamer_overrides: Dotted Dreamer config keys applied last
            (Dreamer only).
        pontryagin_seed: Random seed for trajectory optimization.
        pontryagin_initial_std: Initial action standard deviation.
        pontryagin_lr: Trajectory optimizer learning rate.
        pontryagin_std: Action perturbation standard deviation.
        pontryagin_s0: RLS initial regularization scale.
        pontryagin_alpha: RLS forgetting factor.
        pontryagin_reward_augmentation: Instantaneous or cumulative reward state.

    Returns:
        Mapping from node name to its process config (motors, vision,
        torque, filter bank, and the selected agent).
    """
    vision_config = load_vision_config(
        estimator=estimator,
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
        overrides=vision_overrides,
    )
    vision_config, vision_required = resolve_vision_config_demand(
        vision_config, flow_required=Topics.VISION_FLOW in observations
    )
    flow_shape = (
        int(vision_config["flow_height"]),
        int(vision_config["flow_width"]),
        2,
    )

    agent_launch = resolve_agent_launcher(agent_type)
    if agent_type == "ppo":
        agent_cfg: dict[Any, Any] = build_ppo_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_cylinders,
            observations=observations,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            train_epochs_per_episode=train_epochs_per_episode,
            train_batch_size=train_batch_size,
            model_save_path=model_save_path,
            model_load_path=agent_load_model,
            eval_only=agent_eval,
        )
    elif agent_type == "sac":
        agent_cfg = build_sac_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_cylinders,
            observations=observations,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=model_save_path,
            learning_starts=sac_learning_starts,
            train_batch_size=train_batch_size,
            gradient_steps=sac_gradient_steps,
            buffer_size=sac_buffer_size,
            model_load_path=agent_load_model,
            eval_only=agent_eval,
        )
    elif agent_type == "pontryagin":
        agent_cfg = build_pontryagin_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_cylinders,
            observations=observations,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=model_save_path,
            seed=pontryagin_seed,
            initial_std=pontryagin_initial_std,
            lr=pontryagin_lr,
            std=pontryagin_std,
            s0=pontryagin_s0,
            alpha=pontryagin_alpha,
            reward_augmentation=pontryagin_reward_augmentation,
        )
    elif agent_type == "oracle":
        if oracle_sine is None:
            raise ValueError(
                "agent_type 'oracle' requires the oracle_sine section."
            )
        agent_cfg = build_oracle_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_cylinders,
            observations=observations,
            flow_shape=flow_shape,
            sine=parse_sine({"bias": 0.0, **oracle_sine}, context="agent.sine"),
        )
    else:
        if agent_eval:
            if not agent_load_model:
                raise ValueError(
                    "Dreamer evaluation needs agent.load_model (the training "
                    "run's logs/ckpt directory)."
                )
            # Run the checkpoint's policy without training updates.
            dreamer_overrides = {
                **(dreamer_overrides or {}),
                "script": "eval_only",
            }
        agent_cfg = build_dreamer_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_cylinders,
            observations=observations,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            logdir=logdir,
            model_load_path=agent_load_model,
            dreamer_configs=dreamer_configs,
            dreamer_overrides=dreamer_overrides,
        )

    configs = {
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": _motors_config(layout),
        },
        **(
            {
                Nodes.VISION: {
                    "type": "vision",
                    "launch_fn_name": "launch_camera",
                    "config": vision_config,
                }
            }
            if vision_required
            else {}
        ),
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": torque_sensor_config(""),
        },
        Nodes.FILTER: {
            "type": "filter_bank",
            "launch_fn_name": "launch_filter_bank",
            "config": load_filter_bank_config(
                previous_action_dim=layout.n_cylinders
            ),
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": agent_launch,
            "config": agent_cfg,
        },
    }
    return configs
