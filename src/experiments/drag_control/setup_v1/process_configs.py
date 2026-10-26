"""Process configs builder for drag_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from experiments.drag_control.setup_v1.build_config import MotorLayout
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask
from experiments.drag_control.setup_v1.configs.agents import Agents
from experiments.drag_control.setup_v1.configs.dreamer_agent import (
    build_dreamer_agent_config,
)
from experiments.drag_control.setup_v1.configs.network import Nodes, Topics
from experiments.drag_control.setup_v1.configs.oracle_agent import (
    build_oracle_agent_config,
)
from experiments.drag_control.setup_v1.configs.ppo_agent import (
    build_ppo_agent_config,
)
from experiments.drag_control.setup_v1.configs.sac_agent import (
    build_sac_agent_config,
)
from experiments.drag_control.shared.agent_spec import (
    resolve_agent_launcher,
)
from experiments.drag_control.shared.node_configs import (
    load_filter_bank_config,
    load_vision_config,
    resolve_vision_config_demand,
)
from experiments.shared.composition import load_shared_config
from experiments.shared.sim_channel import torque_sensor_config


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
    flow_field: bool,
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
    flow_tracking: dict[str, Any] | None = None,
    flow_encoder: str = "cnn",
    control_hz: float = 30.0,
    action_space: str = "continuous",
    qrdqn_overrides: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs for a drag_control run.

    Args:
        agent_type: ``"ppo"``, ``"sac"``, ``"dreamer"``, or ``"oracle"``.
        layout: Resolved motor layout (sets the agent action dim and the
            width of the published motor-speed observation).
        flow_field: Whether the agent observes the flow grid.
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
            ``freq_hz``); required exactly for ``agent_type="oracle"``.
        agent_load_model: Optional saved model/checkpoint the agent
            evaluates or resumes from.
        agent_eval: Run the loaded model deterministically instead of
            training (PPO and SAC).
        dreamer_configs: Dreamer config blocks merged in order (Dreamer
            only); the shared default selection when omitted.
        dreamer_overrides: Dotted Dreamer config keys applied last
            (Dreamer only).
        flow_tracking: Optional square-wave task configuration; enables a
            common reward measurement even without policy flow observations.
        flow_encoder: Dreamer flow representation: ``cnn`` retains the grid;
            ``mlp`` flattens it only at the Dreamer observation boundary.
        control_hz: Previous-action publication rate; its freshness gates each
            complete controller observation while sensors can run faster.

    Returns:
        Mapping from node name to its process config (motors, vision,
        torque, filter bank, and the selected agent).
    """
    if flow_encoder not in ("cnn", "mlp"):
        raise ValueError("agent.flow_encoder must be 'cnn' or 'mlp'.")
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("control_hz must be positive and finite.")
    if flow_encoder == "mlp" and agent_type != "dreamer":
        raise ValueError("agent.flow_encoder=mlp requires agent=dreamer.")
    if action_space not in ("continuous", "ternary"):
        raise ValueError("action_space must be continuous or ternary.")
    if action_space == "ternary" and agent_type in ("sac", "oracle"):
        raise ValueError(f"{agent_type} requires continuous actions; use qrdqn, dreamer or ppo for ternary.")
    if agent_type == "qrdqn" and action_space != "ternary":
        raise ValueError("QR-DQN requires action_space=ternary.")
    observation_mode = (flow_tracking or {}).get("observation_mode", "raw")
    if observation_mode not in ("raw", "normalized_error_only"):
        raise ValueError("Unknown flow_tracking.observation_mode.")
    if observation_mode == "normalized_error_only" and not flow_field:
        raise ValueError("Tracking error observations require flow feedback.")
    if flow_tracking is not None and not flow_field:
        # Reward-only vision: compute the common measurement once.
        estimator = str(flow_tracking["measurement_estimator"])
    vision_config = load_vision_config(
        estimator=estimator,
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
        overrides=vision_overrides,
    )
    vision_config, vision_required = resolve_vision_config_demand(
        vision_config, flow_required=flow_field or flow_tracking is not None
    )
    flow_shape = (
        int(vision_config["flow_height"]),
        int(vision_config["flow_width"]),
        2,
    )
    if flow_tracking is not None:
        if flow_shape != (16, 16, 2):
            raise ValueError("The flow-tracking task is calibrated only at 16x16.")
        reference = load_vision_config(
            estimator=str(flow_tracking["measurement_estimator"]),
            image_topic=Topics.VISION_IMAGES, flow_topic=Topics.VISION_FLOW,
        )["ff_estimator_config"]
        vision_config["reference_flow"] = {
            "topic": Topics.VISION_FLOW_REFERENCE,
            "estimator_config": reference,
            "reuse_primary": not flow_field or bool(flow_tracking.get("reuse_primary", False)),
            "diagnostics": FlowTrackingTask.from_config(flow_tracking).diagnostics,
        }

    agent_launch = resolve_agent_launcher(agent_type)
    if agent_type == "ppo":
        agent_cfg: dict[Any, Any] = build_ppo_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            flow_field=flow_field,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            train_epochs_per_episode=train_epochs_per_episode,
            train_batch_size=train_batch_size,
            model_save_path=model_save_path,
            model_load_path=agent_load_model,
            eval_only=agent_eval,
        )
    elif agent_type in ("sac", "qrdqn"):
        agent_cfg = build_sac_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            flow_field=flow_field,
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
        if agent_type == "qrdqn":
            agent_cfg.update(dict(qrdqn_overrides or {}))
            agent_cfg["logdir"] = logdir
    elif agent_type == "oracle":
        if oracle_sine is None:
            raise ValueError(
                "agent_type 'oracle' requires the oracle_sine section."
            )
        agent_cfg = build_oracle_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            flow_field=flow_field,
            flow_shape=flow_shape,
            sine_amp=float(oracle_sine["amp"]),
            sine_freq_hz=float(oracle_sine["freq_hz"]),
        )
    else:
        agent_cfg = build_dreamer_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            flow_field=flow_field,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=model_save_path,
            logdir=logdir,
            model_load_path=agent_load_model,
            dreamer_configs=dreamer_configs,
            dreamer_overrides=dreamer_overrides,
        )
        if agent_eval:
            raise ValueError(
                "eval is not implemented for the dreamer agent yet."
            )

    if flow_tracking is not None:
        # The filter exposes the target description; raw flow stays separate.
        agent_cfg["env_wrapper_config"]["obs_shapes"][Topics.VISION_FLOW_REFERENCE] = (2,)
        # Torque is a drag-task observation, not an input to flow tracking.
        agent_cfg["env_wrapper_config"]["obs_shapes"].pop(Topics.TORQUE_FILTERED)

    wrapper = agent_cfg["env_wrapper_config"]
    if action_space == "ternary":
        wrapper["action_descriptions"][Topics.MOTOR_ACTION] = {
            "type": "discrete", "size": layout.n_cylinders,
            "n_actions": 1, "joint": True,
        }
    if observation_mode == "normalized_error_only":
        # Previous action is retained only as the existing 10 Hz freshness
        # gate. The wrapper drops it before any policy or replay observation.
        wrapper["obs_shapes"] = {
            Topics.VISION_FLOW_REFERENCE: (257, 2),
            Topics.PREVIOUS_ACTION: (layout.n_cylinders,),
        }
        wrapper["observation_keys"] = [Topics.VISION_FLOW_REFERENCE]
        if agent_type == "dreamer":
            wrapper["flatten_observation_keys"] = [Topics.VISION_FLOW_REFERENCE]

    if flow_field and flow_encoder == "mlp" and observation_mode == "raw":
        # Keep the environment's 3D grid for rewards, viewers and compact
        # logging; only the Dreamer adapter exposes the flattened vector.
        agent_cfg["env_wrapper_config"]["flatten_observation_keys"] = [
            Topics.VISION_FLOW
        ]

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
            "config": {**torque_sensor_config(""), "zero_on_startup": False},
        },
        Nodes.FILTER: {
            "type": "filter_bank",
            "launch_fn_name": "launch_filter_bank",
            "config": {
                **load_filter_bank_config(),
                "sampling_hz": control_hz,
                "initial_value": [0.0] * layout.n_cylinders,
            },
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": agent_launch,
            "config": agent_cfg,
        },
    }
    if flow_tracking is not None:
        configs.pop(Nodes.TORQUE)
    return configs
