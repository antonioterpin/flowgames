"""Compose learning, search and replay agents over the same wing controls."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from experiments.multielementwing_control.setup_v1 import search
from experiments.multielementwing_control.setup_v1.configs import dreamer_agent
from experiments.multielementwing_control.setup_v1.configs.agents import (
    Agents,
    build_env_wrapper_config,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.multielementwing_control.setup_v1.controls import action_array
from experiments.multielementwing_control.setup_v1.filters import pose_names
from experiments.multielementwing_control.setup_v1.observations import (
    WingObservations,
)
from experiments.shared.agents.replay.launcher import ReplayPolicy
from experiments.shared.agents.replay.loader import load_trajectory


def build_agent_process(
    agent: Mapping[str, Any],
    *,
    active_elements: int,
    control_hz: float,
    max_steps_per_episode: int,
    output_dir: str,
    home_values: Sequence[float],
    min_drag: float,
    observations: WingObservations | None = None,
) -> dict[str, Any]:
    """Validate an agent preset and retain replay's first pose for reset."""
    kind = agent["type"]
    wrapper = build_env_wrapper_config(
        active_elements,
        control_hz,
        observations if kind in {"ppo", "dreamer"} else None,
    )
    names = pose_names(active_elements)
    if kind == "dreamer":
        config = dreamer_agent.build_dreamer_agent_config(
            active_elements=active_elements,
            control_hz=control_hz,
            max_episodes=agent["max_episodes"],
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=str(Path(output_dir) / "model"),
            logdir=str(Path(output_dir) / "logs"),
            dreamer_configs=agent["dreamer_configs"],
            dreamer_overrides=agent.get("dreamer_overrides", {}),
            model_load_path=agent.get("load_model"),
            observations=observations,
        )
    elif kind == "ppo":
        config = {
            "env_wrapper_config": wrapper,
            "total_timesteps": agent["max_episodes"] * max_steps_per_episode,
            "train_epochs_per_episode": agent["train_epochs_per_episode"],
            "train_batch_size": agent["train_batch_size"],
            "policy": "MlpPolicy",
            "model_save_path": str(Path(output_dir) / "model"),
            "model_load_path": agent.get("load_model"),
            "eval_only": agent.get("eval", False),
        }
    elif kind == "beacon":
        objective = agent.get("objective")
        if objective not in (None, "mean_reward"):
            raise ValueError("agent.objective must be null or mean_reward")
        wrapper["obs_shapes"][Topics.FEEDBACK] = (3,)
        config = {
            "env_wrapper_config": wrapper,
            "action_names": names,
            "actuator_node": Nodes.MULTIELEMENTWING,
            "forces_topic": Topics.FEEDBACK,
            "artifacts_dir": output_dir,
            "min_drag": min_drag,
            "objective": objective,
            "beacon": {
                key: value
                for key, value in agent.items()
                if key not in {"type", "max_episodes", "objective"}
            },
        }
        search.build_search_settings(config)
    elif kind == "replay":
        path = agent.get("trajectory_path")
        action = agent.get("action")
        if path is not None and action is not None:
            raise ValueError("Choose agent.action or agent.trajectory_path")
        if path is not None:
            trajectory = load_trajectory(
                path, rate_hz=agent.get("rate_hz"), motor_names=names
            )
            initial = trajectory.command_at(0.0)
            action = [initial[name] for name in names]
        if action is None:
            action = list(home_values[: len(names)])
        values = action_array(action, names).tolist()
        config = {
            "env_wrapper_config": wrapper,
            "agent_id": Agents.AGENT_0,
            "action": values,
            "action_topic": Topics.ACTION,
            "motor_names": names,
            "action_format": "vector",
            "on_exhausted": agent["on_exhausted"],
            **(
                {"trajectory_path": path, "rate_hz": agent.get("rate_hz")}
                if path is not None
                else {
                    "events": {
                        name: [(0.0, value)]
                        for name, value in zip(names, values, strict=True)
                    }
                }
            ),
        }
        ReplayPolicy(config)
    else:
        raise ValueError(f"Unknown wing agent type: {kind!r}")
    return {
        "type": "agent",
        "launch_fn_name": f"launch_{kind}_agent",
        "config": config,
    }
