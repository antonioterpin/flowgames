r"""Hydra entry point for the foil_control experiment (setup_v1).

The agent is selected with the ``agent=`` group: each preset in
``configs/agent/`` names its agent's type and settings.

Usage:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.run agent=static
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

import goggles as gg

from flowgames.logging import attach_console

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tinyros import TinyNetworkConfig

from experiments.foil_control.setup_v1.build_config import build_env_config
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_action_replay_config,
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_ldmax_analysis_agent_config,
    build_ppo_agent_config,
    build_repeatability_agent_config,
    build_static_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import (
    Nodes,
    Topics,
    build_network_config,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.observations import (
    FoilObservations,
    resolve_observations,
)
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import build_reward_fns
from experiments.shared.composition import load_shared_config
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.node_configs import (
    load_network_recording_config,
    load_vision_config,
)
from experiments.shared.observations import observation_vision_config
from experiments.shared.run_storage import attach_run_storage
from experiments.shared.sim_channel import maybe_start_channel
from flowgames.actuation.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.agents.types import AgentsConfig
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.local_config import deep_merge
from flowgames.utils import main_process_timestamp

progress = gg.get_logger(__name__, scope="flowgames.experiments")

EXPERIMENT_NAME: str = "foil_control"
_LOG_TAG: str = "foil_control"


NETWORK_CAMERA_VIDEOS: str = os.path.join("videos", Nodes.NETWORK_CAMERA)
# A camera kept only to log its images (vision.log_full_s.image) publishes
# nothing, logs no stream statistics and never estimates flow; the logged
# images alone keep its image stream active.
IMAGE_LOGGING_STREAMS: dict[str, Any] = {
    "publish": {"image": False, "flow": False, "seeding_density": False},
    "log": {"image": False, "flow": False, "seeding_density": False},
    "log_full_s": {"flow": None},
}

# Run configuration keys excluded from the BEACON solver settings.
_BEACON_RUN_KEYS: frozenset[str] = frozenset(
    {"type", "max_episodes", "objective"}
)


_LDMAX_ANALYSIS_RUN_KEYS = frozenset(
    {"type", "warm_start", "max_episodes", "objective"}
)


@dataclass(frozen=True)
class FoilRun:
    """Everything a foil_control run hands the environment.

    Attributes:
        training_run_name: The run's name, its agent and start time.
        process_configs: The foil, the load cell and the agent.
        env_config: The environment's config.
        agents_config: The agent's observations and reward.
        reward_fns: Reward callables built from the run's filter settings.
        wandb_extras: Agent, reward mode and actuator settings for W&B.
        store_locally: Whether the run keeps its log, every event, in its
            output folder's ``log.jsonl``.
        network_config: The run's network: the devices, and the network
            camera's node when the run has it.
    """

    training_run_name: str
    process_configs: dict[str, dict[str, Any]]
    env_config: dict[str, Any]
    agents_config: AgentsConfig
    reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]]
    wandb_extras: dict[str, Any]
    store_locally: bool
    network_config: TinyNetworkConfig


def _agent_config(  # noqa: PLR0911 - One return per supported agent.
    agent: Mapping[str, Any],
    *,
    max_steps_per_episode: int,
    output_dir: str,
    obs_polling_freq: float,
    foil: Mapping[str, Any],
    observations: FoilObservations | None = None,
) -> dict[str, Any]:
    """The agent's process config, from its preset.

    Args:
        agent: The run config's ``agent`` section.
        max_steps_per_episode: Steps per episode.
        output_dir: The run's output folder.
        obs_polling_freq: Configured observation polling rate.
        foil: The foil node's resolved config, by which BEACON judges which
            poses the foil holds as commanded.
        observations: Optional changes to the default policy inputs.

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
            observations=observations,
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
            observations=observations,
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
            action=agent["action"],
        )
    if agent_type == "beacon":
        return build_beacon_agent_config(
            obs_polling_freq=obs_polling_freq,
            artifacts_dir=output_dir,
            objective=agent.get("objective"),
            beacon={
                k: v for k, v in agent.items() if k not in _BEACON_RUN_KEYS
            },
            foil=foil,
        )
    if agent_type == "replay":
        if "beacon_run" in agent:
            beacon_run = agent["beacon_run"]
            if beacon_run is None:
                raise ValueError("agent.beacon_run must name a measured run")
            return build_repeatability_agent_config(
                beacon_run=str(beacon_run),
                obs_polling_freq=obs_polling_freq,
                objective=str(agent.get("objective", "lift_to_drag")),
            )
        return build_action_replay_config(
            obs_polling_freq=obs_polling_freq,
            action=agent["action"],
            trajectory_path=agent.get("trajectory_path"),
            rate_hz=agent.get("rate_hz"),
            on_exhausted=agent.get("on_exhausted", "hold"),
        )
    if agent_type == "ldmax_analysis":
        return _ldmax_analysis_config(agent, output_dir, obs_polling_freq, foil)
    raise ValueError(
        f"Unknown agent type {agent_type!r}; foil_control builds 'ppo', "
        "'dreamer', 'beacon', 'static', 'replay' and 'ldmax_analysis'."
    )


def _ldmax_analysis_config(
    agent: Mapping[str, Any],
    output_dir: str,
    obs_polling_freq: float,
    foil: Mapping[str, Any],
) -> dict[str, Any]:
    """The L/D analysis's config, its files in the run's own folder.

    Args:
        agent: The run config's ``agent`` section.
        output_dir: The run's output folder.
        obs_polling_freq: Configured polling rate.
        foil: The foil node's resolved config.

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
        obs_polling_freq=obs_polling_freq,
        artifacts_dir=output_dir,
        beacon={
            k: v for k, v in agent.items() if k not in _LDMAX_ANALYSIS_RUN_KEYS
        },
        foil=foil,
        objective=agent.get("objective", "lift_to_drag"),
    )


def _vision_config(
    config: Mapping[str, Any], observations: FoilObservations
) -> dict[str, Any] | None:
    """Resolve flow shape even when masking removes the need for a camera."""
    return observation_vision_config(
        config,
        names=observations.names,
        zero=observations.zero,
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
    )


def _image_logging_vision_config(
    config: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The camera for its logged images alone, when they are logged."""
    if (config["vision"].get("log_full_s") or {}).get("image") is None:
        return None
    return load_vision_config(
        estimator=str(config["agent"].get("estimator", "dis_jax")),
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
        overrides=deep_merge(dict(config["vision"]), IMAGE_LOGGING_STREAMS),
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
    mode = str(config["mode"])
    reward_fns = build_reward_fns(config["reward"])
    if mode not in reward_fns:
        raise ValueError(
            f"Unknown foil reward mode {mode!r}; select objective=<name>"
        )
    reset_home = agent_type != "ldmax_analysis"
    reference = config["reference"] if reset_home else None
    if (
        mode == "mean_lift_to_drag"
        and config["reward"]
        .get("mean_lift_to_drag", {})
        .get("subtract_initial_potential", False)
        and (
            not isinstance(reference, Mapping)
            or reference.get("topic") != Topics.LOADCELL_FORCES
        )
    ):
        raise ValueError(
            "reward.mean_lift_to_drag.subtract_initial_potential requires "
            "neutral reference collection with reference.topic=loadcell.forces"
        )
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
    observations = resolve_observations(
        agent,
        max_steps_per_episode,
        mean_lift_to_drag=mode == "mean_lift_to_drag",
    )
    force_mean = mode == "mean_lift_to_drag" or (
        "force_mean" in observations.names
        and "force_mean" not in observations.zero
    )
    vision_config = _vision_config(config, observations)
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
    # Without observed flow the camera still runs to log its images.
    if vision_config is None:
        vision_config = _image_logging_vision_config(config)

    agent_config = _agent_config(
        agent,
        max_steps_per_episode=max_steps_per_episode,
        output_dir=output_dir,
        obs_polling_freq=obs_polling_freq,
        foil=foil_config,
        observations=observations,
    )
    if mode == "mean_lift_to_drag":
        agent_config["env_wrapper_config"]["repeat_terminal_reward"] = False
    if agent_type == "beacon":
        max_episodes = int(agent["budget"])
    reset_settle_s = float(config["reset_settle_s"])
    home_settle_s = config.get("home_settle_s")
    if agent_type == "ldmax_analysis":
        max_episodes = int(agent["budget"])
    network_camera = _network_camera_config(
        config["network_camera"],
        output_dir,
        store_locally=bool(config["storage"]["enabled"]),
    )
    # Configure the propellers that drive the foil's inflow.
    propellers = build_motor_layout(
        prop_ids=[int(i) for i in config["propellers"]["prop_ids"]],
        prop_speeds_rpm=config["propellers"]["prop_speeds_rpm"],
        cylinder_ids=[],
        cylinder_max_rpm=0.0,
    )
    network = build_network_config(
        network_camera=network_camera is not None,
        vision=vision_config is not None,
        force_mean=force_mean,
    )
    agents_config = build_agents_config(mode, observations)
    return FoilRun(
        training_run_name=training_run_name,
        process_configs=build_process_configs(
            agent_type=agent_type,
            agent_config=agent_config,
            propellers=propellers,
            foil_config=foil_config,
            load_cell_config=load_cell_config,
            propeller_config=propeller_config,
            vision_config=vision_config,
            network_camera=network_camera,
            force_mean=force_mean,
        ),
        env_config=build_env_config(
            training_run_name=training_run_name,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            reset_settle_s=reset_settle_s,
            home_settle_s=(
                None if home_settle_s is None else float(home_settle_s)
            ),
            reference=reference,
            reset_home=reset_home,
            network_camera=network_camera is not None,
            reset_foil_targets=(
                agent_config.get("action") if agent_type == "replay" else None
            ),
            reset_agent=(
                Agents.AGENT_0
                if agent_type in {"beacon", "ldmax_analysis", "static"}
                else None
            ),
            experiment_name=EXPERIMENT_NAME,
            propellers=propellers,
            observe_flow=vision_config is not None,
            force_mean=force_mean,
            force_mean_warmup_readings=(
                config["reward"]
                .get("mean_lift_to_drag", {})
                .get("min_readings", 30)
                if mode == "mean_lift_to_drag"
                else 0
            ),
        ),
        agents_config=agents_config,
        reward_fns=reward_fns,
        wandb_extras={
            "agent": agent_type,
            "mode": mode,
            "reward": dict(config["reward"]),
            "observations": {
                "selected": list(observations.names),
                "zero": sorted(observations.zero),
                "shapes": observations.shapes,
                **(
                    {"estimator": agent.get("estimator", "dis_jax")}
                    if "flow" in observations.names
                    else {}
                ),
            },
            **(
                {"source_trial": agent_config["source_trial"]}
                if "source_trial" in agent_config
                else {}
            ),
            "foil": {
                "on_overcurrent": foil.on_overcurrent,
                "max_overcurrent_trips": foil.max_overcurrent_trips,
                "max_angle_deg": foil.max_angle_deg,
                "offset_deg": foil.offset_deg,
                "max_displacement_deg": foil.max_displacement_deg,
                "wall_limit_mm": foil.wall_limit_mm,
                "wall_violation": foil.wall_violation,
            },
        },
        store_locally=bool(config["storage"]["enabled"]),
        network_config=network,
    )


def _network_camera_config(
    network_camera: Mapping[str, Any], output_dir: str, *, store_locally: bool
) -> dict[str, Any] | None:
    """Configure the optional network camera for episode recording.

    Args:
        network_camera: The run config's ``network_camera`` section.
        output_dir: Run directory; clips go under ``videos/network_camera``.
        store_locally: Enable local media storage.

    Returns:
        The node's config, or None when ``network_camera.mode`` is ``none``.

    Raises:
        ValueError: On a mode other than none, image or video, or on image
            mode without the run's storage.
    """
    mode = str(network_camera["mode"])
    if mode not in ("none", "image", "video"):
        raise ValueError(
            f"network_camera.mode must be none, image or video, got {mode!r}."
        )
    if mode == "none":
        return None
    if mode == "image" and not store_locally:
        raise ValueError(
            "network_camera.mode=image requires storage.enabled=true "
            "to save episode images."
        )
    return load_network_recording_config(
        mode=mode,
        capture_at_s=float(network_camera["capture_at_s"]),
        video_dir=os.path.join(output_dir, NETWORK_CAMERA_VIDEOS),
        camera_config=dict(network_camera.get("camera_config", {})),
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
            network_config=run.network_config,
            process_configs=run.process_configs,
            env_config=run.env_config,
            launcher_fns=launcher_fns,
            reward_fns=run.reward_fns,
            agents_config=run.agents_config,
            wandb_extras=run.wandb_extras,
            log_tag=_LOG_TAG,
        )
    finally:
        if channel is not None:
            channel.close()


if __name__ == "__main__":
    main()
