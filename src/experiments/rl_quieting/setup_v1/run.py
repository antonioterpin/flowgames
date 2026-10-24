r"""Hydra entry point for the rl_quieting experiment (setup_v1).

The drag_control setup-v1 rig, scored by the camera instead of the torque
sensor: the agent commands the cylinders and is rewarded by a configurable
function of the flow field (``reward=`` and ``region=`` groups) the agent
also observes, estimated by ``agent.estimator``.

:func:`build_run` turns the config into the arguments of
:func:`run_flowgames_experiment`; :func:`main` attaches the run folder's
storage (:func:`attach_run_storage`) and runs them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import goggles as gg
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.rl_quieting.setup_v1.build_config import (
    REWARD_FN_NAME,
    MotorLayout,
    build_env_config,
    build_motor_layout,
    build_viewer_config,
)
from experiments.rl_quieting.setup_v1.configs.agents import (
    build_agents_config,
)
from experiments.rl_quieting.setup_v1.configs.network import (
    NETWORK_CONFIG,
    OBSERVATIONS,
    Topics,
)
from experiments.rl_quieting.setup_v1.launcher_fns import launcher_fns
from experiments.rl_quieting.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.rl_quieting.setup_v1.reward_fns import build_reward_fns
from experiments.rl_quieting.shared.flow_rewards import FlowRewardSpec
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.sine import parse_sine
from experiments.shared.viewer import maybe_add_viewer
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "rl_quieting"
_LOG_TAG: str = "rl_quieting"


def _container(node: Any) -> dict[str, Any]:
    """A resolved plain-dict copy of a config section.

    Args:
        node: An OmegaConf mapping node.

    Returns:
        The resolved section as a dict.
    """
    container = OmegaConf.to_container(node, resolve=True)
    assert isinstance(container, dict), "The section must be a mapping."
    return cast(dict[str, Any], container)


def reward_spec_from_config(cfg: DictConfig) -> FlowRewardSpec:
    """The reward spec: the ``reward`` group with the ``region`` group.

    Args:
        cfg: The run config.

    Returns:
        The validated reward spec.
    """
    return FlowRewardSpec.from_config(
        {**_container(cfg.reward), "region": _container(cfg.region)}
    )


def observations_from_config(cfg: DictConfig) -> frozenset[str]:
    """The agent's optional observation topics from ``agent.observations``.

    Args:
        cfg: The run config.

    Returns:
        The observation topics.

    Raises:
        ValueError: If a name is not an observation the agent can be sent.
    """
    names = [str(name) for name in cfg.agent.get("observations") or []]
    unknown = sorted(set(names) - set(OBSERVATIONS))
    if unknown:
        raise ValueError(
            f"Unknown agent.observations {unknown}; expected a subset of "
            f"{sorted(OBSERVATIONS)}."
        )
    return frozenset(OBSERVATIONS[name] for name in names)


def vision_overrides_from_config(cfg: DictConfig) -> dict[str, Any]:
    """The ``vision`` section plus what storage and the viewer need.

    Storage arms the vision node's periodic full-payload capture of the
    camera pair and the flow field (``log_full_s``), which the run folder's
    storage then writes as files. The viewer needs the pair published,
    downscaled to ``viewer_image_shape`` (the capture keeps full size).

    Args:
        cfg: The run config.

    Returns:
        The vision-node edits.
    """
    vision = _container(cfg.vision)
    if cfg.storage.enabled:
        vision["log_full_s"] = {
            "image": cfg.storage.image_period_s,
            "flow": cfg.storage.flow_period_s,
        }
    if cfg.viewer:
        vision["publish"] = {**vision.get("publish", {}), "image": True}
        vision["image_display_shape"] = [int(v) for v in cfg.viewer_image_shape]
    return vision


def attach_run_storage(output_dir: str) -> None:
    """Store every FlowGames event of the run in its output folder.

    ``log.jsonl`` holds the metrics (the reward each step, the reset
    baseline, flow statistics) and the paths of the captured payloads,
    the camera pairs under ``images/`` and the flow fields under
    ``vector_fields/`` (see :mod:`experiments.rl_quieting.setup_v1.plot`).

    Args:
        output_dir: The run's output folder.
    """
    gg.attach(
        # goggles keeps one handler per name, so each run folder gets its
        # own: a multirun's jobs share the process.
        gg.LocalStorageHandler(
            path=Path(output_dir), name=f"rl_quieting:{output_dir}"
        ),
        scopes=["flowgames"],
    )


def build_run(
    cfg: DictConfig, *, output_dir: str, timestamp: str
) -> dict[str, Any]:
    """Resolve the config into :func:`run_flowgames_experiment` arguments.

    Args:
        cfg: The run config.
        output_dir: The run's output directory (model and logs go here).
        timestamp: Run timestamp, part of the training run name.

    Returns:
        Keyword arguments for :func:`run_flowgames_experiment`.
    """
    agent_type = str(cfg.agent.type)
    observations = observations_from_config(cfg)
    estimator = str(cfg.agent.estimator)
    max_episodes = int(cfg.agent.max_episodes)
    max_steps_per_episode = int(cfg.max_steps_per_episode)

    layout: MotorLayout = build_motor_layout(
        prop_ids=list[int](cfg.propellers.prop_ids),
        prop_speeds_rpm=list[float](cfg.propellers.prop_speeds_rpm),
        cylinder_ids=list[int](cfg.cylinders.cylinder_ids),
        cylinder_max_rpm=float(cfg.cylinder_max_rpm),
    )
    reward_spec = reward_spec_from_config(cfg)

    dreamer_configs = (
        [str(name) for name in cfg.agent.dreamer_configs]
        if cfg.agent.get("dreamer_configs") is not None
        else None
    )
    dreamer_overrides = (
        _container(cfg.agent.dreamer_overrides)
        if cfg.agent.get("dreamer_overrides") is not None
        else None
    )
    load_model = cfg.agent.get("load_model")
    sine = (
        parse_sine(
            {"bias": 0.0, **_container(cfg.agent.sine)}, context="agent.sine"
        )
        if cfg.agent.get("sine") is not None
        else None
    )

    training_run_name = f"{agent_type}_quieting_{timestamp}"
    process_configs = build_process_configs(
        agent_type=agent_type,
        layout=layout,
        observations=observations,
        estimator=estimator,
        vision_overrides=vision_overrides_from_config(cfg),
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=os.path.join(output_dir, "model"),
        logdir=os.path.join(output_dir, "logs"),
        agent_load_model=str(load_model) if load_model is not None else None,
        dreamer_configs=dreamer_configs,
        dreamer_overrides=dreamer_overrides,
        sine=sine,
    )
    (
        launcher_registry,
        reward_registry,
        viewer_obs_spec,
        viewer_reward_key,
    ) = maybe_add_viewer(
        (
            build_viewer_config(layout, observations=observations)
            if cfg.viewer
            else None
        ),
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns=build_reward_fns(reward_spec, flow_topic=Topics.VISION_FLOW),
    )
    env_config = build_env_config(
        training_run_name=training_run_name,
        layout=layout,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        reset_settle_s=float(cfg.reset_settle_s),
        experiment_name=EXPERIMENT_NAME,
        reward_spec=reward_spec,
        baseline_skip_samples=int(cfg.baseline.skip_samples),
        baseline_n_samples=int(cfg.baseline.n_samples),
        running_nodes=list(process_configs),
    )
    return {
        "experiment_name": EXPERIMENT_NAME,
        "training_run_name": training_run_name,
        "network_config": NETWORK_CONFIG,
        "process_configs": process_configs,
        "env_config": env_config,
        "launcher_fns": launcher_registry,
        "reward_fns": reward_registry,
        "agents_config": build_agents_config(
            observations=observations,
            reward_fn=REWARD_FN_NAME,
            viewer_obs_spec=viewer_obs_spec,
            viewer_reward_key=viewer_reward_key,
        ),
        "wandb_extras": {
            "agent": agent_type,
            "observations": sorted(_container(cfg.agent)["observations"]),
            "estimator": estimator,
            "reward": _container(cfg.reward),
            "region": _container(cfg.region),
            "n_cylinders": layout.n_cylinders,
            "n_props": layout.n_props,
            "viewer": bool(cfg.viewer),
        },
        "log_tag": _LOG_TAG,
    }


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run a single rl_quieting training experiment.

    Args:
        cfg: Hydra config selecting the agent, reward, region and layout.
    """
    output_dir = HydraConfig.get().runtime.output_dir
    run = build_run(
        cfg,
        output_dir=output_dir,
        timestamp=main_process_timestamp(fmt="%Y%m%d_%H%M%S"),
    )
    if cfg.storage.enabled:
        attach_run_storage(output_dir)
    print(
        f"[{_LOG_TAG}] agent={cfg.agent.type} reward={dict(cfg.reward)} "
        f"region={list(cfg.region.boxes)} "
        f"estimator={cfg.agent.estimator} "
        f"n_cylinders={len(cfg.cylinders.cylinder_ids)}"
    )
    run_flowgames_experiment(**run)


if __name__ == "__main__":
    main()
