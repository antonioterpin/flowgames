r"""Hydra entry point for multielementwing_control (setup_v1).

Trains a Dreamer agent that commands the pose of the active elements
``1..active_elements`` of the multielementwing in the flow of the selected
``propellers`` preset, and rewards it on their lift-to-drag ratio.

Usage:

.. code-block:: console

    $ uv run python -m experiments.multielementwing_control.setup_v1.run
    $ FLOWGAMES_SIM=true uv run python -m \
        experiments.multielementwing_control.setup_v1.run \
        agent.max_episodes=2 max_steps_per_episode=30 reset_settle_s=1 \
        +agent.dreamer_overrides.jax.platform=cpu \
        "+agent.dreamer_overrides.jax.train_devices=[0]"

On CPU there is one JAX device, so the policy and the training share it.
"""

from __future__ import annotations

import os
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
from experiments.multielementwing_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
)
from experiments.multielementwing_control.setup_v1.filters import (
    check_active_elements,
)
from experiments.multielementwing_control.setup_v1.launcher_fns import (
    launcher_fns,
)
from experiments.multielementwing_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.multielementwing_control.setup_v1.reward_fns import (
    build_reward_fns,
)
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.isolated_run import free_ports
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
    max_episodes = int(agent.max_episodes)
    max_steps_per_episode = int(cfg.max_steps_per_episode)
    control_hz = float(cfg.control_hz)
    wing = _container(cfg.multielementwing)
    layout = build_propeller_layout(
        prop_ids=[int(i) for i in cfg.propellers.prop_ids],
        prop_speeds_rpm=[float(s) for s in cfg.propellers.prop_speeds_rpm],
    )
    load_model = agent.get("load_model")
    training_run_name = (
        f"{agent.type}_multielementwing_"
        f"{main_process_timestamp(fmt='%Y%m%d_%H%M%S')}"
    )
    process_configs = build_process_configs(
        active_elements=active_elements,
        layout=layout,
        control_hz=control_hz,
        multielementwing=wing,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        model_save_path=os.path.join(output_dir, "model"),
        logdir=os.path.join(output_dir, "logs"),
        dreamer_configs=[str(name) for name in agent.dreamer_configs],
        dreamer_overrides=_container(agent.get("dreamer_overrides", {})),
        model_load_path=None if load_model is None else str(load_model),
    )
    env_config = build_env_config(
        training_run_name=training_run_name,
        layout=layout,
        home_values=home_command(
            wing["home_pose"], wing["coord_min"], wing["coord_max"]
        ),
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        reset_settle_s=float(cfg.reset_settle_s),
        experiment_name=EXPERIMENT_NAME,
    )
    component_ports = {node.port for node in NETWORK_CONFIG.nodes.values()}
    rpc_port = cfg.agent_rpc_port
    if rpc_port is None:
        rpc_port = next(
            port
            for port in free_ports(len(component_ports) + 1)
            if port not in component_ports
        )
    if (
        isinstance(rpc_port, bool)
        or not isinstance(rpc_port, int)
        or not 0 < rpc_port < 65536
        or rpc_port in component_ports
    ):
        raise ValueError(
            "agent_rpc_port must be a valid port distinct from component ports"
        )
    return {
        "experiment_name": EXPERIMENT_NAME,
        "training_run_name": training_run_name,
        "network_config": NETWORK_CONFIG,
        "process_configs": process_configs,
        "env_config": env_config,
        "launcher_fns": launcher_fns,
        "reward_fns": build_reward_fns(
            agent_id=Agents.AGENT_0,
            active_elements=active_elements,
            control_hz=control_hz,
            **_container(cfg.reward),
        ),
        "agents_config": build_agents_config().update(
            env_agent_rpc_port=rpc_port
        ),
        "wandb_extras": {
            "agent": str(agent.type),
            "active_elements": active_elements,
            "prop_ids": layout.motor_ids,
            "home_pose": wing["home_pose"],
        },
        "log_tag": _LOG_TAG,
    }


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one multielementwing_control training experiment.

    Args:
        cfg: Hydra config selecting the agent and the propeller preset.
    """
    run = build_run(cfg, HydraConfig.get().runtime.output_dir)
    attach_console()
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
