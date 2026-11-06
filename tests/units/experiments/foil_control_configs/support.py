"""Shared foil configuration fixtures."""

from __future__ import annotations

from typing import Any, cast

from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1.build_config import build_env_config
from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
)
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.node_configs import load_network_recording_config
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.load_cell_launcher import (
    parse_load_cell_config,
)

_PROPELLERS = build_motor_layout(
    prop_ids=[19, 22],
    prop_speeds_rpm=[-300.0, 250.0],
    cylinder_ids=[],
    cylinder_max_rpm=0.0,
)


def _env_config(**overrides: Any) -> dict[str, Any]:
    """The environment's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "training_run_name": "foil_test_run",
        "max_episodes": 3,
        "max_steps_per_episode": 300,
        "reset_settle_s": 0.5,
        "experiment_name": "foil_control",
        "propellers": _PROPELLERS,
    }
    return build_env_config(**{**settings, **overrides})


def _composed() -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


def _subscribers(
    publisher: str, topic: str, network: Any = NETWORK_CONFIG
) -> list[tuple[str, str]]:
    """Who hears ``topic`` from ``publisher``, and on which callback."""
    subscriptions = network.get_publishers_for_node(publisher)
    return [(s.actor, s.cb_name) for s in subscriptions.get(topic, [])]


def _processes() -> dict[str, dict[str, Any]]:
    """The run's processes, with a PPO agent."""
    return build_process_configs(
        agent_type="ppo",
        agent_config={"policy": "MlpPolicy"},
        propellers=_PROPELLERS,
        foil_config={
            **load_shared_config("kstx06plus"),
            "on_overcurrent": "continue",
            "max_overcurrent_trips": 2,
            "max_angle_deg": 7.5,
        },
    )


def _load_cell() -> LoadCellConfig:
    """The load cell's config, as its process parses it."""
    return parse_load_cell_config(_processes()[Nodes.LOADCELL]["config"])


_VIDEOS = "run/videos/network_camera"


def _netcam(mode: str) -> dict[str, Any]:
    """Build camera settings for the process configuration checks."""
    return load_network_recording_config(
        mode=mode, capture_at_s=30.0, video_dir=_VIDEOS
    )
