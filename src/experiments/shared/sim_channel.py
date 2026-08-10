"""Shared simulated water-channel and torque configuration helpers."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from experiments.shared.composition import load_shared_config
from flowgames import settings
from flowgames.sim_water_channel.laws import get_law
from flowgames.sim_water_channel.rpc import ChannelStateServer

_SIM_TORQUE_AVG_WINDOW = 30

__all__ = [
    "maybe_start_channel",
    "resolve_sim_params",
    "torque_sensor_config",
]


def torque_sensor_config(shared_cfg_dir: str) -> dict[str, Any]:
    """Return hardware torque config or its short-lag simulation variant."""
    del shared_cfg_dir  # the shared loader owns the location
    config: dict[str, Any] = load_shared_config("torque_sensor")
    if settings.RUN_ON_HARDWARE:
        return config
    config["filter_configs"] = [
        {"type": "ScaleFilter", "parameters": {"scale": -1.0}},
        {
            "type": "AverageFilter",
            "parameters": {"window_size": _SIM_TORQUE_AVG_WINDOW},
        },
    ]
    config["sim_config"] = {"sin_amplitude": 0.0}
    return config


def resolve_sim_params(
    config: dict[Any, Any], simulation: dict[Any, Any]
) -> dict[str, Any]:
    """Fold shared physical geometry into water-channel law parameters."""
    params = dict(simulation.get("sim_params", {}))
    geometry = config.get("geometry")
    if isinstance(geometry, dict):
        if "cylinders" in geometry:
            params.setdefault("cylinder_ids", list(geometry["cylinders"]))
        if "propellers" in geometry:
            params.setdefault("propeller_ids", list(geometry["propellers"]))
    return params


def maybe_start_channel(
    config: str | Path | dict[str, Any],
) -> ChannelStateServer | None:
    """Start a simulated water-channel server from a path or resolved config."""
    if settings.RUN_ON_HARDWARE:
        return None
    if isinstance(config, (str, Path)):
        loaded = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
        if not isinstance(loaded, dict):
            return None
        resolved_config = loaded
    else:
        resolved_config = config
    simulation = resolved_config.get("simulation")
    if not isinstance(simulation, dict):
        return None
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = ChannelStateServer(
        update_state_fn=get_law(str(simulation["law"])),
        sim_params=resolve_sim_params(resolved_config, simulation),
        sensor_topics=[
            str(topic) for topic in simulation.get("sensor_topics", ["torque"])
        ],
        port=port,
    )
    server.start()
    address = f"127.0.0.1:{port}"
    os.environ["FLOWGAMES_CHANNEL_RPC"] = address
    settings.CHANNEL_RPC = address
    return server
