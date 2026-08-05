"""Atomic evaluator entry point for open_loop_optimization (setup_v0).

Loads a fully-resolved config from the YAML path given as argv[1],
delegates the shared trial loop to
:func:`experiments.open_loop_optimization.common.run_one.run_trial`,
and prints a single ``__FLOWGAMES_TEAM_SCORES__ {...}`` marker line to
stdout so the parent evaluator can pick up the per-team average reward.
"""

from __future__ import annotations

import json
import os
import socket
import sys

from omegaconf import OmegaConf

from experiments.open_loop_optimization.common.run_one import (
    TEAM_SCORES_MARKER,
    AgentServerConstants,
    run_trial,
)
from experiments.open_loop_optimization.setup_v0.build_config import (
    build_base_configs,
    build_viewer_config,
    teams_from_config,
)
from experiments.open_loop_optimization.setup_v0.configs.agents import (
    ENV_AGENT_RPC_PORT,
    ENV_AGENT_SERVER_NAME,
    SYNC_ACTIONS,
    SYNC_OBS,
    team_agent_id,
)
from experiments.open_loop_optimization.setup_v0.configs.network import (
    NETWORK_CONFIG,
)
from flowgames import settings
from flowgames.sim_water_channel.laws import get_law
from flowgames.sim_water_channel.rpc import ChannelStateServer

EXPERIMENT_NAME = "open_loop_optimization_v0"

_AGENT_SERVER = AgentServerConstants(
    env_agent_rpc_port=ENV_AGENT_RPC_PORT,
    env_agent_server_name=ENV_AGENT_SERVER_NAME,
    sync_actions=SYNC_ACTIONS,
    sync_obs=SYNC_OBS,
)

__all__ = ["EXPERIMENT_NAME", "TEAM_SCORES_MARKER", "run_one"]


def run_one(cfg_path: str) -> dict[str, float]:
    """Run a single trial and return the per-team average reward.

    Args:
        cfg_path: Path to the fully-resolved trial config YAML to load
            and run.

    Returns:
        Mapping of team name -> average reward over the trial episodes.
    """
    return run_trial(
        cfg_path=cfg_path,
        experiment_name=EXPERIMENT_NAME,
        run_name_prefix="olo_v0",
        network_config=NETWORK_CONFIG,
        agent_server=_AGENT_SERVER,
        build_base_configs=build_base_configs,
        teams_from_config=teams_from_config,
        team_agent_id=team_agent_id,
        build_viewer_config=build_viewer_config,
    )


def _free_port() -> int:
    """Return an OS-assigned free TCP port on localhost."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _maybe_start_channel(cfg_path: str) -> ChannelStateServer | None:
    """In sim, host the water-channel RPC so torque tracks the motor action.

    Reads the optional ``simulation`` block from the trial config; when present
    (and not on hardware) it starts a per-trial channel server running the
    named law and points the actuator/torque sim backends at it through the
    ``FLOWGAMES_CHANNEL_RPC`` env var (which spawned subprocesses inherit).

    Args:
        cfg_path: Path to the fully-resolved trial config YAML.

    Returns:
        The running channel server (close it after the trial), or ``None``
        when no coupling applies (hardware, or no ``simulation`` block).
    """
    if settings.RUN_ON_HARDWARE:
        return None
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    sim = cfg.get("simulation") if isinstance(cfg, dict) else None
    if not isinstance(sim, dict):
        return None
    port = _free_port()
    server = ChannelStateServer(
        update_state_fn=get_law(str(sim["law"])),
        sim_params=dict(sim.get("sim_params", {})),
        sensor_topics=[str(t) for t in sim.get("sensor_topics", ["torque"])],
        port=port,
    )
    server.start()
    address = f"127.0.0.1:{port}"
    os.environ["FLOWGAMES_CHANNEL_RPC"] = address
    settings.CHANNEL_RPC = address
    return server


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    channel = _maybe_start_channel(sys.argv[1])
    try:
        team_scores = run_one(sys.argv[1])
    finally:
        if channel is not None:
            channel.close()
    print(f"{TEAM_SCORES_MARKER} {json.dumps(team_scores)}")
    sys.stdout.flush()
    sys.stderr.flush()
    # Exit without interpreter cleanup: goggles' atexit backstop waits up
    # to 30 s for the logging host, which deliberately outlives this
    # process to finish dispatching and syncing the trial's W&B runs.
    # Everything the parent reads is flushed above, and the environment's
    # own teardown already ran inside run_one.
    os._exit(0)
