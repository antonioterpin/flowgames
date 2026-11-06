"""Agents config for multielementwing_control (setup_v1)."""

from __future__ import annotations

import os
from typing import Any

from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.multielementwing_control.setup_v1.filters import (
    observation_names,
    pose_names,
)
from experiments.multielementwing_control.setup_v1.forces import WingForces
from experiments.multielementwing_control.setup_v1.observations import (
    WingObservations,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.network import offset_port
from flowgames.validation import is_number

ENV_AGENT_RPC_PORT: int = int(os.getenv("FLOWGAMES_AGENT_RPC_PORT", "0"))
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
REWARD_FN: str = "lift_to_drag"


class Agents:
    """Agent names used in multielementwing control."""

    AGENT_0 = "agent0"


def build_agents_config(
    *,
    control_hz: float = 30.0,
    rpc_port: int | None = None,
    mode: str = REWARD_FN,
    force_selection: WingForces | None = None,
    observations: WingObservations | None = None,
) -> AgentsConfig:
    """Build the config of the single agent.

    Observations and actions are asynchronous and paced at the control rate.

    Args:
        control_hz: Maximum action and observation rate in Hz.
        rpc_port: Explicit RPC port, or the environment default if None.
            Zero leaves allocation to the environment.
        mode: Selected force objective.
        force_selection: Also observe selected forces for pose searches.
        observations: Selected policy inputs; None retains the default vector.

    Returns:
        The :class:`AgentsConfig` of the run.
    """
    if not is_number(control_hz) or control_hz <= 0:
        raise ValueError("control_hz must be finite and positive")
    port = ENV_AGENT_RPC_PORT if rpc_port is None else rpc_port
    offset_port(port, name="agent_rpc_port")
    game = {Agents.AGENT_0: mode}
    agents = AgentsConfig.make(
        env_agent_rpc_port=port,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        obs_barrier=False,
        async_obs_agents=set(game),
        async_action_agents=set(game),
        game=game,
        obs_specs={
            Agents.AGENT_0: [
                {"topic": topic, "include_age": False}
                for topic in (
                    observations.sources
                    if observations
                    else [Topics.OBSERVATION]
                )
            ]
        },
        reward_specs={Agents.AGENT_0: [Topics.FEEDBACK]},
        min_obs_intervals_s={Agents.AGENT_0: 1.0 / control_hz},
        min_action_intervals_s={Agents.AGENT_0: 1.0 / control_hz},
        video_logs=None,
    )

    if force_selection is not None:
        agent = agents.agents[Agents.AGENT_0]
        agent.obs_spec.append({"topic": Topics.FEEDBACK, "include_age": False})
        agent.obs_filters[Topics.FEEDBACK] = force_selection.search_observation
    return agents


def build_env_wrapper_config(
    active_elements: int,
    control_hz: float,
    observations: WingObservations | None = None,
) -> dict[str, Any]:
    """Describe active coordinate actions and per-wing observations."""
    return {
        "agent_id": Agents.AGENT_0,
        "env_node_name": Nodes.ENV,
        "obs_polling_freq": 3.0 * control_hz,
        "action_descriptions": {
            Topics.ACTION: {
                "type": "continuous",
                "size": len(pose_names(active_elements)),
            }
        },
        "obs_shapes": (
            observations.shapes
            if observations
            else {
                Topics.OBSERVATION: (len(observation_names(active_elements)),)
            }
        ),
        **({"observation_transform": observations} if observations else {}),
    }
