"""Agents config for a single cylinder-commanding agent.

drag_control and rl_quieting both run one agent (:data:`Agents.AGENT_0`)
with the same env/agent bridge wiring: it always observes the motor
speeds and its previous action, plus the optional observations a run
selects (the flow grid, the filtered torque). The only setup-specific
piece is the ``Topics`` class supplying the topic names, passed into
:func:`build_single_agent_config`.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from experiments.shared.viewer import VIEWER_AGENT_ID
from flowgames.agents.types import AgentsConfig, ObservationSpec

__all__ = [
    "ENV_AGENT_RPC_PORT",
    "ENV_AGENT_SERVER_NAME",
    "GAME",
    "SYNC_ACTIONS",
    "SYNC_OBS",
    "VIDEO_LOGS",
    "Agents",
    "build_single_agent_config",
    "build_single_agent_obs_specs",
]


class Agents:
    """Agent names of a single-agent run."""

    AGENT_0 = "agent0"


ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
SYNC_ACTIONS: bool = False
SYNC_OBS: bool = False
GAME: dict[str, str] = {Agents.AGENT_0: "default"}
VIDEO_LOGS: None = None


def build_single_agent_obs_specs(
    *,
    topics: Any,
    observations: Collection[str],
    include_default_feedback: bool = True,
) -> dict[str, ObservationSpec]:
    """Build the observation dictionaries for the single agent.

    Include the selected topics, plus motor feedback and previous action
    when requested by ``include_default_feedback``.

    Args:
        topics: Setup-specific ``Topics`` class with attributes
            ``TORQUE_FILTERED``, ``MOTOR_SPEED``, ``PREVIOUS_ACTION``,
            and ``VISION_FLOW``.
        observations: The optional observation topics, any of
            ``topics.VISION_FLOW`` and ``topics.TORQUE_FILTERED``.

    Returns:
        Mapping from the single agent id to its observation dictionaries.

    Raises:
        ValueError: If an observation is not one the agent can be sent.
    """
    available = [
        topics.VISION_FLOW, topics.TORQUE_FILTERED,
        topics.MOTOR_SPEED, topics.PREVIOUS_ACTION,
    ]
    selected = set(observations)
    if include_default_feedback:
        selected.update((topics.MOTOR_SPEED, topics.PREVIOUS_ACTION))
    unknown = sorted(selected - set(available))
    if unknown:
        raise ValueError(
            f"Unknown optional observations {unknown}; expected a subset "
            f"of {sorted(available)}."
        )
    return {
        Agents.AGENT_0: [
            {"topic": topic, "include_age": False}
            for topic in available
            if topic in selected
        ]
    }


def build_single_agent_config(
    *,
    topics: Any,
    observations: Collection[str],
    include_default_feedback: bool = True,
    reward_spec: list[str] | None = None,
    viewer_obs_spec: ObservationSpec | None = None,
    viewer_reward_key: str | None = None,
) -> AgentsConfig:
    """Build :class:`AgentsConfig` for the agent's observations.

    Args:
        topics: Setup-specific ``Topics`` class with the agent's topic
            names (see :func:`build_single_agent_obs_specs`).
        observations: The agent's optional observation topics (see
            :func:`build_single_agent_obs_specs`).
        reward_spec: Optional measurement topics required by the reward.
        viewer_obs_spec: Observation spec of the viewer agent, or
            ``None`` when the run has no viewer. The viewer is async on
            obs and actions whatever the sync constants say: it is a
            display loop, so a barrier it joined would stall the agent.
        viewer_reward_key: The viewer's key into the run's reward
            registry; required exactly when ``viewer_obs_spec`` is set.

    Returns:
        The :class:`AgentsConfig` for the single agent,
        plus the viewer agent when a viewer spec is given.

    Raises:
        ValueError: If only one of ``viewer_obs_spec`` and
            ``viewer_reward_key`` is provided.
    """
    if (viewer_obs_spec is None) != (viewer_reward_key is None):
        raise ValueError(
            "viewer_obs_spec and viewer_reward_key must be provided "
            "together."
        )
    game: dict[str, str] = dict(GAME)
    obs_specs = build_single_agent_obs_specs(
        topics=topics,
        observations=observations,
        include_default_feedback=include_default_feedback,
    )
    viewer_ids: set[str] = set()
    if viewer_obs_spec is not None and viewer_reward_key is not None:
        game[VIEWER_AGENT_ID] = viewer_reward_key
        obs_specs[VIEWER_AGENT_ID] = list(viewer_obs_spec)
        viewer_ids = {VIEWER_AGENT_ID}
    return AgentsConfig.make(
        env_agent_rpc_port=ENV_AGENT_RPC_PORT,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        obs_barrier=SYNC_OBS,
        async_obs_agents=viewer_ids if SYNC_OBS else set(game),
        async_action_agents=viewer_ids if SYNC_ACTIONS else set(game),
        game=game,
        obs_specs=obs_specs,
        reward_specs=(
            {Agents.AGENT_0: reward_spec} if reward_spec is not None else None
        ),
        video_logs=VIDEO_LOGS,
    )
