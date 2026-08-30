"""Shared agents config for drag_control experiments.

Both setup_v0 and setup_v1 run a single drag_control agent
(:data:`Agents.AGENT_0`) with the same env/agent bridge wiring and the
same base obs topics. The only setup-specific piece is the ``Topics``
enum supplying the topic names--each setup wraps this module and
passes its own ``Topics`` into :func:`build_drag_control_agents_config`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from experiments.shared.viewer import VIEWER_AGENT_ID
from flowgames.agents.types import AgentsConfig

__all__ = [
    "ENV_AGENT_RPC_PORT",
    "ENV_AGENT_SERVER_NAME",
    "GAME",
    "SYNC_ACTIONS",
    "SYNC_OBS",
    "VIDEO_LOGS",
    "Agents",
    "AgentsConfigBuilder",
    "build_drag_control_agents_config",
    "build_drag_control_obs_specs",
    "make_setup_agents_config_builder",
    "make_setup_obs_specs_builder",
]


class Agents:
    """Agent names used in drag control."""

    AGENT_0 = "agent0"


ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
SYNC_ACTIONS: bool = False
SYNC_OBS: bool = False
GAME: dict[str, str] = {Agents.AGENT_0: "default"}
VIDEO_LOGS: None = None


def build_drag_control_obs_specs(
    *,
    topics: Any,
    flow_field: bool,
) -> dict[str, list[str]]:
    """Build the observation topic list for the single drag_control agent.

    Args:
        topics: Setup-specific ``Topics`` class with attributes
            ``TORQUE_FILTERED``, ``MOTOR_SPEED``, ``PREVIOUS_ACTION``,
            and ``VISION_FLOW``.
        flow_field: If True, prepend the optical flow topic.

    Returns:
        Mapping from the single agent id to its observation topic list.
    """
    obs: list[str] = [
        topics.TORQUE_FILTERED,
        topics.MOTOR_SPEED,
        topics.PREVIOUS_ACTION,
    ]
    if flow_field:
        obs = [topics.VISION_FLOW, *obs]
    return {Agents.AGENT_0: obs}


def build_drag_control_agents_config(
    *,
    topics: Any,
    flow_field: bool,
    viewer_obs_spec: list[str] | None = None,
    viewer_reward_key: str | None = None,
) -> AgentsConfig:
    """Build :class:`AgentsConfig` toggling flow-field observations.

    Args:
        topics: Setup-specific ``Topics`` class with drag_control topic
            names (see :func:`build_drag_control_obs_specs`).
        flow_field: Whether the agent observes the optical flow grid.
        viewer_obs_spec: Observation spec of the viewer agent, or
            ``None`` when the run has no viewer. The viewer is async on
            obs and actions whatever the sync constants say: it is a
            display loop, so a barrier it joined would stall the agent.
        viewer_reward_key: The viewer's key into the run's reward
            registry; required exactly when ``viewer_obs_spec`` is set.

    Returns:
        The :class:`AgentsConfig` for the single drag_control agent,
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
    obs_specs = build_drag_control_obs_specs(
        topics=topics, flow_field=flow_field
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
        video_logs=VIDEO_LOGS,
    )


def make_setup_obs_specs_builder(
    topics: Any,
) -> Callable[[bool], dict[str, list[str]]]:
    """Bind ``topics`` into a ``build_obs_specs(flow_field)`` for one setup.

    Args:
        topics: Setup-specific ``Topics`` class with drag_control topic
            names (see :func:`build_drag_control_obs_specs`).

    Returns:
        A ``build_obs_specs(flow_field)`` builder closed over ``topics``.
    """

    def build_obs_specs(flow_field: bool) -> dict[str, list[str]]:
        """Observation topic list for the single agent.

        Args:
            flow_field: If True, prepend the optical flow topic.

        Returns:
            Mapping from the single agent id to its observation topics.
        """
        return build_drag_control_obs_specs(
            topics=topics, flow_field=flow_field
        )

    return build_obs_specs


class AgentsConfigBuilder(Protocol):
    """A setup's ``build_agents_config`` callable, ``topics`` pre-bound."""

    def __call__(
        self,
        flow_field: bool,
        *,
        viewer_obs_spec: list[str] | None = None,
        viewer_reward_key: str | None = None,
    ) -> AgentsConfig:
        """Build the setup's :class:`AgentsConfig`.

        Args:
            flow_field: Whether the agent observes the optical flow grid.
            viewer_obs_spec: Observation spec of the viewer agent, if any.
            viewer_reward_key: The viewer's reward key, if any.

        Returns:
            The assembled :class:`AgentsConfig`.
        """
        ...


def make_setup_agents_config_builder(
    topics: Any,
) -> AgentsConfigBuilder:
    """Bind ``topics`` into a ``build_agents_config(flow_field)`` builder.

    Args:
        topics: Setup-specific ``Topics`` class with drag_control topic
            names (see :func:`build_drag_control_obs_specs`).

    Returns:
        A ``build_agents_config(flow_field)`` builder closed over
        ``topics``.
    """

    def build_agents_config(
        flow_field: bool,
        *,
        viewer_obs_spec: list[str] | None = None,
        viewer_reward_key: str | None = None,
    ) -> AgentsConfig:
        """Build :class:`AgentsConfig` toggling flow-field observations.

        Args:
            flow_field: Whether the agent observes the optical flow grid.
            viewer_obs_spec: Observation spec of the viewer agent, or
                ``None`` when the run has no viewer.
            viewer_reward_key: The viewer's key into the run's reward
                registry; required exactly when ``viewer_obs_spec`` is
                set.

        Returns:
            The :class:`AgentsConfig` for the single drag_control agent,
            plus the viewer agent when a viewer spec is given.
        """
        return build_drag_control_agents_config(
            topics=topics,
            flow_field=flow_field,
            viewer_obs_spec=viewer_obs_spec,
            viewer_reward_key=viewer_reward_key,
        )

    return build_agents_config
