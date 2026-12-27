"""drag_control's view of the shared single-agent config.

Both setups run the single agent of :mod:`experiments.shared.agents_config`;
``agent.observations`` names its optional observations (``torque``, the
filtered torque that is also the reward signal, and ``flow``, the flow
grid), mapped to topics by :func:`drag_control_observations`. Each setup
binds its own ``Topics``
through :func:`make_setup_agents_config_builder` /
:func:`make_setup_obs_specs_builder`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import Any, Protocol

from experiments.shared.agents_config import (
    ENV_AGENT_RPC_PORT,
    ENV_AGENT_SERVER_NAME,
    GAME,
    SYNC_ACTIONS,
    SYNC_OBS,
    VIDEO_LOGS,
    Agents,
    build_single_agent_config,
    build_single_agent_obs_specs,
)
from flowgames.agents.types import AgentsConfig, ObservationSpec

__all__ = [
    "ENV_AGENT_RPC_PORT",
    "ENV_AGENT_SERVER_NAME",
    "GAME",
    "SYNC_ACTIONS",
    "SYNC_OBS",
    "VIDEO_LOGS",
    "Agents",
    "AgentsConfigBuilder",
    "drag_control_observations",
    "make_setup_agents_config_builder",
    "make_setup_obs_specs_builder",
    "select_feedback_observations",
]


def drag_control_observations(
    *, topics: Any, names: Iterable[str]
) -> frozenset[str]:
    """The optional observation topics named by ``agent.observations``.

    Args:
        topics: Setup-specific ``Topics`` class.
        names: Observation names: ``torque`` (the filtered torque) and/or
            ``flow`` (the optical flow grid).

    Returns:
        The named observation topics.

    Raises:
        ValueError: If a name is not an observation the agent can be sent.
    """
    by_name = {"flow": topics.VISION_FLOW, "torque": topics.TORQUE_FILTERED}
    names = [str(name) for name in names]
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise ValueError(
            f"Unknown agent.observations {unknown}; expected a subset of "
            f"{sorted(by_name)}."
        )
    return frozenset(by_name[name] for name in names)


def select_feedback_observations(
    *,
    topics: Any,
    names: Collection[str],
    agents_config: AgentsConfig,
    process_configs: dict[str, dict[str, Any]],
) -> AgentsConfig:
    """Select feedback topics in both the environment and agent wrapper."""
    by_name = {
        "motor_speed": topics.MOTOR_SPEED,
        "previous_action": topics.PREVIOUS_ACTION,
    }
    unknown = sorted(set(names) - by_name.keys())
    if unknown:
        raise ValueError(f"Unknown feedback_observations: {unknown}")
    excluded = {topic for name, topic in by_name.items() if name not in names}
    if not excluded:
        return agents_config
    agent = agents_config.agents[Agents.AGENT_0]
    shapes = process_configs[Agents.AGENT_0]["config"]["env_wrapper_config"][
        "obs_shapes"
    ]
    for topic in excluded:
        shapes.pop(topic, None)
    return agents_config.update(
        agents={
            **agents_config.agents,
            Agents.AGENT_0: agent.update(
                obs_spec=[
                    entry
                    for entry in agent.obs_spec
                    if entry["topic"] not in excluded
                ]
            ),
        }
    )


def make_setup_obs_specs_builder(
    topics: Any,
) -> Callable[[Collection[str]], dict[str, ObservationSpec]]:
    """Bind ``topics`` into a ``build_obs_specs(observations)`` for a setup.

    Args:
        topics: Setup-specific ``Topics`` class with drag_control topic
            names (see :func:`build_single_agent_obs_specs`).

    Returns:
        A ``build_obs_specs(observations)`` builder closed over ``topics``.
    """

    def build_obs_specs(
        observations: Collection[str],
    ) -> dict[str, ObservationSpec]:
        """Observation dictionaries for the single agent.

        Args:
            observations: The agent's optional observation topics.

        Returns:
            Mapping from the single agent id to its observation dictionaries.
        """
        return build_single_agent_obs_specs(
            topics=topics,
            observations=observations,
        )

    return build_obs_specs


class AgentsConfigBuilder(Protocol):
    """A setup's ``build_agents_config`` callable, ``topics`` pre-bound."""

    def __call__(
        self,
        observations: Collection[str],
        *,
        viewer_obs_spec: ObservationSpec | None = None,
        viewer_reward_key: str | None = None,
    ) -> AgentsConfig:
        """Build the setup's :class:`AgentsConfig`.

        Args:
            observations: The agent's optional observation topics.
            viewer_obs_spec: Observation spec of the viewer agent, if any.
            viewer_reward_key: The viewer's reward key, if any.

        Returns:
            The assembled :class:`AgentsConfig`.
        """
        ...


def make_setup_agents_config_builder(
    topics: Any,
) -> AgentsConfigBuilder:
    """Bind ``topics`` into a ``build_agents_config(observations)`` builder.

    Args:
        topics: Setup-specific ``Topics`` class with drag_control topic
            names (see :func:`build_single_agent_obs_specs`).

    Returns:
        A ``build_agents_config(observations)`` builder closed over
        ``topics``.
    """

    def build_agents_config(
        observations: Collection[str],
        *,
        viewer_obs_spec: ObservationSpec | None = None,
        viewer_reward_key: str | None = None,
    ) -> AgentsConfig:
        """Build :class:`AgentsConfig` for the agent's observations.

        Args:
            observations: The agent's optional observation topics.
            viewer_obs_spec: Observation spec of the viewer agent, or
                ``None`` when the run has no viewer.
            viewer_reward_key: The viewer's key into the run's reward
                registry; required exactly when ``viewer_obs_spec`` is
                set.

        Returns:
            The :class:`AgentsConfig` for the single drag_control agent,
            plus the viewer agent when a viewer spec is given.
        """
        return build_single_agent_config(
            topics=topics,
            observations=observations,
            reward_spec=[topics.TORQUE_FILTERED],
            viewer_obs_spec=viewer_obs_spec,
            viewer_reward_key=viewer_reward_key,
        )

    return build_agents_config
