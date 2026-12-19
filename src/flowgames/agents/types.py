"""Dataclasses for agents configuration in FlowGames.

Defines AgentsConfig, AgentConfig, and VideoLogSpec for constructing per-agent
configurations from declarative configuration files (YAML or dict).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import goggles as gg

from flowgames.filters import parse_filter_configs
from flowgames.types import PHASE_CLOCK_OBS_KEY, UNSPECIFIED
from flowgames.validation import is_number

load_configuration = gg.load_configuration


class ObservationTopic(TypedDict):
    """A source topic and whether to include its age in seconds."""

    topic: str
    include_age: bool


ObservationSpec = list[ObservationTopic]


def observation_age_key(topic: str) -> str:
    """Return the derived observation key for a topic's age in seconds."""
    return f"{topic}_age_s"


def _validate_obs_spec(spec: ObservationSpec) -> None:
    """Validate topic entries and reject duplicate or colliding output keys."""
    if not isinstance(spec, list):
        raise ValueError("obs_spec must be a list of topic dictionaries")
    for entry in spec:
        if not isinstance(entry, dict) or set(entry) != {
            "topic",
            "include_age",
        }:
            raise ValueError(
                "Each obs_spec entry must be a dictionary with "
                "topic and include_age"
            )
        if not isinstance(entry["topic"], str):
            raise ValueError(
                "All observation topics in obs_specs must be strings."
            )
        if not isinstance(entry["include_age"], bool):
            raise ValueError("obs_spec include_age flags must be booleans")
    topics = {entry["topic"] for entry in spec}
    if len(topics) != len(spec):
        raise ValueError("obs_spec must not contain duplicate topics")
    collisions = {
        observation_age_key(entry["topic"])
        for entry in spec
        if entry["include_age"]
        and observation_age_key(entry["topic"]) in topics
    }
    if collisions:
        raise ValueError(f"Observation age key collision: {sorted(collisions)}")


@dataclass(frozen=True)
class VideoLogSpec:
    """Specification for logging a video from a topic.

    Attributes:
        num_frames: Number of frames to accumulate before logging a video.
        frame_shape:
            Needed to reshape the raw topic value into frames. Should be a tuple
            of ints,
            the reshape is done after applying the optional transform, so it
            should match the shape of the transformed value.
        transform:
            Optional callable applied to the raw topic value to produce
            a frame suitable for logging (e.g. flow -> RGB heatmap).
            If None, the raw topic value is used directly (after reshaping).
        format: Video format, either "mp4" or "gif".
        fps: Frames per second for the logged video.
    """

    num_frames: int
    frame_shape: tuple[int, ...] | list[int]
    transform: Callable[[Any], Any] | None = None
    format: Literal["mp4", "gif"] = "mp4"
    fps: int = 30

    def __post_init__(self):
        """Validate the VideoLogSpec fields."""
        if not isinstance(self.num_frames, int) or self.num_frames <= 0:
            raise ValueError(
                f"num_frames must be positive, got {self.num_frames}"
            )
        # Allow frame_shape to be provided as a list for convenience, but
        # convert it to a tuple and validate it
        if isinstance(self.frame_shape, list):
            object.__setattr__(self, "frame_shape", tuple(self.frame_shape))

        if not isinstance(self.frame_shape, tuple) or not all(
            isinstance(dim, int) and dim > 0 for dim in self.frame_shape
        ):
            raise ValueError(
                "frame_shape must be a tuple of positive integers, got "
                f"{self.frame_shape}"
            )
        if len(self.frame_shape) not in (2, 3):
            raise ValueError(
                "frame_shape must be of length 2 (grayscale) or 3 (color), got"
                f" length {len(self.frame_shape)}"
            )
        if self.transform is not None and not callable(self.transform):
            raise ValueError(
                "transform must be a callable or None, got "
                f"{type(self.transform)}"
            )
        if not isinstance(self.format, str):
            raise ValueError(
                f"format must be a string, got {type(self.format)}"
            )

        fmt = self.format.lower()
        if fmt not in ("mp4", "gif"):
            raise ValueError(
                f"format must be one of 'mp4' or 'gif', got {self.format}"
            )

        object.__setattr__(self, "format", fmt)
        if not isinstance(self.fps, int) or self.fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {self.fps}")


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for a single agent in FlowGames.

    Attributes:
        obs_spec: List of dictionaries with ``topic`` and ``include_age``.
            ``include_age=True`` adds a scalar ``<topic>_age_s`` observation,
            measured since env receipt.
        min_obs_interval_s: Minimum wall seconds between observation requests.
            Zero disables this pacing limit.
        min_action_interval_s: Minimum wall seconds between applied actions.
            Zero disables this pacing limit.
        reuse_observations: For async observations, allow complete deliveries
            using cached values after every required topic arrives once per
            episode. Freshness metadata still distinguishes new/stale values.
        reward_fn: The reward function identifier for the agent.
        reward_spec: Topics required once per episode for reward.
        obs_filters:
            A mapping from topic name to a callable that takes the topic's value
            and returns the transformed value.
            The callable can be a concatenation of multiple filters.
        action_filters:
            A mapping from topic name to a callable that takes the topic's value
            and returns the transformed value.
            The callable can be a concatenation of multiple filters.
        video_log:
            A mapping from topic name to a VideoLogSpec, specifying that the
            topic should be logged as a video.
        async_obs:
            If True, the agent never waits for the full obs spec or the
            cross-agent obs barrier: ``get_obs`` returns the observations that
            are currently available (partial is fine; values are not reset),
            with each topic's freshness state. A *complete* poll (full spec
            present) is a step — the agent gets its reward and the baseline
            resets; an incomplete poll returns the partial obs with no reward.
            If False, the agent waits until its entire obs spec is ready.
        async_actions:
            If True, the agent is excluded from the sync action barrier (it
            never blocks the other agents' actions; its own actions apply
            immediately).
        phase_clock_hz:
            Optional physical frequency for an episode-relative sine/cosine
            observation derived from the environment's episode clock.
    """

    obs_spec: ObservationSpec = field(default_factory=list)
    reward_spec: list[str] = field(default_factory=list)
    reward_fn: str = "zero_reward"
    obs_filters: dict[str, Callable[[Any], Any]] = field(default_factory=dict)
    action_filters: dict[str, Callable[[Any], Any]] = field(
        default_factory=dict
    )
    video_log: dict[str, VideoLogSpec] = field(default_factory=dict)
    async_obs: bool = False
    async_actions: bool = False
    phase_clock_hz: float | None = None
    min_obs_interval_s: float = 0.0
    min_action_interval_s: float = 0.0
    reuse_observations: bool = False

    def __post_init__(self) -> None:
        """Validate observation metadata, pacing, and phase-clock settings."""
        _validate_obs_spec(self.obs_spec)
        for name in ("min_obs_interval_s", "min_action_interval_s"):
            interval = getattr(self, name)
            if (
                isinstance(interval, bool)
                or not isinstance(interval, (int, float))
                or not math.isfinite(interval)
                or interval < 0.0
            ):
                raise ValueError(f"{name} must be a non-negative finite number")
        if not isinstance(self.reuse_observations, bool):
            raise ValueError("reuse_observations must be a boolean")
        if self.reuse_observations and not self.async_obs:
            raise ValueError("reuse_observations requires async_obs=True")
        frequency = self.phase_clock_hz
        if frequency is None:
            return
        if not is_number(frequency) or frequency <= 0.0:
            raise ValueError(
                "phase_clock_hz must be a positive finite number or None, "
                f"got {frequency!r}"
            )
        if PHASE_CLOCK_OBS_KEY in self.obs_topics:
            raise ValueError(
                f"'{PHASE_CLOCK_OBS_KEY}' is reserved "
                "for the derived phase-clock "
                "observation and cannot appear in obs_spec."
            )

    @property
    def obs_topics(self) -> list[str]:
        """Source topic names in observation order, excluding derived ages."""
        return [entry["topic"] for entry in self.obs_spec]

    def update(
        self,
        *,
        obs_spec: ObservationSpec | None = None,
        reward_spec: list[str] | None = None,
        reward_fn: str | None = None,
        obs_filters: dict[str, Callable[[Any], Any]] | None = None,
        action_filters: dict[str, Callable[[Any], Any]] | None = None,
        video_log: dict[str, VideoLogSpec] | None = None,
        async_obs: bool | None = None,
        async_actions: bool | None = None,
        phase_clock_hz: float | None | Any = UNSPECIFIED,
        min_obs_interval_s: float | None = None,
        min_action_interval_s: float | None = None,
        reuse_observations: bool | None = None,
    ) -> AgentConfig:
        """Update the AgentConfig with new values.

        Args:
            obs_spec: New observation specification.
            reward_spec: Topics required once per episode for reward.
            reward_fn: New reward function identifier.
            obs_filters: New observation filters.
            action_filters: New action filters.
            video_log: New video logging specifications.
            async_obs: New async-observations flag.
            async_actions: New async-actions flag.
            phase_clock_hz: New optional phase-clock frequency.
            min_obs_interval_s: New minimum observation-request interval.
            min_action_interval_s: New minimum applied-action interval.
            reuse_observations: New cached-observation delivery flag.

        Returns:
            AgentConfig: A new instance of AgentConfig with updated values.
        """
        return AgentConfig(
            obs_spec=obs_spec if obs_spec is not None else self.obs_spec,
            reward_spec=(
                reward_spec if reward_spec is not None else self.reward_spec
            ),
            reward_fn=reward_fn if reward_fn is not None else self.reward_fn,
            obs_filters=(
                obs_filters if obs_filters is not None else self.obs_filters
            ),
            action_filters=(
                action_filters
                if action_filters is not None
                else self.action_filters
            ),
            video_log=(video_log if video_log is not None else self.video_log),
            async_obs=async_obs if async_obs is not None else self.async_obs,
            async_actions=(
                async_actions
                if async_actions is not None
                else self.async_actions
            ),
            min_obs_interval_s=(
                self.min_obs_interval_s
                if min_obs_interval_s is None
                else min_obs_interval_s
            ),
            min_action_interval_s=(
                self.min_action_interval_s
                if min_action_interval_s is None
                else min_action_interval_s
            ),
            reuse_observations=(
                self.reuse_observations
                if reuse_observations is None
                else reuse_observations
            ),
            phase_clock_hz=(
                phase_clock_hz
                if phase_clock_hz is not UNSPECIFIED
                else self.phase_clock_hz
            ),
        )


def _validate_video_logs(
    video_logs: dict[str, dict[str, VideoLogSpec]] | None,
    obs_specs: Mapping[str, ObservationSpec],
) -> None:
    """Validate optional per-agent video logging specifications.

    Args:
        video_logs: Optional agent/topic mapping of video logging settings.
        obs_specs: Observation topics configured for each agent.

    Raises:
        ValueError: If the video mapping has invalid types, unknown agents or
            topics, or non-``VideoLogSpec`` values.
    """
    if video_logs is None:
        return
    if not isinstance(video_logs, dict):
        raise ValueError(
            f"video_logs must be a dictionary or None, got {type(video_logs)}"
        )

    for agent_id, topic_dict in video_logs.items():
        if not isinstance(topic_dict, dict):
            raise ValueError(
                "Values in video_logs must be dictionaries, got "
                f"{type(topic_dict)} for agent {agent_id}"
            )
        if not isinstance(agent_id, str):
            raise ValueError(
                "Agent IDs in video_logs must be strings, got "
                f"{type(agent_id)}"
            )
        if agent_id not in obs_specs:
            raise ValueError(
                f"Agent ID '{agent_id}' in video_logs not found in obs_specs."
            )
        for topic_name, spec in topic_dict.items():
            if topic_name not in {
                entry["topic"] for entry in obs_specs[agent_id]
            }:
                raise ValueError(
                    f"Topic name '{topic_name}' in video_logs for agent "
                    f"'{agent_id}' not found in its obs_spec."
                )
            if not isinstance(topic_name, str):
                raise ValueError(
                    "Topic names in video_logs must be strings, got "
                    f"{type(topic_name)} for agent {agent_id}"
                )
            if not isinstance(spec, VideoLogSpec):
                raise ValueError(
                    "Values in video_logs must be VideoLogSpecs, got"
                    f" {type(spec)} for topic {topic_name} of agent {agent_id}"
                )


def _validate_reward_specs(
    reward_specs: dict[str, list[str]] | None,
    obs_specs: Mapping[str, ObservationSpec],
) -> None:
    """Validate reward topics and their agent references.

    Args:
        reward_specs: Optional reward topics configured for each agent.
        obs_specs: Observation topics configured for each agent.

    Raises:
        ValueError: If reward specs have invalid types or unknown agent IDs.
    """
    if reward_specs is not None:
        if not isinstance(reward_specs, dict):
            raise ValueError(
                "reward_specs must be a dictionary or None, got "
                f"{type(reward_specs)}"
            )
        if not all(isinstance(value, list) for value in reward_specs.values()):
            raise ValueError("All values in reward_specs must be lists.")
        if not all(
            isinstance(topic, str)
            for topics in reward_specs.values()
            for topic in topics
        ):
            raise ValueError(
                "All reward topics in reward_specs must be strings."
            )
        unknown = reward_specs.keys() - obs_specs.keys()
        if unknown:
            raise ValueError(
                "reward_specs contains unknown agent IDs: " f"{sorted(unknown)}"
            )


def _validate_agents_make_inputs(
    *,
    obs_barrier: bool,
    env_agent_rpc_port: int,
    env_agent_server_name: str,
    game: str | dict[str, str],
    obs_specs: Mapping[str, ObservationSpec],
    reward_specs: dict[str, list[str]] | None = None,
    filters_config: dict | str | None,
    video_logs: dict[str, dict[str, VideoLogSpec]] | None,
    async_obs_agents: set[str] | None,
    async_action_agents: set[str] | None,
) -> None:
    """Validate the top-level inputs accepted by ``AgentsConfig.make``.

    Args:
        obs_barrier: Whether synchronous agents share an observation barrier.
        env_agent_rpc_port: Agent-environment RPC port.
        env_agent_server_name: Agent-environment RPC server name.
        game: Shared game name or per-agent game-name mapping.
        obs_specs: Observation topics configured for each agent.
        reward_specs: Optional reward topics configured for each agent.
        filters_config: Inline filter mapping, configuration path, or ``None``.
        video_logs: Optional agent/topic mapping of video logging settings.
        async_obs_agents: Agents excluded from observation synchronization.
        async_action_agents: Agents whose actions are asynchronous.

    Raises:
        ValueError: If an input has the wrong type or references an unknown
            agent or observation topic.
    """
    if not isinstance(obs_barrier, bool):
        raise ValueError(
            f"obs_barrier must be a boolean, got {type(obs_barrier)}"
        )
    if not isinstance(env_agent_rpc_port, int):
        raise ValueError(
            "env_agent_rpc_port must be an integer, got "
            f"{type(env_agent_rpc_port)}"
        )
    if not isinstance(env_agent_server_name, str):
        raise ValueError(
            "env_agent_server_name must be a string, got "
            f"{type(env_agent_server_name)}"
        )
    if not isinstance(game, (str, dict)):
        raise ValueError(
            f"game must be a string or a dictionary, got {type(game)}"
        )
    if not isinstance(obs_specs, dict):
        raise ValueError(
            f"obs_specs must be a dictionary, got {type(obs_specs)}"
        )
    for spec in obs_specs.values():
        _validate_obs_spec(spec)
    _validate_reward_specs(reward_specs, obs_specs)
    for arg_name, agent_set in (
        ("async_obs_agents", async_obs_agents),
        ("async_action_agents", async_action_agents),
    ):
        if agent_set is not None and not agent_set <= obs_specs.keys():
            raise ValueError(
                f"{arg_name} contains unknown agent IDs: "
                f"{sorted(agent_set - obs_specs.keys())}"
            )
    if filters_config is not None and not isinstance(
        filters_config, (str, dict)
    ):
        raise ValueError(
            "filters_config must be a string, a dictionary, or None, got "
            f"{type(filters_config)}"
        )
    _validate_video_logs(video_logs, obs_specs)


def _load_filters_config(
    filters_config: dict | str | None,
    obs_specs: Mapping[str, ObservationSpec],
) -> dict[str, dict]:
    """Load and validate the optional filter configuration.

    Args:
        filters_config: Inline filter mapping, configuration path, or ``None``.
        obs_specs: Observation topics configured for each agent.

    Returns:
        A validated per-agent filter configuration, or an empty mapping when
        filters are disabled.

    Raises:
        ValueError: If filters reference unknown agents or use invalid filter
            categories or topic mappings.
    """
    if filters_config is None:
        return {}
    filters_cfg = (
        load_configuration(filters_config)
        if isinstance(filters_config, str)
        else filters_config
    )
    unknown_agent_ids = [
        agent_id for agent_id in filters_cfg if agent_id not in obs_specs
    ]
    if unknown_agent_ids:
        raise ValueError(
            "Filters configuration contains unknown agent IDs: "
            f"{unknown_agent_ids}"
        )
    for agent_id, filter_types in filters_cfg.items():
        for filter_type, topic_filters in filter_types.items():
            if filter_type not in ("observation_filters", "action_filters"):
                raise ValueError(
                    f"Unknown filter type '{filter_type}' for agent {agent_id} "
                    "in filters configuration."
                )
            if not isinstance(topic_filters, dict):
                raise ValueError(
                    f"Filter type '{filter_type}' for agent {agent_id} must be "
                    "a dictionary mapping topic names to lists of filter "
                    "configurations."
                )
            if not all(
                isinstance(value, list) for value in topic_filters.values()
            ):
                raise ValueError(
                    f"All values in filter type '{filter_type}' for agent "
                    f"{agent_id} must be lists of filter configurations."
                )
    return filters_cfg


@dataclass(frozen=True)
class AgentsConfig:
    """Configuration for the agents in FlowGames.

    Manages the observation specifications and synchronization settings
    for multiple agents.

    Attributes:
        obs_barrier: The cross-agent observation barrier. When True, the
            sync-obs agents (those without ``async_obs``) wait for each other
            before any is marked ready. Async-obs agents are never part of it.
            There is no action counterpart to this flag: action sync is set
            per agent (``async_actions``).
        env_agent_rpc_port: Agent RPC port; zero selects an available port.
        env_agent_server_name: Server name for agent-environment communication.
        agents: Mapping of agent IDs to their configurations.
    """

    # --- Cross-agent observation barrier ---
    obs_barrier: bool

    # --- Agents configuration ---
    env_agent_rpc_port: int
    env_agent_server_name: str
    agents: dict[str, AgentConfig] = field(default_factory=dict)

    def update(
        self,
        *,
        obs_barrier: bool | None = None,
        env_agent_rpc_port: int | None = None,
        env_agent_server_name: str | None = None,
        agents: dict[str, AgentConfig] | None = None,
    ) -> AgentsConfig:
        """Update the AgentsConfig with new values.

        Args:
            obs_barrier: New obs_barrier value.
            env_agent_rpc_port: New communication port.
            env_agent_server_name: New server name.
            agents: New agents configuration.

        Returns:
            AgentsConfig: A new instance of AgentsConfig with updated values.
        """
        return AgentsConfig(
            obs_barrier=(
                obs_barrier if obs_barrier is not None else self.obs_barrier
            ),
            env_agent_rpc_port=(
                env_agent_rpc_port
                if env_agent_rpc_port is not None
                else self.env_agent_rpc_port
            ),
            env_agent_server_name=(
                env_agent_server_name
                if env_agent_server_name is not None
                else self.env_agent_server_name
            ),
            agents=agents if agents is not None else self.agents,
        )

    @classmethod
    def make(
        cls,
        *,
        obs_barrier: bool,
        env_agent_rpc_port: int = 0,
        env_agent_server_name: str,
        game: str | dict[str, str],
        obs_specs: Mapping[str, ObservationSpec],
        reward_specs: dict[str, list[str]] | None = None,
        filters_config: dict | str | None = None,
        video_logs: dict[str, dict[str, VideoLogSpec]] | None = None,
        async_obs_agents: set[str] | None = None,
        async_action_agents: set[str] | None = None,
        reuse_observations_agents: set[str] | None = None,
        min_obs_intervals_s: dict[str, float] | None = None,
        min_action_intervals_s: dict[str, float] | None = None,
    ) -> AgentsConfig:
        """Create an AgentsConfig from the provided parameters.

        Args:
            obs_barrier: Whether the sync-obs agents wait for each other (the
            cross-agent observation barrier). Per-agent obs/action sync is set
            via async_obs_agents / async_action_agents.
            env_agent_rpc_port: Agent RPC port; zero selects an available port.
            env_agent_server_name: Server name for agent-environment
            communication.
            game: Path to the reward functions configuration or a dictionary
            mapping agent IDs to their respective reward functions.
            obs_specs: Mapping of agent IDs to their observation specifications.
            reward_specs: Optional per-agent reward measurement requirements.
            filters_config: Optional path to filters configuration or a
            dictionary mapping agent IDs
                to a dictionary containing "observation_filters" and
                "action_filters" keys, that are
                dictionaries mapping topic names to a list of filter
                configurations.
            video_logs: Optional mapping of agent IDs to a dictionary mapping
            topic names to VideoLogSpecs, specifying that the topic should be
            logged as a video.
            async_obs_agents: Optional set of agent IDs with async
            observations (list an agent in both sets for fully async; see
            AgentConfig).
            async_action_agents: Optional set of agent IDs with async
            actions.
            reuse_observations_agents: Async-observation agents allowed to
                reuse cached samples for complete steps.
            min_obs_intervals_s: Optional minimum observation intervals by ID.
            min_action_intervals_s: Optional minimum action intervals by ID.

        Returns:
            AgentsConfig: The loaded agents configuration.
        """
        _validate_agents_make_inputs(
            obs_barrier=obs_barrier,
            env_agent_rpc_port=env_agent_rpc_port,
            env_agent_server_name=env_agent_server_name,
            game=game,
            obs_specs=obs_specs,
            reward_specs=reward_specs,
            filters_config=filters_config,
            video_logs=video_logs,
            async_obs_agents=async_obs_agents,
            async_action_agents=async_action_agents,
        )
        reuse_ids = reuse_observations_agents or set()
        obs_intervals = min_obs_intervals_s or {}
        action_intervals = min_action_intervals_s or {}
        for name, ids in (
            ("reuse_observations_agents", reuse_ids),
            ("min_obs_intervals_s", obs_intervals),
            ("min_action_intervals_s", action_intervals),
        ):
            unknown = set(ids) - obs_specs.keys()
            if unknown:
                raise ValueError(
                    f"{name} contains unknown agent IDs: {sorted(unknown)}"
                )
        reward_specs = reward_specs or {}
        async_obs_ids = async_obs_agents or set()
        async_action_ids = async_action_agents or set()
        game_config: dict[str, str] = (
            load_configuration(game) if isinstance(game, str) else game
        )
        filters_cfg = _load_filters_config(filters_config, obs_specs)

        agents: dict[str, AgentConfig] = {}
        for agent_id, obs_spec in obs_specs.items():
            try:
                reward_fn: str = game_config[agent_id]
            except KeyError as e:
                raise ValueError(
                    f"Reward function for agent {agent_id} not found in "
                    "game configuration."
                ) from e

            obs_filters: dict[str, Callable[[Any], Any]] = {}
            action_filters: dict[str, Callable[[Any], Any]] = {}
            agent_filters: dict[str, dict] = filters_cfg.get(agent_id, {})

            # Compile observation filters
            obs_configs: dict[str, list] = agent_filters.get(
                "observation_filters", {}
            )
            for topic, configs in obs_configs.items():
                if topic not in {entry["topic"] for entry in obs_spec}:
                    raise ValueError(
                        "Observation filters for unknown topic "
                        f"'{topic}' for agent {agent_id}."
                    )
                step: Callable[[Any], Any] | None = cls._compile_filter_step(
                    configs
                )
                if step is not None:
                    obs_filters[topic] = step

            # Compile action filters
            action_configs: dict[str, list] = agent_filters.get(
                "action_filters", {}
            )
            for topic, configs in action_configs.items():
                step = cls._compile_filter_step(configs)
                if step is not None:
                    action_filters[topic] = step

            agents[agent_id] = AgentConfig(
                obs_spec=obs_spec,
                reward_spec=reward_specs.get(agent_id, []),
                reward_fn=reward_fn,
                obs_filters=obs_filters,
                action_filters=action_filters,
                video_log=(
                    video_logs.get(agent_id, {})
                    if video_logs is not None
                    else {}
                ),
                async_obs=agent_id in async_obs_ids,
                async_actions=agent_id in async_action_ids,
                reuse_observations=agent_id in reuse_ids,
                min_obs_interval_s=obs_intervals.get(agent_id, 0.0),
                min_action_interval_s=action_intervals.get(agent_id, 0.0),
            )

        return cls(
            obs_barrier=obs_barrier,
            env_agent_rpc_port=env_agent_rpc_port,
            env_agent_server_name=env_agent_server_name,
            agents=agents,
        )

    @staticmethod
    def _compile_filter_step(
        configs: list[dict[str, Any]],
    ) -> Callable[[Any], Any] | None:
        """Compile a list of filter configurations into a single filter step.

        Args:
            configs: List of filter configurations.

        Returns:
            A callable filter step or None if an empty list is provided.
        """
        if not configs:
            return None
        # flowgames.environment imports this module, so the filter registry
        # is resolved on use rather than at import time.
        from flowgames.environment.filters import (  # noqa: PLC0415
            FLOWGAMES_FILTERS,
        )

        filters = parse_filter_configs(
            configs, available_filters=FLOWGAMES_FILTERS
        )
        return gg.filters.create_concat_filter(
            filters, available_filters=FLOWGAMES_FILTERS
        ).step
