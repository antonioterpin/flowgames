"""Dataclasses used in FlowGames environment.

This module contains dataclasses that hold:
- action definitions
- observation definitions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import numpy as np
from jax import Array as JaxArray
from jax import tree_util

from flowgames.types import UNSPECIFIED, ActionValue, ObservationValue

COMPONENT_LIFECYCLE_COMMANDS = ["stop", "stop_episode", "start_episode"]


def _leaf_to_numpy(x: Any) -> Any:
    """Convert JAX device arrays to host NumPy arrays; pass others through.

    Args:
        x: Input value.

    Returns:
        Converted value.
    """
    if isinstance(x, jax.Array):
        return jax.device_get(x)  # returns a NumPy array on host
    return x


def _leaf_to_jax(x: Any) -> Any:
    """Convert NumPy arrays to JAX arrays via device_put; pass others through.

    Args:
        x: Input value.

    Returns:
        Converted value.
    """
    if isinstance(x, np.ndarray):
        return jax.device_put(x)  # returns a JAX array on device
    return x


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FlowGamesAction:
    """Action container for a FlowGames agent.

    Attributes:
        agent_id: Identifier for the agent performing the action.
        actions: A dictionary mapping actuator names to their corresponding
        action values.

    Note: Not all fields need to be populated at once.
    """

    # --- Agent ID ---
    agent_id: str

    # --- Actions ---
    actions: dict[str, ActionValue] = field(default_factory=dict)

    def __post_init__(self):
        """Validate the types of the fields."""
        if not isinstance(self.agent_id, str):
            raise ValueError("agent_id must be a string")

        if not isinstance(self.actions, dict):
            raise ValueError("actions must be a dict")

        for k in self.actions.keys():
            if not isinstance(k, str):
                raise ValueError("action keys must be strings")

    def tree_flatten(self) -> tuple[tuple[Any, ...], Any]:
        """Flatten the FlowGamesAction for JAX tree utilities."""
        children = (self.actions,)
        aux_data = self.agent_id
        return children, aux_data

    @classmethod
    def tree_unflatten(
        cls, aux_data: Any, children: tuple[Any, ...]
    ) -> FlowGamesAction:
        """Unflatten the FlowGamesAction from JAX tree utilities."""
        (actions,) = children
        agent_id = aux_data
        return cls(agent_id=agent_id, actions=actions)

    def to_dict(self) -> dict[str, Any]:
        """Convert the FlowGamesAction to a dictionary.

        Returns:
            A dictionary representation of the FlowGamesAction.
        """
        return {
            "agent_id": self.agent_id,
            "actions": self.actions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowGamesAction:
        """Create a FlowGamesAction from a dictionary.

        Args:
            data: A dictionary representation of a FlowGamesAction.

        Returns:
            A FlowGamesAction instance.
        """
        return cls(
            agent_id=data["agent_id"],
            actions=data["actions"],
        )

    def update(
        self,
        *,
        agent_id: str | None = None,
        actions: dict[str, ActionValue] | None = None,
    ) -> FlowGamesAction:
        """Change the action fields in the current action.

        Args:
            agent_id: New agent ID (if any).
            actions: New action commands (if any).

        Returns:
            A new FlowGamesAction with the new fields added.
        """
        return FlowGamesAction(
            agent_id=agent_id if agent_id is not None else self.agent_id,
            actions=actions if actions is not None else self.actions,
        )

    def as_numpy(self) -> FlowGamesAction:
        """Convert all jax arrays in actions to numpy arrays."""
        return self.update(
            actions=tree_util.tree_map(_leaf_to_numpy, self.actions)
        )

    def as_jax(self) -> FlowGamesAction:
        """Convert all numpy arrays in actions to jax arrays."""
        return self.update(
            actions=tree_util.tree_map(_leaf_to_jax, self.actions)
        )


_BOOL_LIKE = (bool, np.bool_, JaxArray)
_OBSERVATION_VALUE_TYPES = (
    float,
    int,
    bool,
    np.generic,
    np.ndarray,
    jax.Array,
    type(None),
)


def _require_bool_like(value: Any, name: str) -> None:
    """Raise unless the value is bool-like or a JAX scalar.

    Args:
        value: The field value to check.
        name: The field name, used in the error message.
    """
    if not isinstance(value, _BOOL_LIKE):
        raise ValueError(f"{name} must be bool-like or a JAX scalar")


def _require_observation(observation: Any) -> None:
    """Raise unless the observation is None or a string-keyed value mapping.

    Args:
        observation: The observation field value to check.
    """
    if observation is None:
        return
    if not isinstance(observation, dict):
        raise ValueError("observation must be a dict or None")
    for key, value in observation.items():
        if not isinstance(key, str):
            raise ValueError("observation keys must be strings")
        if not isinstance(value, _OBSERVATION_VALUE_TYPES):
            raise ValueError(
                "observation values must be bool/scalar-like, "
                "array-like, or None"
            )


def _require_topic_pairs(pairs: Any, value_type: type, message: str) -> None:
    """Raise unless pairs is None or a tuple of (topic, value) pairs.

    Args:
        pairs: The field value to check.
        value_type: The type each pair's second element must have.
        message: The error message raised when the shape does not hold.
    """
    if pairs is None:
        return
    if not isinstance(pairs, tuple) or not all(
        isinstance(pair, tuple)
        and len(pair) == 2
        and isinstance(pair[0], str)
        and isinstance(pair[1], value_type)
        for pair in pairs
    ):
        raise ValueError(message)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FlowGamesFeedback:
    """Feedback container from a FlowGames environment.

    Attributes:
        observation: A dictionary mapping observation topic names to their
        values.
        reward: The scalar reward for the agent at this step (only on a
        complete delivery; None otherwise).
        ready: Whether an observation (partial or full) is being delivered
        (True) or the request was blocked (False).
        complete: Whether the full obs spec is present. A complete delivery is
        a step (reward given, freshness baseline reset). For sync agents this
        equals ``ready``; an async agent can have ``ready`` with ``complete``
        False (a partial delivery).
        episode_done: Whether the current episode has completed.
        run_done: Whether the entire training run has completed.
        episode_started_s: Monotonic start timestamp of the current episode.
        episode_elapsed_s: Seconds since episode start at this delivery.
        obs_freshness: Per-topic freshness for the delivered topics, as a tuple
        of ``(topic, "fresh" | "pending" | "stale")`` pairs (None for blocked
        requests). See :class:`ObsFreshness`.
        obs_counts: Cumulative per-topic arrival counts at the env (async-obs
        agents only), as a tuple of ``(topic, count)`` pairs. Freshness
        delivers at most one sample per poll, so bursty arrivals coalesce;
        the count deltas measure the true topic rate.

    Note: Not all fields need to be populated at once.
    """

    # --- Readiness flag ---
    ready: bool

    # --- Observation payload ---
    observation: dict[str, ObservationValue] | None

    # --- Reward ---
    reward: float | None

    # --- Episode and run completion flags ---
    episode_done: bool = False
    run_done: bool = False

    # --- Full-spec delivery (a step) vs partial async delivery ---
    complete: bool = False

    # --- Per-topic freshness (topic -> fresh / pending / stale) ---
    obs_freshness: tuple[tuple[str, str], ...] | None = None

    # --- Cumulative per-topic arrival counts (async-obs agents only) ---
    obs_counts: tuple[tuple[str, int], ...] | None = None

    episode_started_s: float | None = None
    episode_elapsed_s: float | None = None

    def __post_init__(self):
        """Validate the types of the fields."""
        _require_bool_like(self.ready, "ready")
        _require_bool_like(self.episode_done, "episode_done")
        _require_bool_like(self.run_done, "run_done")
        _require_observation(self.observation)

        if self.reward is not None and not isinstance(
            self.reward,
            (float, int, np.floating, JaxArray),
        ):
            raise ValueError("reward must be float-like or a JAX scalar")

        _require_bool_like(self.complete, "complete")
        _require_topic_pairs(
            self.obs_freshness,
            str,
            "obs_freshness must be a tuple of (topic, status) string "
            "pairs or None",
        )
        _require_topic_pairs(
            self.obs_counts,
            int,
            "obs_counts must be a tuple of (topic, count) pairs " "or None",
        )

    def tree_flatten(self) -> tuple[tuple[Any, ...], Any]:
        """Flatten the FlowGamesFeedback for JAX tree utilities."""
        children = (
            self.observation,
            self.reward,
            self.ready,
            self.episode_done,
            self.run_done,
            self.complete,
            self.episode_started_s,
            self.episode_elapsed_s,
        )
        aux_data = (self.obs_freshness, self.obs_counts)
        return children, aux_data

    @classmethod
    def tree_unflatten(
        cls, aux_data: Any, children: tuple[Any, ...]
    ) -> FlowGamesFeedback:
        """Unflatten the FlowGamesFeedback from JAX tree utilities."""
        (
            observation,
            reward,
            ready,
            episode_done,
            run_done,
            complete,
            episode_started_s,
            episode_elapsed_s,
        ) = children
        obs_freshness, obs_counts = aux_data
        return cls(
            observation=observation,
            reward=reward,
            ready=ready,
            episode_done=episode_done,
            run_done=run_done,
            complete=complete,
            episode_started_s=episode_started_s,
            episode_elapsed_s=episode_elapsed_s,
            obs_freshness=obs_freshness,
            obs_counts=obs_counts,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the FlowGamesFeedback to a dictionary.

        Returns:
            A dictionary representation of the FlowGamesFeedback.
        """
        return {
            "observation": self.observation,
            "reward": self.reward,
            "ready": self.ready,
            "episode_done": self.episode_done,
            "run_done": self.run_done,
            "complete": self.complete,
            "episode_started_s": self.episode_started_s,
            "episode_elapsed_s": self.episode_elapsed_s,
            "obs_freshness": self.obs_freshness,
            "obs_counts": self.obs_counts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowGamesFeedback:
        """Create a FlowGamesFeedback from a dictionary.

        Args:
            data: A dictionary representation of a FlowGamesFeedback.
            It must contain a "ready" key with a bool-like value, and optional
            "observation", "reward", "episode_done", and "run_done" keys.

        Returns:
            A FlowGamesFeedback instance.
        """
        return cls(
            observation=data["observation"],
            episode_started_s=data.get("episode_started_s"),
            episode_elapsed_s=data.get("episode_elapsed_s"),
            reward=(
                float(np.asarray(data["reward"]).item())
                if data["reward"] is not None
                else None
            ),
            ready=bool(np.asarray(data["ready"]).item()),
            episode_done=bool(
                np.asarray(data.get("episode_done", False)).item()
            ),
            run_done=bool(np.asarray(data.get("run_done", False)).item()),
            complete=bool(np.asarray(data.get("complete", False)).item()),
            obs_freshness=(
                tuple((str(t), str(s)) for t, s in data["obs_freshness"])
                if data.get("obs_freshness") is not None
                else None
            ),
            obs_counts=(
                tuple((str(t), int(n)) for t, n in data["obs_counts"])
                if data.get("obs_counts") is not None
                else None
            ),
        )

    def update(
        self,
        *,
        observation: dict[str, ObservationValue] | None = None,
        reward: float | None = None,
        ready: bool | None = None,
        episode_done: bool | None = None,
        run_done: bool | None = None,
    ) -> FlowGamesFeedback:
        """Change the observation fields in the current observation.

        Args:
            observation: New observation payload (if any).
            reward: New reward value (if any).
            ready: New readiness flag (if any).
            episode_done: New episode_done flag (if any).
            run_done: New run_done flag (if any).

        Returns:
            A new FlowGamesFeedback with the new fields added.
        """
        return FlowGamesFeedback(
            observation=(
                observation if observation is not None else self.observation
            ),
            reward=reward if reward is not None else self.reward,
            ready=ready if ready is not None else self.ready,
            episode_done=(
                episode_done if episode_done is not None else self.episode_done
            ),
            run_done=run_done if run_done is not None else self.run_done,
            complete=self.complete,
            episode_started_s=self.episode_started_s,
            episode_elapsed_s=self.episode_elapsed_s,
            obs_freshness=self.obs_freshness,
            obs_counts=self.obs_counts,
        )

    def as_numpy(self) -> FlowGamesFeedback:
        """Convert all jax arrays in observation to numpy arrays."""
        if self.observation is None:
            return self
        return self.update(
            observation=tree_util.tree_map(_leaf_to_numpy, self.observation)
        )

    def as_jax(self) -> FlowGamesFeedback:
        """Convert all numpy arrays in observation to jax arrays."""
        if self.observation is None:
            return self
        return self.update(
            observation=tree_util.tree_map(_leaf_to_jax, self.observation)
        )


# Config key under which an orchestrator records the keys it injected into a
# spawned process config (see ``FlowGamesEnvironment._spawn_config``). Config
# validators (see ``flowgames.component.warn_unknown_config_keys``) accept the
# keys listed here without having to know what the orchestrator injects.
INJECTED_KEYS_KEY = "injected_keys"


@dataclass(frozen=True)
class FlowGamesCmd:
    """Command container for communicating with FlowGames components.

    Encapsulates a command string and an optional data dictionary carrying
    additional context needed by the command handler.

    Attributes:
        command: The command name (e.g., "stop", "reset_state", "new_episode").
        data: A dictionary with additional information for the command.
            Keys must be strings.  Defaults to an empty dict.
    """

    # --- Command name ---
    command: str

    # --- Additional command data ---
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the types of the fields."""
        if not isinstance(self.command, str):
            raise ValueError("command must be a string")
        if not self.command:
            raise ValueError("command must be a non-empty string")
        if not isinstance(self.data, dict):
            raise ValueError("data must be a dict")
        for k in self.data.keys():
            if not isinstance(k, str):
                raise ValueError("data keys must be strings")

    def to_dict(self) -> dict[str, Any]:
        """Convert the FlowGamesCmd to a dictionary.

        Returns:
            A dictionary representation of the FlowGamesCmd.
        """
        return {
            "command": self.command,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowGamesCmd:
        """Create a FlowGamesCmd from a dictionary.

        Args:
            data: A dictionary representation of a FlowGamesCmd.
            It must contain a "command" key with a string value, and an optional
            "data" key with a dict value.

        Returns:
            A FlowGamesCmd instance.
        """
        return cls(
            command=data["command"],
            data=data.get("data", {}),
        )

    def update(
        self,
        *,
        command: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> FlowGamesCmd:
        """Create a new FlowGamesCmd with updated fields.

        Args:
            command: New command name (if any).
            data: New data dictionary (if any).

        Returns:
            A new FlowGamesCmd with the updated fields.
        """
        return FlowGamesCmd(
            command=command if command is not None else self.command,
            data=(data.copy() if data is not None else self.data.copy()),
        )


@dataclass(frozen=True)
class FlowGamesInfo:
    """Info container from a FlowGames environment.

    Attributes:
        node_id: Identifier for the component that generated this info.
        state: The current state of the component (e.g., "ready", "terminated",
        "error").
        error_message: An optional error message if the state is "error" or
        "fatal". Must be None otherwise.
    """

    # --- Component ID ---
    node_id: str

    # --- Component state ---
    # Literal used instead of Enum because this field is serialized
    # and strings are a simpler data type.
    state: Literal["ready", "terminated", "error", "fatal", "processing"]

    # --- Error message (only if state is "error") ---
    error_message: str | None = None

    def __post_init__(self):
        """Validate the types and consistency of the fields."""
        if not isinstance(self.error_message, (str, type(None))):
            raise ValueError("error_message must be a string or None")
        if self.state == "error" and self.error_message is None:
            raise ValueError("error_message must be set when state='error'")
        if (
            self.state not in ["error", "fatal"]
            and self.error_message is not None
        ):
            raise ValueError(
                "error_message must be None unless state is 'error' or 'fatal'"
            )
        if not isinstance(self.state, str) or self.state not in {
            "ready",
            "terminated",
            "error",
            "fatal",
            "processing",
        }:
            raise ValueError(
                "state must be one of 'ready', 'terminated', 'error', "
                "'fatal', or 'processing'"
            )
        if not isinstance(self.node_id, str):
            raise ValueError("node_id must be a string")

    def to_dict(self) -> dict[str, Any]:
        """Convert the FlowGamesInfo to a dictionary.

        Returns:
            A dictionary representation of the FlowGamesInfo.
        """
        return {
            "node_id": self.node_id,
            "state": self.state,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowGamesInfo:
        """Create a FlowGamesInfo from a dictionary.

        Args:
            data: A dictionary representation of a FlowGamesInfo.
            It must contain a "node_id" key with a string value, a "state" key
            with a value in {"ready", "terminated", "error", "fatal",
            "processing"}, and an optional "error_message" key with a string or
            None value.

        Returns:
            A FlowGamesInfo instance.
        """
        return cls(
            node_id=data["node_id"],
            state=data["state"],
            error_message=data.get("error_message"),
        )

    def update(
        self,
        *,
        node_id: str | None = None,
        state: (
            Literal["ready", "terminated", "error", "fatal", "processing"]
            | None
        ) = None,
        error_message: str | None | Any = UNSPECIFIED,
    ) -> FlowGamesInfo:
        """Change the fields in the current info.

        Args:
            node_id: New component ID (if any).
            state: New component state (if any).
            error_message: New error message (if any).

        Returns:
            A new FlowGamesInfo with the new fields added.
        """
        return FlowGamesInfo(
            node_id=node_id if node_id is not None else self.node_id,
            state=state if state is not None else self.state,
            error_message=(
                error_message
                if error_message is not UNSPECIFIED
                else self.error_message
            ),
        )
