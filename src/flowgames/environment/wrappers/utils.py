"""Utils for Gymnasium/Gym wrappers."""

from typing import Any, Protocol, cast

import gymnasium
import numpy as np

from flowgames.types import ActionValue


def input_checks_env(  # noqa: PLR0912 - ordered validation, first failure wins
    agent_id: str,
    rpc_host: str,
    rpc_port: int,
    action_descriptions: dict[str, dict],
    obs_shapes: dict[str, tuple[int, ...]],
    obs_polling_freq: float,
    action_timeout: float,
    obs_timeout: float,
    close_timeout: float,
) -> None:
    """Perform input checks for Gymnasium environments.

    Args:
        agent_id: ID of the agent.
        rpc_host: RPC host address.
        rpc_port: RPC port number.
        action_descriptions: Dictionary mapping action topics to their
        descriptions.
        obs_shapes: Dictionary mapping observation names to their shapes.
        obs_polling_freq: Frequency of observation polling.
        action_timeout: Timeout for actions.
        obs_timeout: Timeout for observations.
        close_timeout: Timeout for closing the environment.
    """
    if not isinstance(agent_id, str) or not agent_id:
        raise ValueError("agent_id must be a non-empty string.")

    if not isinstance(rpc_host, str) or not rpc_host:
        raise ValueError("rpc_host must be a non-empty string.")

    if not isinstance(rpc_port, int) or rpc_port <= 0:
        raise ValueError("rpc_port must be a positive integer.")

    if not isinstance(action_descriptions, dict) or not action_descriptions:
        raise ValueError("action_descriptions must be a non-empty dictionary.")

    for topic, desc in action_descriptions.items():
        if not isinstance(topic, str):
            raise ValueError("action_descriptions keys must be strings.")
        if not isinstance(desc, dict):
            raise ValueError(
                f"action_descriptions['{topic}'] must be a dictionary."
            )
        if "type" not in desc:
            raise ValueError(
                f"action_descriptions['{topic}'] must have a 'type' key."
            )
        action_type = desc["type"]
        if action_type not in ("continuous", "discrete", "moe"):
            raise ValueError(
                f"action_descriptions['{topic}']['type'] must be "
                f"'continuous', 'discrete', or 'moe', got '{action_type}'."
            )
        if action_type != "moe" and (
            "size" not in desc
            or not isinstance(desc["size"], int)
            or desc["size"] <= 0
        ):
            raise ValueError(
                f"action_descriptions['{topic}'] must have a positive integer "
                f"'size'."
            )
        if "action_keys" in desc and (
            action_type == "moe"
            or not isinstance(desc["action_keys"], (list, tuple))
            or len(desc["action_keys"]) != desc["size"]
            or any(
                not isinstance(key, str) or not key
                for key in desc["action_keys"]
            )
            or len(set(desc["action_keys"])) != len(desc["action_keys"])
        ):
            raise ValueError(
                "action_keys must provide a unique non-empty string for each "
                "continuous or discrete action"
            )
        if action_type == "discrete" and (
            "n_actions" not in desc
            or not isinstance(desc["n_actions"], int)
            or desc["n_actions"] <= 0
        ):
            raise ValueError(
                f"action_descriptions['{topic}'] with type 'discrete' must "
                f"have a positive integer 'n_actions'."
            )
        if action_type == "moe" and (
            "n_agents" not in desc
            or not isinstance(desc["n_agents"], int)
            or desc["n_agents"] <= 0
        ):
            raise ValueError(
                f"action_descriptions['{topic}'] with type 'moe' must have a "
                f"positive integer 'n_agents'."
            )

    if not isinstance(obs_shapes, dict):
        raise ValueError("obs_shapes must be a dictionary.")

    if not all(
        isinstance(k, str)
        and isinstance(v, tuple)
        and all(isinstance(dim, int) and dim > 0 for dim in v)
        for k, v in obs_shapes.items()
    ):
        raise ValueError(
            "obs_shapes must map string keys to tuples of positive integers."
        )

    if not isinstance(obs_polling_freq, (int, float)) or obs_polling_freq <= 0:
        raise ValueError("obs_polling_freq must be a positive number.")

    if not isinstance(action_timeout, (int, float)) or action_timeout <= 0:
        raise ValueError("action_timeout must be a positive number.")

    if not isinstance(obs_timeout, (int, float)) or obs_timeout <= 0:
        raise ValueError("obs_timeout must be a positive number.")

    if not isinstance(close_timeout, (int, float)) or close_timeout <= 0:
        raise ValueError("close_timeout must be a positive number.")


def require_array(x: object) -> np.ndarray:
    """Ensure that the input is a numpy array."""
    if not isinstance(x, np.ndarray):
        raise TypeError(f"Expected numpy ndarray, got {type(x)}")
    return x


class _ActionSpaceWithTopics(Protocol):
    """Protocol for action spaces exposing per-topic subspaces."""

    spaces: dict[str, gymnasium.Space]


class SingleTopicActionEnv(gymnasium.Wrapper):
    """Expose one topic from a FlowGames Dict action space as a Box."""

    def __init__(self, env: Any, action_topic: str) -> None:
        """Wrap a FlowGames environment and retain one action topic."""
        super().__init__(env)
        self._action_topic = action_topic
        action_space = cast(_ActionSpaceWithTopics, env.action_space)
        self.action_space = action_space.spaces[action_topic]

    def step(self, action: ActionValue) -> tuple:
        """Map a Box action back to FlowGames' topic-keyed format."""
        return self.env.step({self._action_topic: action})
