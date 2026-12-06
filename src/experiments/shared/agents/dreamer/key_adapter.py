"""Translate FlowGames topic keys at the Dreamer Gym boundary."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import gym
import numpy as np

_INVALID_NAME_CHARACTER = re.compile(r"[^A-Za-z0-9_]")
_OBSERVATION_RESERVED_KEYS = frozenset(
    {
        "reward",
        "is_first",
        "is_last",
        "is_terminal",
        "consec",
        "stepid",
    }
)
_ACTION_RESERVED_KEYS = frozenset({"reset"})


def _sanitize_key(key: str) -> str:
    """Convert a FlowGames topic name into a Ninjax-safe dictionary key.

    Args:
        key: Original FlowGames observation or action key.

    Returns:
        The key with every non-alphanumeric, non-underscore character replaced.
    """
    return _INVALID_NAME_CHARACTER.sub("_", key)


def _build_key_maps(
    keys: list[str],
    *,
    namespace: str,
    reserved: frozenset[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Build forward and reverse key maps for a given namespace.

    Args:
        keys: The original keys to sanitize.
        namespace: The namespace for error messages.
        reserved: A set of reserved keys that cannot be used.

    Returns:
        A tuple of two dictionaries: the forward map (original to sanitized)
        and the reverse map (sanitized to original).

    Raises:
        ValueError: If a key maps to a reserved Dreamer key or two original
            keys map to the same sanitized key.
    """
    forward: dict[str, str] = {}
    reverse: dict[str, str] = {}
    for original in keys:
        sanitized = _sanitize_key(original)
        if sanitized in reserved:
            raise ValueError(
                f"Dreamer {namespace} key {original!r} sanitizes to reserved "
                f"key {sanitized!r}."
            )
        previous = reverse.get(sanitized)
        if previous is not None:
            raise ValueError(
                f"Dreamer {namespace} key collision: {previous!r} and "
                f"{original!r} both sanitize to {sanitized!r}."
            )
        forward[original] = sanitized
        reverse[sanitized] = original
    return forward, reverse


class DreamerKeyAdapter(gym.Wrapper):
    """Expose Ninjax-safe keys while preserving FlowGames topic names.

    The adapter builds immutable-direction mappings at initialization. Dreamer
    sees only sanitized keys, while actions passed to FlowGames retain their
    original network topic names.

    Args:
        env: Gym environment with dictionary observation and action spaces.
        split_observation_keys: Box observations to split, row-major, into
            named observations of the given shapes.

    Raises:
        TypeError: If either environment space is not a Gym ``Dict`` space.
        ValueError: If sanitization creates a collision or a reserved key.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        split_observation_keys: (
            Mapping[str, Mapping[str, tuple[int, ...]]] | None
        ) = None,
    ) -> None:
        """Initialize key mappings and sanitized dictionary spaces.

        Args:
            env: Gym environment with dictionary observation and action spaces.
            split_observation_keys: For each split topic, the names and shapes
                of its parts in order; their sizes must sum to the topic's.

        Returns:
            None.

        Raises:
            TypeError: If either environment space is not a Gym ``Dict`` space.
            ValueError: If sanitization creates a collision or a reserved key,
                or a split does not match its observation.
        """
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Dict):  # type: ignore
            raise TypeError(
                "DreamerKeyAdapter requires a Dict observation space."
            )
        if not isinstance(env.action_space, gym.spaces.Dict):  # type: ignore
            raise TypeError("DreamerKeyAdapter requires a Dict action space.")

        obs_spaces = dict(env.observation_space.spaces)  # type: ignore
        self._splits = {
            key: [(name, tuple(shape)) for name, shape in parts.items()]
            for key, parts in (split_observation_keys or {}).items()
        }
        for key, parts in self._splits.items():
            space = obs_spaces.pop(key, None)
            sizes = sum(int(np.prod(shape)) for _, shape in parts)
            if not isinstance(space, gym.spaces.Box) or space.shape is None:  # type: ignore
                raise ValueError(f"Cannot split observation {key!r}.")
            if int(np.prod(space.shape)) != sizes:
                raise ValueError(
                    f"Split of {key!r} has {sizes} values, expected "
                    f"{int(np.prod(space.shape))}."
                )
            offset = 0
            for name, shape in parts:
                if name in obs_spaces:
                    raise ValueError(
                        f"Dreamer observation split collision: {name!r}."
                    )
                size = int(np.prod(shape))
                obs_spaces[name] = gym.spaces.Box(  # type: ignore
                    space.low.ravel()[offset : offset + size].reshape(shape),
                    space.high.ravel()[offset : offset + size].reshape(shape),
                    dtype=space.dtype,
                )
                offset += size

        self._obs_forward, self._obs_reverse = _build_key_maps(
            list(obs_spaces),
            namespace="observation",
            reserved=_OBSERVATION_RESERVED_KEYS,
        )
        self._act_forward, self._act_reverse = _build_key_maps(
            list(env.action_space.spaces),  # type: ignore
            namespace="action",
            reserved=_ACTION_RESERVED_KEYS,
        )
        self.observation_space = gym.spaces.Dict(  # type: ignore
            {self._obs_forward[key]: space for key, space in obs_spaces.items()}
        )
        self.action_space = gym.spaces.Dict(  # type: ignore
            {
                self._act_forward[key]: space
                for key, space in env.action_space.spaces.items()  # type: ignore
            }
        )

    def reset(self, **kwargs: Any) -> Any:
        """Reset the environment and sanitize returned observation keys.

        Args:
            **kwargs: Keyword arguments forwarded unchanged to the environment.

        Returns:
            The wrapped reset result with only its observation keys sanitized.
        """
        result = self.env.reset(**kwargs)
        if isinstance(result, tuple):
            observation, info = result
            return self._sanitize_observation(observation), info
        return self._sanitize_observation(result)

    def step(self, action: Mapping[str, Any]) -> Any:
        """Reverse-map Dreamer action keys and sanitize the next observation.

        Args:
            action: A mapping of sanitized action keys to their values.

        Returns:
            The wrapped step result with only its observation keys sanitized.

        Raises:
            KeyError: If Dreamer supplies an unknown sanitized action key.
        """
        original_action = {
            ("reset" if key == "reset" else self._act_reverse[key]): value
            for key, value in action.items()
        }
        result = self.env.step(original_action)
        observation, *rest = result
        return (self._sanitize_observation(observation), *rest)

    def _sanitize_observation(
        self, observation: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Return an observation keyed by the precomputed forward map.

        Args:
            observation: Observation using original FlowGames topic names.

        Returns:
            A new dictionary using the corresponding Dreamer-safe keys.

        Raises:
            KeyError: If the observation contains a key absent from its space.
        """
        result: dict[str, Any] = {}
        for key, value in observation.items():
            if key not in self._splits:
                result[self._obs_forward[key]] = value
                continue
            flat, offset = np.asarray(value).reshape(-1), 0
            expected = sum(
                int(np.prod(shape)) for _, shape in self._splits[key]
            )
            if flat.size != expected:
                raise ValueError(
                    f"Observation {key!r} has {flat.size} values, "
                    f"expected {expected}."
                )
            for name, shape in self._splits[key]:
                size = int(np.prod(shape))
                part = flat[offset : offset + size].reshape(shape)
                result[self._obs_forward[name]] = part
                offset += size
        return result
