"""Utilities for PPO agent launcher validation."""

from __future__ import annotations

from typing import Any

# Required config keys for PPO launcher
REQUIRED_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "env_wrapper_config": dict,
    "total_timesteps": (int, float),
    "model_save_path": str,
    "policy": str,
}

# Required env_wrapper_config keys
REQUIRED_ENV_WRAPPER_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "agent_id": (str, int),
    "env_node_name": str,
    "obs_polling_freq": (int, float),
    "action_descriptions": dict,
    "obs_shapes": dict,
}


def input_checks(config: dict[str, Any]) -> None:
    """Validate required PPO launcher configuration keys and types.

    Checks both top-level config and env_wrapper_config keys and types.
    Also validates that action_descriptions contains exactly one topic.

    Args:
        config: PPO launcher configuration dict to validate.

    Raises:
        ValueError: If required top-level or env_wrapper_config keys are
            missing, or if action_descriptions does not contain exactly one
            topic.
        TypeError: If any required key has the wrong type.
    """
    # Validate top-level config keys
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(
            f"PPO launcher: Missing required config keys: {missing}"
        )

    wrong_type = [
        k
        for k in REQUIRED_CONFIG_KEYS
        if not isinstance(config[k], REQUIRED_CONFIG_KEYS[k])
    ]
    if wrong_type:
        wrong_type_details = [
            f"  {k}: expected {REQUIRED_CONFIG_KEYS[k]}, "
            f"got {type(config[k]).__name__}"
            for k in wrong_type
        ]
        raise TypeError(
            "PPO launcher: Config keys with wrong types:\n"
            + "\n".join(wrong_type_details)
        )

    # Validate env_wrapper_config keys
    env_wrapper_config = config["env_wrapper_config"]
    missing_wrapper = [
        k
        for k in REQUIRED_ENV_WRAPPER_CONFIG_KEYS
        if k not in env_wrapper_config
    ]
    if missing_wrapper:
        raise ValueError(
            "PPO launcher: Missing required env_wrapper_config keys: "
            f"{missing_wrapper}"
        )

    wrong_wrapper_type = [
        k
        for k in REQUIRED_ENV_WRAPPER_CONFIG_KEYS
        if not isinstance(
            env_wrapper_config[k], REQUIRED_ENV_WRAPPER_CONFIG_KEYS[k]
        )
    ]
    if wrong_wrapper_type:
        wrong_wrapper_details = [
            f"  {k}: expected {REQUIRED_ENV_WRAPPER_CONFIG_KEYS[k]}, "
            f"got {type(env_wrapper_config[k]).__name__}"
            for k in wrong_wrapper_type
        ]
        raise TypeError(
            "PPO launcher: env_wrapper_config keys with wrong types:\n"
            + "\n".join(wrong_wrapper_details)
        )

    # Validate action_descriptions constraint
    action_descriptions = env_wrapper_config["action_descriptions"]
    if len(action_descriptions) != 1:
        raise ValueError(
            "PPO launcher: env_wrapper_config['action_descriptions'] must "
            "contain exactly one action topic."
        )
