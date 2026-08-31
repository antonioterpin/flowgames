"""Utilities for Dreamer agent launcher validation."""

from __future__ import annotations

from typing import Any

REQUIRED_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "env_wrapper_config": dict,
    "total_timesteps": (int, float),
    "verbose": int,
    "model_save_path": str,
    "dreamer_configs": list,
    "logdir": str,
}

# ``steps`` and ``save_every`` are optional (``launch.py`` forwards them to
# the Dreamer main only when present). Validate their types when supplied,
# but do not require them -- otherwise a caller that legitimately omits them
# would hit a spurious ValueError before the optional path runs.
OPTIONAL_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "steps": (int, float),
    "save_every": (int, float),
    "dreamer_overrides": dict,
    "model_load_path": (str, type(None)),
}

REQUIRED_ENV_WRAPPER_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "agent_id": (str, int),
    "env_node_name": str,
    "obs_polling_freq": (int, float),
    "action_descriptions": dict,
    "obs_shapes": dict,
}


def input_checks(config: dict[str, Any]) -> None:
    """Validate the Dreamer agent configuration.

    Args:
        config: Configuration dictionary to validate.

    Raises:
        ValueError: If any required keys are missing or have invalid types.
        TypeError: If any configuration values have incorrect types.
    """
    # Check required keys
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Check types
    wrong_type = [
        k
        for k in REQUIRED_CONFIG_KEYS
        if not isinstance(config[k], REQUIRED_CONFIG_KEYS[k])
    ]
    if wrong_type:
        details = [
            (k, type(config[k]), REQUIRED_CONFIG_KEYS[k]) for k in wrong_type
        ]
        raise TypeError(f"Config keys with wrong types: {details}")

    # Type-check optional keys only when present.
    wrong_type_optional = [
        k
        for k in OPTIONAL_CONFIG_KEYS
        if k in config and not isinstance(config[k], OPTIONAL_CONFIG_KEYS[k])
    ]
    if wrong_type_optional:
        details = [
            (k, type(config[k]), OPTIONAL_CONFIG_KEYS[k])
            for k in wrong_type_optional
        ]
        raise TypeError(f"Optional config keys with wrong types: {details}")

    # Check env_wrapper_config
    env_wrapper_config = config["env_wrapper_config"]
    missing_env = [
        k
        for k in REQUIRED_ENV_WRAPPER_CONFIG_KEYS
        if k not in env_wrapper_config
    ]
    if missing_env:
        raise ValueError(
            f"Missing required env_wrapper_config keys: {missing_env}"
        )

    wrong_type_env = [
        k
        for k in REQUIRED_ENV_WRAPPER_CONFIG_KEYS
        if not isinstance(
            env_wrapper_config[k], REQUIRED_ENV_WRAPPER_CONFIG_KEYS[k]
        )
    ]
    if wrong_type_env:
        details = [
            (
                k,
                type(env_wrapper_config[k]),
                REQUIRED_ENV_WRAPPER_CONFIG_KEYS[k],
            )
            for k in wrong_type_env
        ]
        raise TypeError(f"env_wrapper_config keys with wrong types: {details}")
