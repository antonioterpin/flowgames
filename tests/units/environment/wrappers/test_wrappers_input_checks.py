"""Tests for the Gym/Gymnasium wrapper input validator.

Verifies that ``input_checks_env`` rejects every malformed input it
guards against (agent/RPC identity, action descriptions incl. the
moe/discrete field requirements, observation shapes, and the four
timeouts) and accepts well-formed inputs for all action types.
"""

from typing import Any

import pytest

from flowgames.environment.wrappers.utils import input_checks_env


def _valid_kwargs() -> dict[str, Any]:
    """Return a fully valid set of arguments for input_checks_env."""
    return {
        "agent_id": "agent",
        "rpc_host": "localhost",
        "rpc_port": 5555,
        "action_descriptions": {"cmd": {"type": "continuous", "size": 2}},
        "obs_shapes": {"camera": (64, 64, 3)},
        "obs_polling_freq": 100.0,
        "action_timeout": 1.0,
        "obs_timeout": 1.0,
        "close_timeout": 1.0,
    }


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        # --- agent / RPC identity ---
        ({"agent_id": ""}, r"agent_id must be a non-empty string"),
        ({"agent_id": 123}, r"agent_id must be a non-empty string"),
        ({"rpc_host": ""}, r"rpc_host must be a non-empty string"),
        ({"rpc_host": None}, r"rpc_host must be a non-empty string"),
        ({"rpc_port": 0}, r"rpc_port must be a positive integer"),
        ({"rpc_port": -1}, r"rpc_port must be a positive integer"),
        ({"rpc_port": "5555"}, r"rpc_port must be a positive integer"),
        # --- action_descriptions container ---
        (
            {"action_descriptions": {}},
            r"action_descriptions must be a non-empty dictionary",
        ),
        (
            {"action_descriptions": ["cmd"]},
            r"action_descriptions must be a non-empty dictionary",
        ),
        (
            {"action_descriptions": {123: {"type": "continuous", "size": 1}}},
            r"action_descriptions keys must be strings",
        ),
        (
            {"action_descriptions": {"cmd": "not_a_dict"}},
            r"action_descriptions\['cmd'\] must be a dictionary",
        ),
        (
            {"action_descriptions": {"cmd": {"size": 1}}},
            r"action_descriptions\['cmd'\] must have a 'type' key",
        ),
        (
            {"action_descriptions": {"cmd": {"type": "weird"}}},
            r"must be 'continuous', 'discrete', or 'moe', got 'weird'",
        ),
        # --- per-type field requirements ---
        (
            {"action_descriptions": {"cmd": {"type": "continuous"}}},
            r"must have a positive integer 'size'",
        ),
        (
            {"action_descriptions": {"cmd": {"type": "continuous", "size": 0}}},
            r"must have a positive integer 'size'",
        ),
        (
            {
                "action_descriptions": {
                    "cmd": {"type": "continuous", "size": "2"}
                }
            },
            r"must have a positive integer 'size'",
        ),
        (
            {"action_descriptions": {"cmd": {"type": "discrete", "size": 1}}},
            r"type 'discrete' must have a positive integer 'n_actions'",
        ),
        (
            {
                "action_descriptions": {
                    "cmd": {"type": "discrete", "size": 1, "n_actions": 0}
                }
            },
            r"type 'discrete' must have a positive integer 'n_actions'",
        ),
        (
            {"action_descriptions": {"cmd": {"type": "moe"}}},
            r"type 'moe' must have a positive integer 'n_agents'",
        ),
        (
            {"action_descriptions": {"cmd": {"type": "moe", "n_agents": -3}}},
            r"type 'moe' must have a positive integer 'n_agents'",
        ),
        # --- obs_shapes ---
        ({"obs_shapes": [("camera",)]}, r"obs_shapes must be a dictionary"),
        (
            {"obs_shapes": {"camera": [64, 64]}},
            r"obs_shapes must map string keys to tuples of positive integers",
        ),
        (
            {"obs_shapes": {"camera": (0,)}},
            r"obs_shapes must map string keys to tuples of positive integers",
        ),
        (
            {"obs_shapes": {"camera": (1.5,)}},
            r"obs_shapes must map string keys to tuples of positive integers",
        ),
        (
            {"obs_shapes": {123: (1,)}},
            r"obs_shapes must map string keys to tuples of positive integers",
        ),
        # --- polling frequency and the three timeouts ---
        ({"obs_polling_freq": 0}, r"obs_polling_freq must be a positive"),
        ({"obs_polling_freq": "10"}, r"obs_polling_freq must be a positive"),
        ({"action_timeout": 0}, r"action_timeout must be a positive number"),
        ({"action_timeout": -0.5}, r"action_timeout must be a positive number"),
        ({"obs_timeout": 0}, r"obs_timeout must be a positive number"),
        ({"obs_timeout": None}, r"obs_timeout must be a positive number"),
        ({"close_timeout": 0}, r"close_timeout must be a positive number"),
        ({"close_timeout": []}, r"close_timeout must be a positive number"),
    ],
)
def test_input_checks_env_rejects_invalid_inputs(
    overrides: dict[str, Any], match: str
) -> None:
    """input_checks_env raises ValueError for each malformed input."""
    kwargs = _valid_kwargs()
    kwargs.update(overrides)

    with pytest.raises(ValueError, match=match):
        input_checks_env(**kwargs)


@pytest.mark.parametrize(
    "action_desc",
    [
        {"type": "continuous", "size": 4},
        {"type": "discrete", "size": 1, "n_actions": 3},
        {"type": "moe", "n_agents": 2},
    ],
)
def test_input_checks_env_accepts_valid_inputs(
    action_desc: dict[str, Any],
) -> None:
    """input_checks_env accepts valid inputs for every action type."""
    kwargs = _valid_kwargs()
    kwargs["action_descriptions"] = {"cmd": action_desc}

    result = input_checks_env(**kwargs)

    assert result is None, (
        "input_checks_env should return None (raise nothing) for valid "
        f"inputs, got {result!r}."
    )


@pytest.mark.parametrize("action_type", ["continuous", "discrete", "moe"])
@pytest.mark.parametrize(
    "keys", [["7"], ["7", "7"], ["7", True], ["7", ""], 7, None]
)
def test_action_keys_identify_every_action(action_type: str, keys: Any) -> None:
    """Keyed payloads need a unique string per continuous or discrete value."""
    config = _valid_kwargs()
    config["action_descriptions"]["cmd"].update(
        type=action_type, action_keys=keys
    )
    with pytest.raises(ValueError, match="action_keys"):
        input_checks_env(**config)
