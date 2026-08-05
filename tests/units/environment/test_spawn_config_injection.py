"""Spawn-config injection contract (issue #143).

The environment adds orchestration keys to the config of every process it
spawns. Component config validators must accept those keys without warning,
and without hardcoding what the environment injects: the environment records
the names of the injected keys in the config itself under INJECTED_KEYS_KEY.
These tests pin the record from the injector's side and the end-to-end
silence of the actuator's validator on an env-built config.
"""

from typing import Any
from unittest.mock import MagicMock

import goggles as gg
import pytest

from flowgames.actuation.actuator import get_actuator_config_from_dict
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.types import INJECTED_KEYS_KEY


def _stub_env(user_config: dict[str, Any]) -> FlowGamesEnvironment:
    """A FlowGamesEnvironment stub with just what _spawn_config reads."""
    env = object.__new__(FlowGamesEnvironment)
    env.name = "env"
    env.command_topics = {"motor": "/motor/cmd"}
    env.info_topic = "system.info"
    env.first_episode_number = 0
    env._t0_general = 123.0
    env.process_configs = {
        "motor": {
            "type": "actuator",
            "launch_fn_name": "launch_actuator",
            "config": user_config,
        }
    }
    return env


def test_spawn_config_records_every_injected_key() -> None:
    """Every key _spawn_config adds is listed under INJECTED_KEYS_KEY.

    This is the invariant the component-side validator relies on: an
    injected key missing from the record would resurface issue #143 as a
    spurious unknown-key warning on every orchestrated run.
    """
    user_config: dict[str, Any] = {
        "actuator_model": "Maxon",
        "sampling_hz": 50.0,
    }
    config = _stub_env(user_config)._spawn_config("motor")
    added = set(config) - set(user_config) - {INJECTED_KEYS_KEY}
    assert added == set(
        config[INJECTED_KEYS_KEY]
    ), f"Injected {sorted(added)} but recorded {config[INJECTED_KEYS_KEY]}."


def test_spawn_config_merges_upstream_injected_keys() -> None:
    """Keys an upstream assembler recorded survive the env's own record."""
    user_config: dict[str, Any] = {
        "image_display_shape": [96, 96],
        INJECTED_KEYS_KEY: ["image_display_shape"],
    }
    config = _stub_env(user_config)._spawn_config("motor")
    recorded = set(config[INJECTED_KEYS_KEY])
    assert (
        "image_display_shape" in recorded
    ), f"The upstream record was clobbered: {sorted(recorded)}."
    assert (
        "env_node_name" in recorded
    ), f"The env's own keys are missing from the record: {sorted(recorded)}."


def test_env_built_actuator_config_parses_without_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An env-spawned actuator config raises no unknown-key warning.

    The issue #143 regression test: env_node_name and command_topic are
    injected by the env and read by nothing on the actuator side, yet they
    must not be reported next to real typos.
    """
    user_config: dict[str, Any] = {
        "actuator_model": "Maxon",
        "publish_feedback": True,
        "sampling_hz": 50.0,
    }
    config = _stub_env(user_config)._spawn_config("motor")
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    get_actuator_config_from_dict(config)
    assert (
        not log.warning.called
    ), f"An env-built config must be silent, got {log.warning.call_args_list}"
