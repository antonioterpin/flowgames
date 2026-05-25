"""Test input validation for FlowGames environment."""

from typing import Any

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.utils import config_validation


@pytest.mark.parametrize("config", [123, [], (), None])
def test_config_validation_rejects_non_dict_or_str_config(
    config: object,
) -> None:
    """config_validation rejects a non-dict / non-str config."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    with pytest.raises(ValueError, match=r"config must be a dict"):
        config_validation(
            config=config,  # type: ignore[arg-type]
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "key,bad_value",
    [
        ("env_node_name", 123),
        ("command_topics", 123),
        ("reset_spec", 123),
        ("info_topic", 123),
        ("first_episode_number", "0"),
        ("experiment", 123),
        ("training_run_name", 123),
    ],
)
def test_config_validation_rejects_wrong_types_for_required_config_keys(
    base_env_config: dict,
    key: str,
    bad_value: object,
) -> None:
    """config_validation rejects wrong types for required keys."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    cfg = dict(base_env_config)
    cfg[key] = bad_value  # type: ignore[assignment]

    with pytest.raises(TypeError, match=r"Config keys with wrong types"):
        config_validation(
            config=cfg,
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "missing_key",
    [
        "env_node_name",
        "command_topics",
        "reset_spec",
        "info_topic",
        "first_episode_number",
        "experiment",
        "training_run_name",
    ],
)
def test_config_validation_rejects_missing_required_config_keys(
    base_env_config: dict,
    missing_key: str,
) -> None:
    """config_validation rejects missing required config keys."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    cfg = dict(base_env_config)
    cfg.pop(missing_key)

    with pytest.raises(ValueError, match=r"Missing required config keys"):
        config_validation(
            config=cfg,
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize("env_node_name", [123, [], (), None, 5.6])
def test_config_validation_rejects_non_string_env_node_name(
    base_env_config: dict,
    env_node_name: object,
) -> None:
    """Reject non-string env_node_name (now via config key type validation)."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    cfg = dict(base_env_config)
    cfg["env_node_name"] = env_node_name  # type: ignore[assignment]

    with pytest.raises(TypeError, match=r"Config keys with wrong types"):
        config_validation(
            config=cfg,
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "agents_config",
    [123, [], (), None, {"A": "not_an_agent_config"}],
)
def test_config_validation_rejects_invalid_agents_config(
    base_env_config: dict,
    agents_config: object,
) -> None:
    """Reject invalid agents_config."""
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    with pytest.raises(
        ValueError, match=r"agents_config must be an instance of AgentsConfig"
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_config,  # type: ignore[arg-type]
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "network_config",
    [123, [], (), None, {"nodes": {}, "connections": {}}],
)
def test_config_validation_rejects_invalid_network_config(
    base_env_config: dict,
    network_config: object,
) -> None:
    """Reject invalid network_config."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )

    with pytest.raises(
        ValueError,
        match=r"network_config must be an instance of TinyNetworkConfig",
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_config,  # type: ignore[arg-type]
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "process_configs",
    [123, [], (), None, "not_a_dict"],
)
def test_config_validation_rejects_invalid_process_configs(
    base_env_config: dict,
    process_configs: object,
) -> None:
    """Reject invalid process_configs."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    with pytest.raises(ValueError, match=r"process_configs must be a dict"):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs=process_configs,  # type: ignore[arg-type]
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "launcher_fns",
    [
        123,
        [],
        None,
        {"A": "not_callable"},
        {1: lambda x: x},
    ],
)
def test_config_validation_rejects_invalid_launcher_fns(
    base_env_config: dict,
    launcher_fns: object,
) -> None:
    """Reject invalid launcher_fns."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    with pytest.raises(
        ValueError, match=r"launcher_fns must be a dict of str to callable"
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns=launcher_fns,  # type: ignore[arg-type]
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


def test_config_validation_rejects_missing_env_subscription_for_agent_obs(
    base_env_config: dict,
) -> None:
    """Reject when env doesn't subscribe to all agent obs topics."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={
            "A": AgentConfig(obs_spec=["camera"], reward_fn="zero_reward"),
        },
    )

    network_cfg = TinyNetworkConfig(
        nodes={"env": TinyNodeDescription(port=5555, host="localhost")},
        connections={},  # env subscribes to nothing
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Environment node not subscribing to topic 'camera' "
            r"required by agent 'A'"
        ),
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


def test_config_validation_rejects_process_config_for_unknown_node(
    base_env_config: dict,
) -> None:
    """Reject process_configs entries that refer to unknown nodes/agents."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )

    network_cfg = TinyNetworkConfig(
        nodes={"env": TinyNodeDescription(port=5555, host="localhost")},
        connections={},
    )

    process_configs: dict[str, dict] = {
        "unknown_node": {},
    }

    with pytest.raises(
        ValueError,
        match=r"Process config for unknown node/agent 'unknown_node'\.",
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs=process_configs,
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


def test_config_validation_accepts_minimal_valid_configuration(
    base_env_config: dict,
) -> None:
    """Accept minimal valid configuration."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )

    network_cfg = TinyNetworkConfig(
        nodes={"env": TinyNodeDescription(port=5555, host="localhost")},
        connections={},
    )

    config_validation(
        config=dict(base_env_config),
        agents_config=agents_cfg,
        network_config=network_cfg,
        process_configs={},
        launcher_fns={},
        reward_fns={"zero_reward": lambda _state: 0.0},
    )


@pytest.mark.parametrize(
    "reward_fns",
    [
        123,
        [],
        (),
        None,
        "not_a_dict",
        {},
    ],
)
def test_config_validation_rejects_invalid_reward_fns_type_or_empty(
    base_env_config: dict,
    reward_fns: Any,
) -> None:
    """reward_fns must be a non-empty dict[str, callable]."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    with pytest.raises(
        ValueError,
        match=r"reward_fns must be a non-empty dict of str to callable",
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns=reward_fns,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "reward_fns",
    [
        {"x": "not_callable"},
        {1: (lambda _state: 0.0)},  # non-str key
        {"ok": None},  # non-callable value
    ],
)
def test_config_validation_rejects_reward_fns_not_str_to_callable(
    base_env_config: dict,
    reward_fns: dict[Any, Any],
) -> None:
    """reward_fns must be dict[str, callable] when non-empty."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(nodes={}, connections={})

    with pytest.raises(
        ValueError, match=r"reward_fns must be a dict of str to callable"
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns=reward_fns,  # type: ignore[arg-type]
        )


def test_config_validation_rejects_agent_reward_fn_not_defined_in_reward_fns(
    base_env_config: dict,
) -> None:
    """Reject an agent reward_fn that's not present in reward_fns."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={
            "A": AgentConfig(obs_spec=["camera"], reward_fn="missing_reward"),
        },
    )

    # Make a network where env subscribes to "camera" to pass that check
    network_cfg = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "sensor": TinyNodeDescription(port=5556, host="localhost"),
        },
        connections={
            "sensor": {
                "camera": [TinySubscription(actor="env", cb_name="on_camera")],
            },
        },
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Reward function 'missing_reward' used by agent 'A' "
            r"is not defined in reward_fns"
        ),
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize(
    "bad_cfg, match",
    [
        ({}, r"missing 'type'"),
        ({"type": "sensor"}, r"missing 'launch_fn_name'"),
        ({"type": "sensor", "launch_fn_name": "x"}, r"missing 'config'"),
        (
            {"type": 123, "launch_fn_name": "x", "config": {}},
            r"'type' must be a string",
        ),
        (
            {"type": "sensor", "launch_fn_name": 123, "config": {}},
            r"'launch_fn_name' must be a string",
        ),
        (
            {"type": "sensor", "launch_fn_name": "not_there", "config": {}},
            r"launch function 'not_there' not found",
        ),
    ],
)
def test_config_validation_rejects_bad_process_config(
    base_env_config: dict,
    bad_cfg: dict,
    match: str,
) -> None:
    """Reject process_configs entries with invalid schema."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )

    network_cfg = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "nodeA": TinyNodeDescription(port=5556, host="localhost"),
        },
        connections={},
    )

    process_configs = {"nodeA": bad_cfg}
    launcher_fns = {"ok": lambda *a, **k: 0}

    with pytest.raises(ValueError, match=match):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


@pytest.mark.parametrize("process_cfg", [123, [], None, "not_a_dict"])
def test_config_validation_rejects_process_cfg_value_not_a_dict(
    base_env_config: dict,
    process_cfg: object,
) -> None:
    """Each process config value must itself be a dict."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "nodeA": TinyNodeDescription(port=5556, host="localhost"),
        },
        connections={},
    )

    with pytest.raises(
        ValueError, match=r"Config for process 'nodeA' must be a dict"
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={"nodeA": process_cfg},  # type: ignore[dict-item]
            launcher_fns={"ok": lambda *a, **k: 0},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


def test_config_validation_accepts_process_config_for_agent_name(
    base_env_config: dict,
) -> None:
    """process_configs keys may refer to agents, not only nodes."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={"A": AgentConfig(obs_spec=[], reward_fn="zero_reward")},
    )
    network_cfg = TinyNetworkConfig(
        nodes={"env": TinyNodeDescription(port=5555, host="localhost")},
        connections={},
    )

    process_configs = {
        "A": {
            "type": "agent",
            "launch_fn_name": "ok",
            "config": {},
        }
    }
    launcher_fns = {"ok": lambda *a, **k: 0}

    # should not raise
    config_validation(
        config=dict(base_env_config),
        agents_config=agents_cfg,
        network_config=network_cfg,
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns={"zero_reward": lambda _state: 0.0},
    )


def test_config_validation_accepts_process_config_schema_ok_for_node(
    base_env_config: dict,
) -> None:
    """Happy-path for process config schema."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "nodeA": TinyNodeDescription(port=5556, host="localhost"),
        },
        connections={},
    )
    process_configs = {
        "nodeA": {"type": "sensor", "launch_fn_name": "ok", "config": {}}
    }
    launcher_fns = {"ok": lambda *a, **k: 0}

    config_validation(
        config=dict(base_env_config),
        agents_config=agents_cfg,
        network_config=network_cfg,
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns={"zero_reward": lambda _state: 0.0},
    )


def test_config_validation_rejects_launcher_fn_not_found_in_launcher_fns(
    base_env_config: dict,
) -> None:
    """Explicitly test the 'launch function not found' branch."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={},
    )
    network_cfg = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "nodeA": TinyNodeDescription(port=5556, host="localhost"),
        },
        connections={},
    )

    process_configs = {
        "nodeA": {
            "type": "sensor",
            "launch_fn_name": "missing_launcher",
            "config": {},
        }
    }

    with pytest.raises(
        ValueError,
        match=(
            r"Config for process 'nodeA': launch function "
            r"'missing_launcher' not found"
        ),
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs=process_configs,
            launcher_fns={"ok": lambda *a, **k: 0},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )


def test_config_validation_rejects_obs_topic_missing_for_second_agent(
    base_env_config: dict,
) -> None:
    """Extra coverage: multiple agents, one has an unsubscribed obs topic."""
    agents_cfg = AgentsConfig(
        sync_actions=False,
        sync_obs=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents={
            "A": AgentConfig(obs_spec=["camera"], reward_fn="zero_reward"),
            "B": AgentConfig(obs_spec=["missing"], reward_fn="zero_reward"),
        },
    )

    network_cfg = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "sensor": TinyNodeDescription(port=5556, host="localhost"),
        },
        connections={
            "sensor": {
                "camera": [TinySubscription(actor="env", cb_name="on_camera")],
                # NOTE: no "missing" subscription
            },
        },
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Environment node not subscribing to topic 'missing' "
            r"required by agent 'B'"
        ),
    ):
        config_validation(
            config=dict(base_env_config),
            agents_config=agents_cfg,
            network_config=network_cfg,
            process_configs={},
            launcher_fns={},
            reward_fns={"zero_reward": lambda _state: 0.0},
        )
