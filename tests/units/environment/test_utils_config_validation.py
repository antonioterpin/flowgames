"""Argument checks in ``flowgames.environment.utils.config_validation``.

Each test invalidates exactly one ``config_validation`` argument through
the ``validate`` fixture, which supplies a minimal valid default for every
other argument. The validator's wiring blocks are covered by
``test_config_validation_wiring.py``.
"""

from collections.abc import Callable
from typing import Any

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.utils import config_validation


def _agents_cfg(agents: dict[str, AgentConfig] | None = None) -> AgentsConfig:
    """AgentsConfig pointing at the env RPC server, agent-less by default."""
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents=agents if agents is not None else {},
    )


def _network(
    *extra_nodes: str, connections: dict | None = None
) -> TinyNetworkConfig:
    """A network with the env node plus ``extra_nodes``, ports from 5555 up."""
    names = ("env", *extra_nodes)
    return TinyNetworkConfig(
        nodes={
            name: TinyNodeDescription(port=5555 + i, host="localhost")
            for i, name in enumerate(names)
        },
        connections=connections if connections is not None else {},
    )


def _camera_network() -> TinyNetworkConfig:
    """Env + sensor network where env subscribes to the 'camera' topic."""
    return _network(
        "sensor",
        connections={
            "sensor": {
                "camera": [TinySubscription(actor="env", cb_name="on_camera")],
            },
        },
    )


@pytest.fixture
def validate(
    base_env_config: dict, empty_network_config: TinyNetworkConfig
) -> Callable[..., None]:
    """Run config_validation with a minimal valid default per argument.

    Keyword overrides replace the corresponding ``config_validation``
    arguments, so each test states only the input it invalidates.
    """

    def _validate(**overrides: Any) -> None:
        kwargs: dict[str, Any] = {
            "config": dict(base_env_config),
            "agents_config": _agents_cfg(),
            "network_config": empty_network_config,
            "process_configs": {},
            "launcher_fns": {},
            "reward_fns": {"zero_reward": lambda _state: 0.0},
        }
        kwargs.update(overrides)
        config_validation(**kwargs)

    return _validate


@pytest.mark.parametrize("config", [123, [], (), None])
def test_config_validation_rejects_non_dict_or_str_config(
    validate: Callable[..., None],
    config: object,
) -> None:
    """config_validation rejects a non-dict / non-str config."""
    with pytest.raises(ValueError, match=r"config must be a dict"):
        validate(config=config)


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("env_node_name", 123),
        ("env_node_name", []),
        ("env_node_name", ()),
        ("env_node_name", None),
        ("env_node_name", 5.6),
        ("command_topics", 123),
        ("reset_spec", 123),
        ("info_topic", 123),
        ("first_episode_number", "0"),
        ("experiment", 123),
        ("training_run_name", 123),
    ],
)
def test_config_validation_rejects_wrong_types_for_required_config_keys(
    validate: Callable[..., None],
    base_env_config: dict,
    key: str,
    bad_value: object,
) -> None:
    """config_validation rejects wrong types for required keys."""
    with pytest.raises(TypeError, match=r"Config keys with wrong types"):
        validate(config={**base_env_config, key: bad_value})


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
    validate: Callable[..., None],
    base_env_config: dict,
    missing_key: str,
) -> None:
    """config_validation rejects missing required config keys."""
    cfg = dict(base_env_config)
    cfg.pop(missing_key)

    with pytest.raises(ValueError, match=r"Missing required config keys"):
        validate(config=cfg)


@pytest.mark.parametrize(
    "agents_config",
    [123, [], (), None, {"A": "not_an_agent_config"}],
)
def test_config_validation_rejects_invalid_agents_config(
    validate: Callable[..., None],
    agents_config: object,
) -> None:
    """Reject invalid agents_config."""
    with pytest.raises(
        ValueError, match=r"agents_config must be an instance of AgentsConfig"
    ):
        validate(agents_config=agents_config)


@pytest.mark.parametrize(
    "network_config",
    [123, [], (), None, {"nodes": {}, "connections": {}}],
)
def test_config_validation_rejects_invalid_network_config(
    validate: Callable[..., None],
    network_config: object,
) -> None:
    """Reject invalid network_config."""
    with pytest.raises(
        ValueError,
        match=r"network_config must be an instance of TinyNetworkConfig",
    ):
        validate(network_config=network_config)


@pytest.mark.parametrize(
    "process_configs",
    [123, [], (), None, "not_a_dict"],
)
def test_config_validation_rejects_invalid_process_configs(
    validate: Callable[..., None],
    process_configs: object,
) -> None:
    """Reject invalid process_configs."""
    with pytest.raises(ValueError, match=r"process_configs must be a dict"):
        validate(process_configs=process_configs)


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
    validate: Callable[..., None],
    launcher_fns: object,
) -> None:
    """Reject invalid launcher_fns."""
    with pytest.raises(
        ValueError, match=r"launcher_fns must be a dict of str to callable"
    ):
        validate(launcher_fns=launcher_fns)


def test_config_validation_rejects_missing_env_subscription_for_agent_obs(
    validate: Callable[..., None],
) -> None:
    """Reject when env doesn't subscribe to all agent obs topics."""
    agents_cfg = _agents_cfg(
        {
            "A": AgentConfig(
                obs_spec=[{"topic": "camera", "include_age": False}],
                reward_fn="zero_reward",
            )
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Environment node neither subscribes to nor publishes topic "
            r"'camera' required by agent 'A'"
        ),
    ):
        # env subscribes to nothing in the default env-only network.
        validate(agents_config=agents_cfg, network_config=_network())


def test_config_validation_rejects_process_config_for_unknown_node(
    validate: Callable[..., None],
) -> None:
    """Reject process_configs entries that refer to unknown nodes/agents."""
    with pytest.raises(
        ValueError,
        match=r"Process config for unknown node/agent 'unknown_node'\.",
    ):
        validate(
            network_config=_network(),
            process_configs={"unknown_node": {}},
        )


def test_config_validation_accepts_minimal_valid_configuration(
    validate: Callable[..., None],
) -> None:
    """Accept minimal valid configuration."""
    validate(network_config=_network())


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
    validate: Callable[..., None],
    reward_fns: Any,
) -> None:
    """reward_fns must be a non-empty dict[str, callable]."""
    with pytest.raises(
        ValueError,
        match=r"reward_fns must be a non-empty dict of str to callable",
    ):
        validate(reward_fns=reward_fns)


@pytest.mark.parametrize(
    "reward_fns",
    [
        {"x": "not_callable"},
        {1: (lambda _state: 0.0)},  # non-str key
        {"ok": None},  # non-callable value
    ],
)
def test_config_validation_rejects_reward_fns_not_str_to_callable(
    validate: Callable[..., None],
    reward_fns: dict[Any, Any],
) -> None:
    """reward_fns must be dict[str, callable] when non-empty."""
    with pytest.raises(
        ValueError, match=r"reward_fns must be a dict of str to callable"
    ):
        validate(reward_fns=reward_fns)


def test_config_validation_rejects_agent_reward_fn_not_defined_in_reward_fns(
    validate: Callable[..., None],
) -> None:
    """Reject an agent reward_fn that's not present in reward_fns."""
    agents_cfg = _agents_cfg(
        {
            "A": AgentConfig(
                obs_spec=[{"topic": "camera", "include_age": False}],
                reward_fn="missing_reward",
            )
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Reward function 'missing_reward' used by agent 'A' "
            r"is not defined in reward_fns"
        ),
    ):
        # env subscribes to "camera" so the obs-topic check passes first.
        validate(agents_config=agents_cfg, network_config=_camera_network())


@pytest.mark.parametrize(
    ("bad_cfg", "match"),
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
    validate: Callable[..., None],
    bad_cfg: dict,
    match: str,
) -> None:
    """Reject process_configs entries with invalid schema."""
    with pytest.raises(ValueError, match=match):
        validate(
            network_config=_network("nodeA"),
            process_configs={"nodeA": bad_cfg},
            launcher_fns={"ok": lambda *a, **k: 0},
        )


@pytest.mark.parametrize("process_cfg", [123, [], None, "not_a_dict"])
def test_config_validation_rejects_process_cfg_value_not_a_dict(
    validate: Callable[..., None],
    process_cfg: object,
) -> None:
    """Each process config value must itself be a dict."""
    with pytest.raises(
        ValueError, match=r"Config for process 'nodeA' must be a dict"
    ):
        validate(
            network_config=_network("nodeA"),
            process_configs={"nodeA": process_cfg},
            launcher_fns={"ok": lambda *a, **k: 0},
        )


def test_config_validation_accepts_process_config_for_agent_name(
    validate: Callable[..., None],
) -> None:
    """process_configs keys may refer to agents, not only nodes."""
    agents_cfg = _agents_cfg(
        {"A": AgentConfig(obs_spec=[], reward_fn="zero_reward")}
    )

    # should not raise
    validate(
        agents_config=agents_cfg,
        network_config=_network(),
        process_configs={
            "A": {"type": "agent", "launch_fn_name": "ok", "config": {}}
        },
        launcher_fns={"ok": lambda *a, **k: 0},
    )


def test_config_validation_accepts_process_config_schema_ok_for_node(
    validate: Callable[..., None],
) -> None:
    """Happy-path for process config schema."""
    validate(
        network_config=_network("nodeA"),
        process_configs={
            "nodeA": {"type": "sensor", "launch_fn_name": "ok", "config": {}}
        },
        launcher_fns={"ok": lambda *a, **k: 0},
    )


def test_config_validation_rejects_obs_topic_missing_for_second_agent(
    validate: Callable[..., None],
) -> None:
    """Extra coverage: multiple agents, one has an unsubscribed obs topic."""
    agents_cfg = _agents_cfg(
        {
            "A": AgentConfig(
                obs_spec=[{"topic": "camera", "include_age": False}],
                reward_fn="zero_reward",
            ),
            "B": AgentConfig(
                obs_spec=[{"topic": "missing", "include_age": False}],
                reward_fn="zero_reward",
            ),
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Environment node neither subscribes to nor publishes topic "
            r"'missing' required by agent 'B'"
        ),
    ):
        # The camera network subscribes env to "camera" but not "missing".
        validate(agents_config=agents_cfg, network_config=_camera_network())
