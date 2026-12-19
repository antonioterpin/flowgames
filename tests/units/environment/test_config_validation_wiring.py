"""Tests for the wiring blocks of the environment config validator.

Covers the ``config_validation`` branches not exercised by
``test_utils_config_validation.py``: the ``command_topics`` block (agent
references, unknown processes, topic values, topic-not-published), the
``reset_spec`` block (step shape, ``(node, cmd)`` pairs, node routing,
``data_collection`` payload requirements), the ``filters_config``
block, optional-config-key typing, the config-as-path branch, and the
per-process ``'config'`` type raise.
"""

from pathlib import Path

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

import flowgames.environment.utils as utils_module
from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.types import FlowGamesCmd
from flowgames.environment.utils import config_validation
from tests.support.null_logger import NullLogger


@pytest.fixture(autouse=True)
def _null_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep validation tests independent of the external logging socket."""
    monkeypatch.setattr(utils_module, "logger", NullLogger())


def _agents_config(
    agents: dict[str, AgentConfig] | None = None,
) -> AgentsConfig:
    """Build an AgentsConfig with the given agents (default: none)."""
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=5555,
        env_agent_server_name="env",
        agents=agents or {},
    )


def _network_with_env_publishing(
    topics: tuple[str, ...] = (),
    extra_nodes: tuple[str, ...] = ("nodeA",),
) -> TinyNetworkConfig:
    """Build a network where 'env' publishes the given topics to nodeA."""
    nodes = {"env": TinyNodeDescription(port=5555, host="localhost")}
    for i, name in enumerate(extra_nodes):
        nodes[name] = TinyNodeDescription(port=5600 + i, host="localhost")
    connections: dict[str, dict[str, tuple[TinySubscription, ...]]] = {}
    if topics:
        connections["env"] = {
            topic: (TinySubscription(actor="nodeA", cb_name="on_cmd"),)
            for topic in topics
        }
    return TinyNetworkConfig(nodes=nodes, connections=connections)


def _validate(
    config: dict | str,
    *,
    agents_config: AgentsConfig | None = None,
    network_config: TinyNetworkConfig | None = None,
    process_configs: dict[str, dict] | None = None,
) -> None:
    """Run config_validation with defaults for the unrelated arguments."""
    config_validation(
        config=config,
        agents_config=agents_config or _agents_config(),
        network_config=network_config or _network_with_env_publishing(),
        process_configs=process_configs or {},
        launcher_fns={"ok": lambda *a, **k: 0},
        reward_fns={"zero_reward": lambda _state: 0.0},
    )


# ──────────────────────────────────────────────────────────────────────
# Optional config keys, config-as-path, per-process 'config' type
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("use_wandb", "yes"),
        ("max_steps_per_episode", "100"),
        ("max_episodes", 2.5),
        ("filters_config", 123),
        ("clock", "30hz"),
    ],
)
def test_config_validation_rejects_wrong_optional_key_types(
    base_env_config: dict, key: str, bad_value: object
) -> None:
    """config_validation rejects wrong types for optional config keys."""
    cfg = dict(base_env_config)
    cfg[key] = bad_value

    with pytest.raises(TypeError, match=rf"Config key '{key}' has wrong type"):
        _validate(cfg)


@pytest.mark.parametrize(
    "key",
    [
        "component_startup_timeout_s",
        "component_ready_timeout_s",
        "data_collection_timeout_s",
        "agent_reset_timeout_s",
    ],
)
@pytest.mark.parametrize("bad_value", [True, 0, -1.0, float("inf")])
def test_config_validation_rejects_invalid_readiness_timeout(
    base_env_config: dict, key: str, bad_value: object
) -> None:
    """Lifecycle deadlines must be finite positive numbers, not booleans."""
    cfg = dict(base_env_config)
    cfg[key] = bad_value

    with pytest.raises(ValueError, match=rf"'{key}'.*positive finite"):
        _validate(cfg)


def test_config_validation_accepts_config_given_as_path(
    tmp_path: Path,
) -> None:
    """config_validation loads and validates a config given as a YAML path."""
    config_file = tmp_path / "env_config.yaml"
    config_file.write_text(
        "env_node_name: env\n"
        "info_topic: system.info\n"
        "command_topics: {}\n"
        "reset_spec: []\n"
        "first_episode_number: 0\n"
        "experiment: test\n"
        "training_run_name: test\n",
        encoding="utf-8",
    )

    result = _validate(str(config_file))

    assert result is None, (
        "config_validation should accept a path to a valid YAML config, "
        f"got {result!r}."
    )


def test_config_validation_rejects_config_path_missing_keys(
    tmp_path: Path,
) -> None:
    """config_validation validates the loaded content of a config path."""
    config_file = tmp_path / "env_config.yaml"
    config_file.write_text("env_node_name: env\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Missing required config keys"):
        _validate(str(config_file))


def test_config_validation_rejects_process_cfg_config_not_dict_or_path(
    base_env_config: dict,
) -> None:
    """A process 'config' that is neither dict nor str is rejected."""
    process_configs = {
        "nodeA": {"type": "sensor", "launch_fn_name": "ok", "config": 123}
    }

    with pytest.raises(
        ValueError,
        match=(
            r"Config for process 'nodeA': 'config' must be a dict or a "
            r"path to a config file"
        ),
    ):
        _validate(dict(base_env_config), process_configs=process_configs)


# ──────────────────────────────────────────────────────────────────────
# command_topics block
# ──────────────────────────────────────────────────────────────────────


def test_command_topics_rejects_non_string_key(
    base_env_config: dict,
) -> None:
    """command_topics keys must be strings."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {123: "nodeA_cmd"}

    with pytest.raises(
        ValueError, match=r"command_topics key must be a string"
    ):
        _validate(cfg)


def test_command_topics_rejects_agent_reference(
    base_env_config: dict,
) -> None:
    """command_topics must not reference agents."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {"A": "agent_cmd"}
    agents = _agents_config(
        {"A": AgentConfig(obs_spec=[], reward_fn="zero_reward")}
    )

    with pytest.raises(
        ValueError, match=r"command_topics cannot reference agent 'A'"
    ):
        _validate(cfg, agents_config=agents)


def test_command_topics_rejects_unknown_process(
    base_env_config: dict,
) -> None:
    """command_topics must reference known nodes."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {"ghost": "ghost_cmd"}

    with pytest.raises(
        ValueError,
        match=r"command_topics references unknown process 'ghost'",
    ):
        _validate(cfg)


@pytest.mark.parametrize("bad_topic", ["", 123, None])
def test_command_topics_rejects_non_string_or_empty_topic(
    base_env_config: dict, bad_topic: object
) -> None:
    """command_topics values must be non-empty strings."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {"nodeA": bad_topic}

    with pytest.raises(
        ValueError,
        match=r"command_topics\['nodeA'\] must be a non-empty string",
    ):
        _validate(cfg)


def test_command_topics_rejects_topic_not_published_by_env(
    base_env_config: dict,
) -> None:
    """command_topics values must be topics published by the env node."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {"nodeA": "nodeA_cmd"}

    with pytest.raises(
        ValueError,
        match=(
            r"Command topic 'nodeA_cmd' for node 'nodeA' is not in the "
            r"published topics"
        ),
    ):
        _validate(cfg, network_config=_network_with_env_publishing(topics=()))


def test_command_topics_accepts_topic_published_by_env(
    base_env_config: dict,
) -> None:
    """command_topics referencing an env-published topic validates."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {"nodeA": "nodeA_cmd"}

    result = _validate(
        cfg,
        network_config=_network_with_env_publishing(topics=("nodeA_cmd",)),
    )

    assert result is None, (
        "config_validation should accept a command topic published by "
        f"the environment node, got {result!r}."
    )


# ──────────────────────────────────────────────────────────────────────
# reset_spec block
# ──────────────────────────────────────────────────────────────────────


def test_reset_spec_rejects_non_list_step(base_env_config: dict) -> None:
    """Each reset_spec step must be a list."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = ["not_a_list"]

    with pytest.raises(ValueError, match=r"reset_spec\[0\] must be a list"):
        _validate(cfg)


@pytest.mark.parametrize(
    "bad_elem",
    [
        ("env",),  # too short
        ("env", FlowGamesCmd(command="go"), "extra"),  # too long
        "env",  # not a tuple/list at all
    ],
)
def test_reset_spec_rejects_elements_that_are_not_pairs(
    base_env_config: dict, bad_elem: object
) -> None:
    """Each reset_spec element must be a (node_name, FlowGamesCmd) pair."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = [[bad_elem]]

    with pytest.raises(
        ValueError,
        match=r"reset_spec\[0\]\[0\] must be a \(node_name, FlowGamesCmd\)",
    ):
        _validate(cfg)


def test_reset_spec_rejects_non_string_node_name(
    base_env_config: dict,
) -> None:
    """reset_spec node names must be strings."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = [[(123, FlowGamesCmd(command="go"))]]

    with pytest.raises(
        ValueError,
        match=r"reset_spec\[0\]\[0\]: node_name must be a string",
    ):
        _validate(cfg)


@pytest.mark.parametrize("bad_cmd", [42, "stop", None, ["stop"]])
def test_reset_spec_rejects_invalid_command_type(
    base_env_config: dict, bad_cmd: object
) -> None:
    """reset_spec commands must be FlowGamesCmd instances or dicts."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = [[("env", bad_cmd)]]

    with pytest.raises(
        ValueError,
        match=r"reset_spec\[0\]\[0\]: command must be a FlowGamesCmd or a dict",
    ):
        _validate(cfg)


def test_reset_spec_rejects_command_dict_without_command_key(
    base_env_config: dict,
) -> None:
    """reset_spec command dicts must contain a 'command' key."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = [[("env", {"data": {}})]]

    with pytest.raises(
        ValueError,
        match=r"reset_spec\[0\]\[0\]: command dict must have a 'command' key",
    ):
        _validate(cfg)


def test_reset_spec_rejects_node_without_command_topic(
    base_env_config: dict,
) -> None:
    """reset_spec nodes must be in command_topics or be the env node."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = [[("nodeA", FlowGamesCmd(command="go"))]]

    with pytest.raises(
        ValueError,
        match=(
            r"reset_spec\[0\]\[0\]: node 'nodeA' is not in command_topics "
            r"and is not the environment node"
        ),
    ):
        _validate(cfg)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"topic": "t"}, r"must have\s+'topic' and 'fn' in data"),
        ({"fn": print}, r"must have\s+'topic' and 'fn' in data"),
        (
            {"topic": 123, "fn": print},
            r"data_collection\s+'topic' must be a string",
        ),
        (
            {"topic": "t", "fn": "not_callable"},
            r"data_collection\s+'fn' must be callable",
        ),
    ],
)
def test_reset_spec_rejects_bad_data_collection_payload(
    base_env_config: dict, data: dict, match: str
) -> None:
    """data_collection commands require a string 'topic' and callable 'fn'."""
    cfg = dict(base_env_config)
    cfg["reset_spec"] = [
        [("env", FlowGamesCmd(command="data_collection", data=data))]
    ]

    with pytest.raises(ValueError, match=match):
        _validate(cfg)


def test_reset_spec_accepts_valid_steps(base_env_config: dict) -> None:
    """A well-formed reset_spec (cmd objects and dicts) validates."""
    cfg = dict(base_env_config)
    cfg["command_topics"] = {"nodeA": "nodeA_cmd"}
    cfg["reset_spec"] = [
        [("nodeA", {"command": "stop_episode"})],
        [
            (
                "env",
                FlowGamesCmd(
                    command="data_collection",
                    data={"topic": "t", "fn": lambda m: m},
                ),
            )
        ],
    ]

    result = _validate(
        cfg,
        network_config=_network_with_env_publishing(topics=("nodeA_cmd",)),
    )

    assert result is None, (
        "config_validation should accept a well-formed reset_spec, "
        f"got {result!r}."
    )


# ──────────────────────────────────────────────────────────────────────
# filters_config block
# ──────────────────────────────────────────────────────────────────────


def test_filters_config_rejects_non_string_topic_keys(
    base_env_config: dict,
) -> None:
    """filters_config keys (topic names) must be strings."""
    cfg = dict(base_env_config)
    cfg["filters_config"] = {123: []}

    with pytest.raises(
        TypeError,
        match=r"filters_config keys \(topic names\) must be strings",
    ):
        _validate(cfg)


@pytest.mark.parametrize("bad_configs", ["not_a_list", {"type": "x"}, 42])
def test_filters_config_rejects_non_list_filter_configs(
    base_env_config: dict, bad_configs: object
) -> None:
    """Each filters_config entry must be a list of filter configurations."""
    cfg = dict(base_env_config)
    cfg["filters_config"] = {"torque": bad_configs}

    with pytest.raises(
        TypeError,
        match=r"filters_config\['torque'\] must be a list of filter",
    ):
        _validate(cfg)


@pytest.mark.parametrize("bad_item", ["not_a_dict", 42, ["type"]])
def test_filters_config_rejects_non_dict_filter_items(
    base_env_config: dict, bad_item: object
) -> None:
    """Each filter configuration in the list must be a dict."""
    cfg = dict(base_env_config)
    cfg["filters_config"] = {"torque": [bad_item]}

    with pytest.raises(
        TypeError, match=r"filters_config\['torque'\]\[0\] must be a dict"
    ):
        _validate(cfg)


@pytest.mark.parametrize(
    "filters_config",
    [
        None,
        {},
        {"torque": []},
        {"torque": [{"type": "ScaleFilter", "parameters": {"scale": 2.0}}]},
    ],
)
def test_filters_config_accepts_valid_values(
    base_env_config: dict, filters_config: object
) -> None:
    """filters_config accepts None, empty, and well-formed dict values."""
    cfg = dict(base_env_config)
    cfg["filters_config"] = filters_config

    result = _validate(cfg)

    assert result is None, (
        "config_validation should accept a valid filters_config "
        f"{filters_config!r}, got {result!r}."
    )


def test_filters_config_accepts_path_to_valid_yaml(tmp_path: Path) -> None:
    """A filters_config path is loaded and validated as a dict."""
    filters_file = tmp_path / "filters.yaml"
    filters_file.write_text(
        "torque:\n  - type: ScaleFilter\n    parameters:\n      scale: 2.0\n",
        encoding="utf-8",
    )
    cfg = {
        "env_node_name": "env",
        "info_topic": "system.info",
        "command_topics": {},
        "reset_spec": [],
        "first_episode_number": 0,
        "experiment": "test",
        "training_run_name": "test",
        "filters_config": str(filters_file),
    }

    result = _validate(cfg)

    assert result is None, (
        "config_validation should accept a filters_config path to a "
        f"valid YAML dict, got {result!r}."
    )


# ──────────────────────────────────────────────────────────────────────
# Clock block
# ──────────────────────────────────────────────────────────────────────


def _clock_config(base_env_config: dict, topic: str = "env.clock") -> dict:
    """base_env_config with a clock block on the given topic."""
    return {**base_env_config, "clock": {"topic": topic, "tick_hz": 30.0}}


def test_clock_topic_is_valid_obs_spec_entry(base_env_config: dict) -> None:
    """An obs spec may require the configured clock topic."""
    agents = _agents_config(
        {
            "A": AgentConfig(
                obs_spec=[{"topic": "env.clock", "include_age": False}],
                reward_fn="zero_reward",
            )
        }
    )

    _validate(_clock_config(base_env_config), agents_config=agents)


def test_clock_topic_in_obs_spec_requires_clock_config(
    base_env_config: dict,
) -> None:
    """Without a clock block, a clock-only obs topic is still unknown."""
    agents = _agents_config(
        {
            "A": AgentConfig(
                obs_spec=[{"topic": "env.clock", "include_age": False}],
                reward_fn="zero_reward",
            )
        }
    )

    with pytest.raises(
        ValueError, match=r"neither subscribes to nor publishes"
    ):
        _validate(dict(base_env_config), agents_config=agents)


def test_clock_topic_must_not_collide_with_published_topic(
    base_env_config: dict,
) -> None:
    """The clock topic cannot be a topic the env publishes on the bus."""
    network = _network_with_env_publishing(topics=("motors.cmd",))

    with pytest.raises(ValueError, match=r"collides with a bus topic"):
        _validate(
            _clock_config(base_env_config, topic="motors.cmd"),
            network_config=network,
        )


def test_clock_topic_must_not_collide_with_subscribed_topic(
    base_env_config: dict,
) -> None:
    """The clock topic cannot be a topic the env subscribes to."""
    network = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=5555, host="localhost"),
            "sensor": TinyNodeDescription(port=5600, host="localhost"),
        },
        connections={
            "sensor": {
                "camera": (TinySubscription(actor="env", cb_name="on_camera"),),
            },
        },
    )

    with pytest.raises(ValueError, match=r"collides with a bus topic"):
        _validate(
            _clock_config(base_env_config, topic="camera"),
            network_config=network,
        )


@pytest.mark.parametrize(
    "clock",
    [
        {"topic": "env.clock"},
        {"topic": "env.clock", "tick_hz": 0.0},
        {"topic": "", "tick_hz": 30.0},
        {"topic": "env.clock", "tick_hz": 30.0, "time_scal": 1.0},
    ],
)
def test_invalid_clock_block_is_rejected(
    base_env_config: dict, clock: dict
) -> None:
    """Malformed clock blocks fail validation."""
    with pytest.raises(ValueError, match="clock"):
        _validate({**base_env_config, "clock": clock})


@pytest.mark.parametrize(
    ("command", "data"),
    [
        ("unknown", {}),
        ("sleep", {}),
        ("sleep", {"duration": -1}),
        ("sleep", {"duration": float("nan")}),
    ],
)
def test_config_rejects_invalid_local_reset_commands(
    base_env_config: dict, command: str, data: dict
) -> None:
    """Malformed local commands fail before the environment starts."""
    cfg = dict(
        base_env_config, reset_spec=[[("env", FlowGamesCmd(command, data))]]
    )
    with pytest.raises(
        ValueError, match=r"Unknown environment command|Sleep duration"
    ):
        _validate(cfg)


@pytest.mark.parametrize(
    "validators",
    [
        {"unknown": lambda cmd: None},
        {"env": lambda cmd: None},
        {"nodeA": "not callable"},
    ],
)
def test_config_rejects_invalid_component_validators(
    base_env_config: dict, validators: dict
) -> None:
    """Validator registration must refer to a component and a callable."""
    cfg = dict(
        base_env_config,
        command_topics={"nodeA": "nodeA_cmd"},
        reset_command_validators=validators,
    )
    with pytest.raises(ValueError, match="reset_command_validators"):
        _validate(
            cfg,
            network_config=_network_with_env_publishing(topics=("nodeA_cmd",)),
        )


def test_config_applies_component_command_validator(
    base_env_config: dict,
) -> None:
    """Custom command restrictions apply to fixed steps as well as agents."""

    def validate(cmd: FlowGamesCmd) -> None:
        raise ValueError("Invalid motor values")

    cfg = dict(
        base_env_config,
        command_topics={"nodeA": "nodeA_cmd"},
        reset_command_validators={"nodeA": validate},
        reset_spec=[[("nodeA", FlowGamesCmd("move"))]],
    )
    with pytest.raises(ValueError, match="Invalid motor values"):
        _validate(
            cfg,
            network_config=_network_with_env_publishing(topics=("nodeA_cmd",)),
        )
