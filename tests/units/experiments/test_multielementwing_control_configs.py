"""Config, node configs and network of multielementwing_control setup_v1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from experiments.multielementwing_control.setup_v1.build_config import (
    build_propeller_layout,
)
from experiments.multielementwing_control.setup_v1.configs import dreamer_agent
from experiments.multielementwing_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.multielementwing_control.setup_v1.process_configs import (
    build_process_configs,
)
from flowgames.actuation import factory as actuator_factory
from flowgames.actuation.actuator import get_actuator_config_from_dict
from flowgames.actuation.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.actuation.myactuator.config import ActuatorConfigMyActuator


def _compose(*overrides: str) -> DictConfig:
    """Compose explicit inputs for node wiring, plus ``overrides``."""
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        return compose(
            config_name="config",
            overrides=[
                "agent=dreamer",
                "active_elements=3",
                "control_hz=17",
                "propellers.prop_ids=[6,9]",
                "propellers.prop_speeds_rpm=[-125,240]",
                "multielementwing.tare_on_start=true",
                "multielementwing.tare_settle_s=2.5",
                *overrides,
            ],
        )


def _process_configs(*overrides: str) -> dict[str, dict[str, Any]]:
    """Build nodes from the test inputs, plus ``overrides``."""
    cfg = _compose(*overrides)
    layout = build_propeller_layout(
        prop_ids=list(cfg.propellers.prop_ids),
        prop_speeds_rpm=list(cfg.propellers.prop_speeds_rpm),
    )
    section = OmegaConf.to_container(cfg.multielementwing, resolve=True)
    assert isinstance(section, dict), "The section must be a mapping"
    return build_process_configs(
        active_elements=int(cfg.active_elements),
        layout=layout,
        control_hz=float(cfg.control_hz),
        multielementwing=cast(dict[str, Any], section),
        agent_process={
            "type": "agent",
            "launch_fn_name": "launch_dreamer_agent",
            "config": dreamer_agent.build_dreamer_agent_config(
                active_elements=int(cfg.active_elements),
                max_episodes=1,
                max_steps_per_episode=1,
                model_save_path="/tmp/model",
                logdir="/tmp/logs",
                dreamer_configs=list(cfg.agent.dreamer_configs),
            ),
        },
    )


@pytest.fixture
def warning_log(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Spy on every warning, without a machine-local overlay."""
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", "/nonexistent/local.yaml")
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    return log


def _subscribers(node: str, topic: str) -> dict[str, str]:
    """Actor -> callback of every subscriber ``node`` publishes to."""
    publishers = NETWORK_CONFIG.get_publishers_for_node(node)
    return {sub.actor: sub.cb_name for sub in publishers.get(topic, [])}


def _data_topics(node: str) -> set[str]:
    """Topics ``node`` publishes, apart from the info topic."""
    return set(NETWORK_CONFIG.get_publishers_for_node(node)) - {Topics.INFO}


def test_multielementwing_node_loads_the_experiment_values(
    warning_log: MagicMock,
) -> None:
    """The node config loads with home pose, bands and tare, no unknown key."""
    cfg = _compose()
    node = _process_configs()[Nodes.MULTIELEMENTWING]["config"]
    config = get_actuator_config_from_dict(node)
    assert isinstance(
        config, ActuatorConfigMultiElementWing
    ), "The node must load the multielementwing config"
    assert (
        not warning_log.warning.called
    ), f"No key may be unknown, got {warning_log.warning.call_args_list}"
    assert config.home_pose == tuple(
        cfg.multielementwing.home_pose
    ), "The node must move to the experiment's home pose"
    assert config.coord_max == tuple(
        cfg.multielementwing.coord_max
    ), "The node must map commands into the experiment's bands"
    assert config.tare_on_start, "The node tares once at start"
    assert (
        config.tare_settle_s == cfg.multielementwing.tare_settle_s > 0
    ), "The node lets the setup settle at home before the tare"
    assert node["sampling_hz"] == 17, "Forward the configured feedback rate"


def _average(window_size: int) -> dict[str, Any]:
    """One entry of ``filter_configs``."""
    return {"type": "AverageFilter", "parameters": {"window_size": window_size}}


@pytest.fixture
def machine_average(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A component default of 7 samples, set by a machine's ``local.yaml``."""
    local = tmp_path / "local.yaml"
    local.write_text(
        "multielementwing:\n  filter_configs:\n    - type: AverageFilter\n"
        "      parameters: {window_size: 7}\n"
    )
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))


@pytest.mark.usefixtures("machine_average")
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ([], [_average(7)]),
        (["+multielementwing.filter_configs=[]"], []),
        (
            [
                "+multielementwing.filter_configs=[{type: AverageFilter,"
                "parameters: {window_size: 3}}]"
            ],
            [_average(3)],
        ),
    ],
    ids=["component-default", "switched-off", "replaced"],
)
def test_an_experiment_can_replace_or_empty_the_force_filter(
    overrides: list[str], expected: list[dict[str, Any]]
) -> None:
    """The experiment's list wins as a whole over the component default."""
    node = _process_configs(*overrides)[Nodes.MULTIELEMENTWING]["config"]
    config = get_actuator_config_from_dict(node)
    assert isinstance(
        config, ActuatorConfigMultiElementWing
    ), "The node must load the multielementwing config"
    assert [
        entry.to_dict() for entry in config.filter_configs
    ] == expected, "The node must get exactly this filter chain"


def test_an_invalid_force_filter_stops_the_run_before_it_starts() -> None:
    """The node config is checked while the processes are assembled."""
    with pytest.raises(ValueError, match="filter_configs"):
        _process_configs("+multielementwing.filter_configs=[{type: Nothing}]")


@pytest.mark.usefixtures("warning_log")
def test_the_simulated_node_ignores_the_force_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The simulated node has no forces: it echoes commands as they are."""
    monkeypatch.setattr(actuator_factory, "RUN_ON_HARDWARE", False)
    node = _process_configs(
        "+multielementwing.filter_configs=[{type: AverageFilter,"
        "parameters: {window_size: 3}}]"
    )[Nodes.MULTIELEMENTWING]["config"]
    actuator = actuator_factory.get_actuator(
        get_actuator_config_from_dict(node)
    )
    for value in (0.0, 0.6):
        actuator.apply(dict.fromkeys(range(12), value))
    assert np.array_equal(
        actuator.get_feedback(), np.full(12, 0.6)
    ), "The simulated feedback is the last command, without an average"


def test_propeller_node_commands_only_the_preset_motors(
    warning_log: MagicMock,
) -> None:
    """The propeller node holds the preset's motors at their speeds."""
    node = _process_configs()[Nodes.MOTORS]["config"]
    config = get_actuator_config_from_dict(node)
    assert isinstance(
        config, ActuatorConfigMyActuator
    ), "The propellers are MyActuator motors"
    assert config.motor_ids == (
        6,
        9,
    ), "Only the preset's propellers may be on the node"
    assert config.max_actuation_speed == (
        125.0,
        240.0,
    ), "Each propeller's top speed is its preset speed"
    assert (
        not warning_log.warning.called
    ), f"No key may be unknown, got {warning_log.warning.call_args_list}"
    assert node["sampling_hz"] == 17, "Forward the configured feedback rate"


def test_propeller_layout_from_signed_speeds() -> None:
    """A signed speed gives its magnitude as top speed and its sign as reset."""
    layout = build_propeller_layout(
        prop_ids=[8, 20], prop_speeds_rpm=[-300.0, 300.0]
    )
    assert layout.motor_ids == [8, 20], "The preset's ids, in order"
    assert layout.max_actuation_speed == [
        300.0,
        300.0,
    ], "The top speed is the speed's magnitude"
    assert layout.reset_values == [
        -1.0,
        1.0,
    ], "The reset value times the top speed is the signed speed"


def test_filter_bank_publishes_the_observation_at_the_control_rate() -> None:
    """The filter publishes observations at the requested control rate."""
    node = _process_configs()[Nodes.FILTER]["config"]
    assert (
        node["active_elements"] == 3
    ), "The filter must select the active elements of the config"
    assert (
        node["output_topic"] == Topics.OBSERVATION
    ), "The filter bank must publish the agent's observation"
    assert node["sampling_hz"] == 17, "One observation per environment step"


def test_every_node_config_names_a_network_node() -> None:
    """Each process config other than the agent's is a network node."""
    for name, process in _process_configs().items():
        if process["type"] == "agent":
            continue
        assert (
            NETWORK_CONFIG.get_node_by_name(name) is not None
        ), f"Node '{name}' must be in the network"


def test_the_action_reaches_only_the_multielementwing_node() -> None:
    """The agent's action goes to the multielementwing, never the propellers."""
    assert _subscribers(Nodes.ENV, Topics.ACTION) == {
        Nodes.MULTIELEMENTWING: "on_actuation_command"
    }, "Only the multielementwing node may take the agent's action"


def test_feedback_reaches_the_filter_bank_and_the_environment() -> None:
    """The 25-value feedback feeds the observation filter and the reward."""
    assert _data_topics(Nodes.MULTIELEMENTWING) == {
        Topics.FEEDBACK
    }, "An actuator node publishes exactly one data topic"
    subscribers = _subscribers(Nodes.MULTIELEMENTWING, Topics.FEEDBACK)
    assert (
        subscribers.get(Nodes.FILTER) == "on_input"
    ), "The filter bank must select the observation from the feedback"
    assert (
        Nodes.ENV in subscribers
    ), "The environment must receive the feedback for the reward"


def test_the_observation_reaches_the_environment() -> None:
    """The filter bank's observation is delivered to the environment."""
    assert _data_topics(Nodes.FILTER) == {
        Topics.OBSERVATION
    }, "The filter bank publishes only the observation"
    assert Nodes.ENV in _subscribers(
        Nodes.FILTER, Topics.OBSERVATION
    ), "The agent reads the observation through the environment"


def test_propeller_speeds_reach_the_environment() -> None:
    """The propeller node publishes its speeds to the environment."""
    assert _data_topics(Nodes.MOTORS) == {
        Topics.MOTOR_SPEED
    }, "An actuator node publishes exactly one data topic"
    assert Nodes.ENV in _subscribers(
        Nodes.MOTORS, Topics.MOTOR_SPEED
    ), "The environment must receive the propeller speeds"


@pytest.mark.parametrize(
    ("node", "command_topic"),
    [
        (Nodes.MULTIELEMENTWING, Topics.MULTIELEMENTWING_CMD),
        (Nodes.MOTORS, Topics.MOTORS_CMD),
        (Nodes.FILTER, Topics.FILTER_CMD),
    ],
)
def test_every_node_takes_commands_and_reports_its_state(
    node: str, command_topic: str
) -> None:
    """Each node gets lifecycle commands and reports on the info topic."""
    assert _subscribers(Nodes.ENV, command_topic) == {
        node: "on_cmd"
    }, f"The environment must command '{node}' on its own topic"
    assert Nodes.ENV in _subscribers(
        node, Topics.INFO
    ), f"'{node}' must report its state to the environment"
