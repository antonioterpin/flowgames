"""Network-free tests for the water channel's TinyROS publisher node.

``ChannelPublisher`` wires actuator topics into ``SimWaterChannel`` and
gates sensor publishes on data readiness. These tests replace the TinyROS
network with mocks and pin the wiring: one callback per actuator topic,
received values reaching the simulator and the episodic log, unready
sensors withholding their publish, and the per-instance loggers resolved
from the central pair with a component-logger fallback.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from flowgames.component import ComponentNode
from flowgames.sim_water_channel import publisher as publisher_module
from flowgames.sim_water_channel.channel import ChannelConfig
from flowgames.sim_water_channel.publisher import ChannelPublisher


def _config() -> ChannelConfig:
    """A minimal valid channel configuration."""
    return ChannelConfig(
        name="channel",
        cmd_topic="cmd",
        info_topic="info",
        sensor_publish_hz={"drag": 10.0},
    )


def _publisher() -> Any:
    """Build a ChannelPublisher without a TinyROS network."""
    instance = cast(Any, object.__new__(ChannelPublisher))
    instance.name = "channel"
    instance.sensor_topics = ["drag"]
    instance.is_stopping = False
    instance._summary_logger = MagicMock()
    instance._episodic_logger = MagicMock()
    instance.publish = MagicMock()
    return instance


def test_init_creates_a_callback_per_actuator_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every non-command subscription gets a generated callback."""
    monkeypatch.setattr(
        publisher_module, "get_loggers", lambda: (MagicMock(), MagicMock())
    )
    node_inits: list[dict[str, Any]] = []

    def _record_init(_self: Any, **kwargs: Any) -> None:
        """Record the TinyROS node construction instead of performing it."""
        node_inits.append(kwargs)

    monkeypatch.setattr(ComponentNode, "__init__", _record_init)
    network_config = MagicMock()
    network_config.get_subscribers_for_node.return_value = {
        "cmd": "on_cmd_topic",
        "propeller": "on_propeller",
    }
    network_config.get_publishers_for_node.return_value = {
        "info": "pub_info",
        "drag": "pub_drag",
    }

    publisher = cast(
        Any,
        ChannelPublisher(
            config=_config(),
            network_config=network_config,
            update_state_fn=MagicMock(),
        ),
    )

    assert publisher.actuator_topics == [
        "propeller"
    ], "Actuator topics are every subscription except the command topic."
    assert publisher.sensor_topics == [
        "drag"
    ], "Sensor topics are every publication except the info topic."
    assert callable(
        publisher.on_propeller
    ), "Each actuator topic must get a generated callback."
    publisher._summary_logger.info.assert_called_once()
    assert len(node_inits) == 1, "The TinyROS node must be built exactly once."


def test_set_loggers_uses_the_central_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Central loggers, when set, become the instance loggers."""
    instance = cast(Any, object.__new__(ChannelPublisher))
    summary, episodic = MagicMock(), MagicMock()
    monkeypatch.setattr(
        publisher_module, "get_loggers", lambda: (summary, episodic)
    )

    instance.set_loggers()

    assert (
        instance._summary_logger is summary
    ), "The central summary logger must become the instance logger."
    assert (
        instance._episodic_logger is episodic
    ), "The central episodic logger must become the instance logger."


def test_set_loggers_falls_back_to_component_loggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without central loggers, component loggers are created."""
    instance = cast(Any, object.__new__(ChannelPublisher))
    created = (MagicMock(), MagicMock())
    monkeypatch.setattr(publisher_module, "get_loggers", lambda: (None, None))
    create = MagicMock(return_value=created)
    monkeypatch.setattr(publisher_module, "create_component_loggers", create)

    instance.set_loggers()

    create.assert_called_once_with(
        name="flowgames.channel", first_episode_number=0
    )
    assert (
        instance._summary_logger is created[0]
    ), "The created summary logger must become the instance logger."
    assert (
        instance._episodic_logger is created[1]
    ), "The created episodic logger must become the instance logger."


def test_on_actuator_topic_forwards_and_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registered actuator value reaches the simulator and the log."""
    publisher = _publisher()
    on_data = MagicMock()
    publisher.simulator = SimpleNamespace(
        actuator_values={"propeller": None}, on_actuator_data=on_data
    )
    log = MagicMock()
    monkeypatch.setattr(publisher_module, "log_value", log)

    publisher.on_actuator_topic("propeller", [0.5])

    on_data.assert_called_once_with("propeller", [0.5])
    log.assert_called_once_with(
        value=[0.5],
        prefix="channel/propeller/received",
        logger_type="episodic",
    )


def test_on_actuator_topic_rejects_an_unregistered_topic() -> None:
    """Data on an unknown actuator topic is a hard error."""
    publisher = _publisher()
    publisher.simulator = SimpleNamespace(actuator_values={})

    with pytest.raises(ValueError, match="unregistered actuator topic"):
        publisher.on_actuator_topic("propeller", [0.5])


def test_stop_flags_the_node() -> None:
    """Stopping marks the node and logs through the instance."""
    publisher = _publisher()

    publisher.stop()

    assert publisher.is_stopping, "stop() must mark the node as stopping."
    publisher._summary_logger.info.assert_called_once()


def test_publish_topic_withholds_an_unready_sensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sensor without data publishes nothing and logs the skip."""
    publisher = _publisher()
    publisher.simulator = SimpleNamespace(
        get_sensor_value=MagicMock(return_value=None)
    )
    monkeypatch.setattr(publisher_module, "log_value", MagicMock())

    publisher.publish_topic("drag")

    publisher.publish.assert_not_called()
    publisher._episodic_logger.debug.assert_called_once()


def test_publish_topic_publishes_and_logs_ready_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ready sensor value is published and logged."""
    publisher = _publisher()
    publisher.simulator = SimpleNamespace(
        get_sensor_value=MagicMock(return_value=3.5)
    )
    log = MagicMock()
    monkeypatch.setattr(publisher_module, "log_value", log)

    publisher.publish_topic("drag")

    publisher.publish.assert_called_once_with("drag", 3.5)
    log.assert_called_once_with(
        value=3.5,
        prefix="channel/drag/published",
        logger_type="episodic",
    )


def test_publish_topic_rejects_an_unregistered_topic() -> None:
    """Publishing on an unknown sensor topic is a hard error."""
    publisher = _publisher()

    with pytest.raises(ValueError, match="unregistered sensor topic"):
        publisher.publish_topic("flow")
