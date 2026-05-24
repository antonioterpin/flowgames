"""Unit tests for the filter bank publisher."""

from unittest.mock import MagicMock, patch

from tinyros import TinyNetworkConfig

from flowgames.aux_nodes.filter_bank.publisher import FilterBankPublisher


def _network_config() -> TinyNetworkConfig:
    return TinyNetworkConfig(nodes={}, connections={})


def _config() -> dict:
    return {
        "name": "filter_bank_node",
        "info_topic": "/info",
        "output_topic": "/filter/output",
        "log": False,
        "first_episode_number": 0,
    }


def test_stop_episode_does_not_reset_stateful_filter() -> None:
    """stop_episode should not reset filter state automatically."""
    created = {"n": 0}

    def factory():
        created["n"] += 1
        offset = created["n"] * 100

        def fn(x):
            return x + offset

        return fn

    with patch(
        "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
        return_value=None,
    ):
        pub = FilterBankPublisher(
            name="filter_bank_node",
            network_config=_network_config(),
            config=_config(),
            filter_fn_factory=factory,
        )

    pub.on_input(1.0)
    has_value, out = pub.get_filtered_output()
    assert has_value is True, "Expected filtered output to be available."
    assert out == 101.0, (
        "Unexpected filtered output before stop_episode command."
    )

    pub.publish = MagicMock()
    pub.on_cmd({"command": "stop_episode", "data": {}})
    assert pub.episode_number == 1, (
        "Episode number should increment on stop_episode."
    )

    pub.on_input(1.0)
    has_value, out = pub.get_filtered_output()
    assert (
        has_value is True
    ), "Expected filtered output to be available after stop_episode."
    assert out == 101.0, (
        "Filter state should not reset automatically on stop_episode."
    )


def test_reset_filter_bank_command_recreates_filter() -> None:
    """reset_filter_bank command should recreate the stateful filter."""
    created = {"n": 0}

    def factory():
        created["n"] += 1
        offset = float(created["n"])
        return lambda x: x + offset

    with patch(
        "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
        return_value=None,
    ):
        pub = FilterBankPublisher(
            name="filter_bank_node",
            network_config=_network_config(),
            config=_config(),
            filter_fn_factory=factory,
        )

    pub.on_input(0.0)
    assert pub.get_filtered_output() == (
        True,
        1.0,
    ), "Unexpected filtered output before reset_filter_bank command."

    pub.publish = MagicMock()
    pub.on_cmd({"command": "reset_filter_bank", "data": {}})
    pub.on_input(0.0)
    assert pub.get_filtered_output() == (
        True,
        2.0,
    ), "Filter output should reflect the recreated filter after reset."


def test_on_input_publishes_immediately_in_event_mode() -> None:
    """publish_on_input=True should publish from on_input callback."""
    with patch(
        "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
        return_value=None,
    ):
        pub = FilterBankPublisher(
            name="filter_bank_node",
            network_config=_network_config(),
            config=_config(),
            filter_fn_factory=lambda: (lambda x: x + 1.0),
            publish_on_input=True,
        )

    pub.publish = MagicMock()
    pub.on_input(2.0)

    pub.publish.assert_called_once_with("/filter/output", 3.0)


def test_on_input_can_publish_none_output() -> None:
    """None is a valid filtered output and should still be published."""
    with patch(
        "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
        return_value=None,
    ):
        pub = FilterBankPublisher(
            name="filter_bank_node",
            network_config=_network_config(),
            config=_config(),
            filter_fn_factory=lambda: (lambda _x: None),
            publish_on_input=True,
        )

    pub.publish = MagicMock()
    pub.on_input(2.0)

    pub.publish.assert_called_once_with("/filter/output", None)


def test_start_episode_bootstraps_initial_output() -> None:
    """start_episode should publish an initial output from filter_fn(None)."""

    def factory():
        def f(value):
            if value is None:
                return 42.0
            return float(value)

        return f

    with patch(
        "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
        return_value=None,
    ):
        pub = FilterBankPublisher(
            name="filter_bank_node",
            network_config=_network_config(),
            config=_config(),
            filter_fn_factory=factory,
        )

    pub.publish = MagicMock()
    pub.on_cmd(
        {
            "command": "start_episode",
            "data": {"episode_start_time": 0.0},
        }
    )

    pub.publish.assert_any_call("/filter/output", 42.0)
    assert pub.get_filtered_output() == (
        True,
        42.0,
    ), "Initial bootstrap output should be available after start_episode."
