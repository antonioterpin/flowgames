"""Unit tests for filter bank launcher."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest
from tinyros import TinyNetworkConfig

from flowgames.aux_nodes.filter_bank import launch_filter_bank


@pytest.fixture
def config() -> dict:
    """Minimal filter-bank launcher config for the tests."""
    return {
        "name": "filter_bank_node",
        "experiment": "unit_test",
        "training_run_name": "filter_bank",
        "info_topic": "/info",
        "output_topic": "/filter/output",
        "sampling_hz": 20.0,
        "first_episode_number": 0,
    }


@pytest.fixture
def network_config(pick_free_port) -> TinyNetworkConfig:
    """TinyROS network config on a free port for the tests."""
    port = pick_free_port()
    return TinyNetworkConfig(
        nodes={"filter_bank_node": MagicMock(port=port, host="localhost")},
        connections={
            "filter_bank_node": {
                "/filter/output": [],
                "/info": [],
            }
        },
    )


def test_launch_filter_bank_runs(
    config: dict,
    network_config: TinyNetworkConfig,
) -> None:
    """Launcher should create publisher and exit cleanly on shutdown."""
    with (
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.FilterBankPublisher"
        ) as pub_cls,
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.gg.GracefulShutdown"
        ) as gs,
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.create_component_loggers"
        ) as create_logs,
    ):
        create_logs.return_value = (MagicMock(), MagicMock())
        pub = pub_cls.return_value
        pub.is_stopping = True
        pub.publish = MagicMock()
        pub.ready = MagicMock()

        gs.return_value.__enter__.return_value.stop = True
        gs.return_value.__exit__.return_value = False

        launch_filter_bank(
            config,
            MagicMock(),
            network_config,
            filter_fn_factory=lambda: (lambda x: x),
        )

        pub_cls.assert_called_once()
        kwargs = pub_cls.call_args.kwargs
        assert (
            kwargs["name"] == "filter_bank_node"
        ), "FilterBankPublisher should receive the configured node name."
        assert (
            kwargs["network_config"] is network_config
        ), "FilterBankPublisher should receive the provided network config."
        assert (
            kwargs["config"] is config
        ), "FilterBankPublisher should receive the original config dict."
        assert callable(
            kwargs["filter_fn_factory"]
        ), "Filter factory should be forwarded to FilterBankPublisher."
        assert (
            kwargs["publish_on_input"] is False
        ), "Timer mode should disable publish_on_input."
        create_logs.assert_called_once()
        pub.ready.assert_called_once_with()
        pub.publish.assert_called_once_with(
            "/info",
            {
                "node_id": "filter_bank_node",
                "state": "terminated",
                "error_message": None,
            },
        )
        assert (
            pub.publish.call_count == 1
        ), "Only terminated publish is expected when ready() is mocked."


def test_sampling_hz_negative_raises(
    config: dict, network_config: TinyNetworkConfig
) -> None:
    """sampling_hz < 0 should raise ValueError."""
    config["sampling_hz"] = -1.0
    with pytest.raises(ValueError, match="sampling_hz must be >= 0"):
        launch_filter_bank(
            config,
            MagicMock(),
            network_config,
            filter_fn_factory=lambda: (lambda x: x),
        )


def test_launch_filter_bank_without_sampling_hz_uses_event_mode(
    config: dict,
    network_config: TinyNetworkConfig,
) -> None:
    """Missing sampling_hz should enable publish-on-input mode."""
    config.pop("sampling_hz")

    with (
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.FilterBankPublisher"
        ) as pub_cls,
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.gg.GracefulShutdown"
        ) as gs,
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.create_component_loggers",
            return_value=(MagicMock(), MagicMock()),
        ),
    ):
        pub = pub_cls.return_value
        pub.is_stopping = True

        gs.return_value.__enter__.return_value.stop = True
        gs.return_value.__exit__.return_value = False

        launch_filter_bank(
            config,
            MagicMock(),
            network_config,
            filter_fn_factory=lambda: (lambda x: x),
        )

        assert (
            pub_cls.call_args.kwargs["publish_on_input"] is True
        ), "Missing sampling_hz should enable publish_on_input mode."


def test_event_mode_past_run_start_time_does_not_spin(
    config: dict,
    network_config: TinyNetworkConfig,
) -> None:
    """Event mode with a past run_start_time must not spin (issue #36).

    In event-driven mode period is 0, and the environment always injects a past
    ``run_start_time``. The old ``while next_sample < now: next_sample +=
    period`` loop advanced by 0 and hung forever *after* ``ready()`` was
    published. The launcher must instead reach shutdown and return promptly.
    """
    config.pop("sampling_hz")  # event-driven mode -> period == 0.0
    config["run_start_time"] = (
        time.perf_counter() - 3600.0
    )  # an hour in the past

    with (
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.FilterBankPublisher"
        ) as pub_cls,
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.gg.GracefulShutdown"
        ) as gs,
        patch(
            "flowgames.aux_nodes.filter_bank.filter_bank_launcher.create_component_loggers",
            return_value=(MagicMock(), MagicMock()),
        ),
    ):
        pub = pub_cls.return_value
        pub.is_stopping = True
        gs.return_value.__enter__.return_value.stop = True
        gs.return_value.__exit__.return_value = False

        done = threading.Event()

        def _run() -> None:
            launch_filter_bank(
                config,
                MagicMock(),
                network_config,
                filter_fn_factory=lambda: (lambda x: x),
            )
            done.set()

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        assert done.wait(timeout=10.0), (
            "Launcher hung in the run_start_time alignment loop "
            "(event mode, period == 0.0)."
        )
        pub.ready.assert_called_once_with()


def test_both_publish_and_log_disabled_raises(
    config: dict,
    network_config: TinyNetworkConfig,
) -> None:
    """At least one of publish/log must stay enabled."""
    config["publish"] = False
    config["log"] = False

    with pytest.raises(ValueError, match="both publish and log"):
        launch_filter_bank(
            config,
            MagicMock(),
            network_config,
            filter_fn_factory=lambda: (lambda x: x),
        )
