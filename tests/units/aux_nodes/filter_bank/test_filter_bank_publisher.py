"""Unit tests for the filter bank publisher."""

import concurrent.futures
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import portal
import pytest
from tinyros import TinyNetworkConfig

from flowgames.aux_nodes.filter_bank.publisher import (
    VALID_CMDS,
    FilterBankPublisher,
)
from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.environment.types import FlowGamesCmd


def _config() -> dict:
    return {
        "name": "filter_bank_node",
        "info_topic": "/info",
        "output_topic": "/filter/output",
        "log": False,
        "first_episode_number": 0,
    }


@pytest.fixture
def make_publisher(
    empty_network_config: TinyNetworkConfig,
) -> Callable[..., FilterBankPublisher]:
    """Factory building publishers with the TinyROS node init bypassed."""

    def _make(
        filter_fn_factory: Callable[[], Callable[[Any], Any]],
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> FilterBankPublisher:
        config = _config() | (config_overrides or {})
        with patch(
            "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
            return_value=None,
        ):
            return FilterBankPublisher(
                name="filter_bank_node",
                network_config=empty_network_config,
                config=config,
                filter_fn_factory=filter_fn_factory,
                **kwargs,
            )

    return _make


def test_stop_episode_does_not_reset_stateful_filter(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """stop_episode should not reset filter state automatically."""
    created = {"n": 0}

    def factory():
        created["n"] += 1
        offset = created["n"] * 100

        def fn(x):
            return x + offset

        return fn

    pub = make_publisher(factory)

    pub.on_input(1.0)
    has_value, out = pub.get_filtered_output()
    assert has_value is True, "Expected filtered output to be available."
    assert (
        out == 101.0
    ), "Unexpected filtered output before stop_episode command."

    pub.publish = MagicMock()
    pub.on_cmd({"command": "stop_episode", "data": {}})
    assert (
        pub.episode_number == 1
    ), "Episode number should increment on stop_episode."

    pub.on_input(1.0)
    has_value, out = pub.get_filtered_output()
    assert (
        has_value is True
    ), "Expected filtered output to be available after stop_episode."
    assert (
        out == 101.0
    ), "Filter state should not reset automatically on stop_episode."


def test_reset_filter_bank_command_recreates_filter(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """reset_filter_bank command should recreate the stateful filter."""
    created = {"n": 0}

    def factory():
        created["n"] += 1
        offset = float(created["n"])
        return lambda x: x + offset

    pub = make_publisher(factory)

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


def test_reset_warmup_waits_for_fresh_inputs_and_preserves_bootstrap(
    make_publisher: Callable[..., FilterBankPublisher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acknowledge warmup once; bootstrap keeps the collected history."""
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.log_value", MagicMock()
    )
    monkeypatch.setattr(
        "flowgames.component.start_episode_logging", MagicMock()
    )

    def factory():
        total = 0.0

        def update(value):
            nonlocal total
            if value is not None:
                if value < 0:
                    raise ValueError("negative sample")
                total += value
            return total

        return update

    pub = make_publisher(factory, publish_on_input=True)
    pub.publish = MagicMock()
    ready = MagicMock()
    monkeypatch.setattr(pub, "ready", ready)
    pub.on_input(100)
    for _ in range(2):
        ready.reset_mock()
        command = {
            "command": "reset_filter_bank",
            "data": {"warmup_samples": 3},
        }
        pub.on_cmd(portal.unpack(b"".join(portal.pack(command))))
        pub.on_input(None)
        with pytest.raises(ValueError, match="negative sample"):
            pub.on_input(-1)
        pub.on_input(1)
        pub.on_input(2)
        ready.assert_not_called()
        pub.on_input(3)
        ready.assert_called_once_with()
        assert pub.get_filtered_output() == (
            True,
            6.0,
        ), "Warmup must use only readings since the latest reset"
        pub.on_cmd(
            {"command": "start_episode", "data": {"episode_start_time": 0.0}}
        )
        assert pub.get_filtered_output() == (
            True,
            6.0,
        ), "Bootstrap must preserve a filter that returns its warmed estimate"
        ready.reset_mock()
        pub.on_input(4)
        ready.assert_not_called()
        assert pub.get_filtered_output() == (
            True,
            10.0,
        ), "Episode inputs continue from the warmed filter state"


@pytest.mark.parametrize(
    "samples",
    [-1, True, 1.5, "3", None, np.array(True), np.array(1.5), np.array([3])],
)
def test_reset_warmup_rejects_invalid_counts_without_clearing_history(
    make_publisher: Callable[..., FilterBankPublisher], samples: Any
) -> None:
    """Validate the reset command before discarding any filter state."""
    pub = make_publisher(lambda: lambda value: value)
    pub.on_input(7)
    with pytest.raises(ValueError, match="warmup_samples"):
        pub.on_cmd(
            {
                "command": "reset_filter_bank",
                "data": {"warmup_samples": samples},
            }
        )
    assert pub.get_filtered_output() == (
        True,
        7,
    ), "An invalid warmup request must leave the existing estimate intact"


def test_new_reset_replaces_pending_warmup(
    make_publisher: Callable[..., FilterBankPublisher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement reset must start counting fresh samples again."""
    pub = make_publisher(lambda: lambda value: value)
    ready = MagicMock()
    monkeypatch.setattr(pub, "ready", ready)
    command = {"command": "reset_filter_bank", "data": {"warmup_samples": 2}}
    pub.on_cmd(command)
    pub.on_input(1)
    pub.on_cmd(command)
    pub.on_input(2)
    ready.assert_not_called()
    pub.on_input(3)
    ready.assert_called_once_with()


def test_on_input_publishes_immediately_in_event_mode(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """publish_on_input=True should publish from on_input callback."""
    pub = make_publisher(lambda: (lambda x: x + 1.0), publish_on_input=True)

    pub.publish = MagicMock()
    pub.on_input(2.0)

    pub.publish.assert_called_once_with("/filter/output", 3.0)


def test_input_during_construction_waits_for_publication_transport(
    empty_network_config: TinyNetworkConfig,
) -> None:
    """Retain early inputs without publishing through an uninitialized node."""

    def initialize(node: FilterBankPublisher, **kwargs: Any) -> None:
        node.on_input(7)

    with patch(
        "flowgames.aux_nodes.filter_bank.publisher.ComponentNode.__init__",
        new=initialize,
    ):
        pub = FilterBankPublisher(
            name="filter_bank_node",
            network_config=empty_network_config,
            config=_config(),
            filter_fn_factory=lambda: lambda value: value,
            publish_on_input=True,
        )
    assert pub.get_filtered_output() == (
        True,
        7,
    ), "Keep the input that arrived before transport construction completed"
    pub.publish = MagicMock()
    pub.on_input(8)
    pub.publish.assert_called_once_with("/filter/output", 8)


def test_on_input_can_publish_none_output(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """None is a valid filtered output and should still be published."""
    pub = make_publisher(lambda: (lambda _x: None), publish_on_input=True)

    pub.publish = MagicMock()
    pub.on_input(2.0)

    pub.publish.assert_called_once_with("/filter/output", None)


def test_start_episode_bootstraps_initial_output(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """start_episode should publish an initial output from filter_fn(None)."""

    def factory():
        def f(value):
            if value is None:
                return 42.0
            return float(value)

        return f

    pub = make_publisher(factory)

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


# --------------------------------------------------------------------- #
# bootstrap_output publish-retry loop
# --------------------------------------------------------------------- #
class _FakeFuture:
    """Stand-in for a TinyROS publish future resolving to a fixed value."""

    def __init__(self, value: Any) -> None:
        """Store what ``result()`` returns."""
        self._value = value

    def result(self, timeout: float | None = None) -> Any:
        """Return the stored acceptance value."""
        del timeout
        return self._value


def _constant_factory(value: float) -> Callable[[], Callable[[Any], Any]]:
    """Filter factory whose bootstrap value (``filter_fn(None)``) is fixed."""

    def factory() -> Callable[[Any], Any]:
        def fn(sample: Any) -> Any:
            return value if sample is None else float(sample)

        return fn

    return factory


def test_bootstrap_output_retries_until_the_environment_accepts(
    make_publisher: Callable[..., FilterBankPublisher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bootstrap value is republished until the environment takes it.

    At episode start the environment may not yet be subscribed, and the
    bootstrap value is the only one an event-driven filter bank emits
    before its first input -- dropping it would leave the consumer with
    no value for the whole episode.
    """
    pub = make_publisher(_constant_factory(42.0))
    calls: list[tuple[str, Any]] = []
    accepted_on = 3

    def publish(topic: str, value: Any) -> list[_FakeFuture]:
        calls.append((topic, value))
        return [_FakeFuture(len(calls) >= accepted_on)]

    pub.publish = publish  # type: ignore[method-assign]
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.time.sleep",
        lambda _seconds: None,
    )

    pub.bootstrap_output()

    assert (
        len(calls) == accepted_on
    ), f"Publishing must be retried until accepted, got {len(calls)} attempts"
    assert calls[-1] == (
        "/filter/output",
        42.0,
    ), f"The bootstrap value must be the one finally accepted, got {calls[-1]}"


@pytest.mark.parametrize(
    "result", [pytest.param(True, id="true"), pytest.param(None, id="none")]
)
def test_bootstrap_output_treats_true_and_none_as_accepted(
    make_publisher: Callable[..., FilterBankPublisher],
    result: Any,
) -> None:
    """Both acceptance signals end the retry loop after one publish.

    A topic with no subscriber resolves to ``None`` rather than ``True``,
    and that is not a rejection.
    """
    pub = make_publisher(_constant_factory(42.0))
    calls: list[Any] = []

    def publish(topic: str, value: Any) -> list[_FakeFuture]:
        calls.append(value)
        return [_FakeFuture(result)]

    pub.publish = publish  # type: ignore[method-assign]

    pub.bootstrap_output()

    assert len(calls) == 1, f"Expected a single publish, got {len(calls)}"


def test_bootstrap_output_requires_every_future_to_accept(
    make_publisher: Callable[..., FilterBankPublisher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One rejecting subscriber is enough to retry the whole publish.

    A publish fans out to every subscriber, so the value has landed only
    once none of them refused it.
    """
    pub = make_publisher(_constant_factory(42.0))
    rounds: list[int] = []

    def publish(topic: str, value: Any) -> list[_FakeFuture]:
        rounds.append(len(rounds))
        if len(rounds) == 1:
            return [_FakeFuture(True), _FakeFuture(False)]
        return [_FakeFuture(True), _FakeFuture(True)]

    pub.publish = publish  # type: ignore[method-assign]
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.time.sleep",
        lambda _seconds: None,
    )

    pub.bootstrap_output()

    assert len(rounds) == 2, (
        "One rejecting subscriber must retry the whole publish, got"
        f" {len(rounds)} rounds"
    )


def test_bootstrap_output_reports_progress_once_per_second(
    make_publisher: Callable[..., FilterBankPublisher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long wait is reported at most once a second, not once a retry.

    The retry loop spins at ``POLLING_TIME_S``, so logging every attempt
    would bury the run's output.
    """
    pub = make_publisher(_constant_factory(42.0))
    logger = MagicMock()
    monkeypatch.setattr(pub, "_summary_logger", logger)
    # One second of fake wait elapses per retry, so a per-attempt log and a
    # per-second log are distinguishable.
    clock = iter([0.0, 0.0] + [float(i) for i in range(1, 200)])
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.time.perf_counter",
        lambda: next(clock),
    )
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.time.sleep",
        lambda _seconds: None,
    )
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.BOOTSTRAP_DELIVERY_TIMEOUT_S",
        10.0,
    )
    calls: list[Any] = []

    def publish(topic: str, value: Any) -> list[_FakeFuture]:
        calls.append(value)
        return [_FakeFuture(len(calls) >= 4)]

    pub.publish = publish  # type: ignore[method-assign]

    pub.bootstrap_output()

    waiting = [
        str(call[0][0])
        for call in logger.info.call_args_list
        if "Trying to publish bootstrap value" in str(call[0][0])
    ]
    assert (
        len(waiting) == 3
    ), f"Expected one progress line per elapsed second, got {waiting}"
    assert any(
        "published successfully" in str(call[0][0])
        for call in logger.info.call_args_list
    ), "Acceptance must be reported"


def test_bootstrap_output_has_one_bounded_delivery_deadline(
    make_publisher: Callable[..., FilterBankPublisher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled environment cannot hold an episode-start callback forever."""
    pub = make_publisher(_constant_factory(42.0))
    logger = MagicMock()
    monkeypatch.setattr(pub, "_summary_logger", logger)
    monkeypatch.setattr(
        "flowgames.aux_nodes.filter_bank.publisher.BOOTSTRAP_DELIVERY_TIMEOUT_S",
        0.02,
    )

    def publish(
        _topic: str, _value: Any
    ) -> list[concurrent.futures.Future[Any]]:
        return [concurrent.futures.Future()]

    pub.publish = publish  # type: ignore[method-assign]

    started = time.perf_counter()
    pub.bootstrap_output()
    elapsed = time.perf_counter() - started

    assert (
        elapsed < 0.2
    ), "Bootstrap delivery must return under its one total timeout budget"
    assert (
        logger.warning.called
    ), "A bootstrap delivery timeout must be visible through Goggles"


def test_bootstrap_output_does_not_publish_in_timer_mode(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """Timer-driven banks only initialize; the timer does the publishing."""
    pub = make_publisher(
        _constant_factory(42.0), config_overrides={"sampling_hz": 10.0}
    )
    pub.publish = MagicMock()  # type: ignore[method-assign]

    pub.bootstrap_output()

    assert pub.publish.mock_calls == [], (
        "A timer-driven bank must leave publishing to the timer, got"
        f" {pub.publish.mock_calls}"
    )
    assert pub.get_filtered_output() == (
        True,
        42.0,
    ), "The filter state must still be initialized in timer mode"


# --------------------------------------------------------------------- #
# _on_cmd
# --------------------------------------------------------------------- #
def test_on_cmd_reset_filter_bank_recreates_the_filter_and_reports_ready(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """The reset command drops the stateful filter and answers ready."""
    created = {"n": 0}

    def factory() -> Callable[[Any], Any]:
        created["n"] += 1
        return lambda sample: sample

    pub = make_publisher(factory)
    pub.publish = MagicMock()  # type: ignore[method-assign]
    before = created["n"]

    pub._on_cmd(FlowGamesCmd(command="reset_filter_bank"))

    assert created["n"] == before + 1, "A fresh filter must be built"
    assert pub.get_filtered_output() == (
        False,
        None,
    ), f"Reset must drop the stateful filter, got {pub.get_filtered_output()}"
    published = [
        call.args[1]["state"] for call in pub.publish.mock_calls  # type: ignore[attr-defined]
    ]
    assert (
        "ready" in published
    ), f"The reset must be answered with ready, got {published}"


def test_on_cmd_rejects_an_unknown_command_and_lists_the_valid_ones(
    make_publisher: Callable[..., FilterBankPublisher],
) -> None:
    """An unrecognized command names what would have been accepted."""
    pub = make_publisher(_constant_factory(42.0))

    with pytest.raises(ValueError, match="Received invalid command") as excinfo:
        pub._on_cmd(FlowGamesCmd(command="reset_everything"))

    message = str(excinfo.value)
    for command in BASE_VALID_CMDS + VALID_CMDS:
        assert (
            command in message
        ), f"The error must list the valid command {command!r}, got: {message}"
