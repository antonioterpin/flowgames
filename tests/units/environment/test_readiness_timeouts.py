"""Bounded environment setup/reset barriers and their diagnostics."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import (
    ComponentStatus,
    FlowGamesEnvironmentState,
)
from flowgames.environment.types import FlowGamesCmd


class _Clock:
    """Monotonic clock advanced only by the patched sleep function."""

    value = 0.0

    def now(self) -> float:
        """Return the current fake time."""
        return self.value

    def sleep(self, duration: float) -> None:
        """Advance fake time by a useful minimum polling quantum."""
        self.value += max(duration, 0.01)


class _LiveProcess:
    """Small portal.Process stand-in that remains alive forever."""

    running = True
    pid = 4321


def _bare_environment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    state: FlowGamesEnvironmentState,
) -> tuple[FlowGamesEnvironment, MagicMock, MagicMock]:
    """Build only the environment state needed by readiness helpers."""
    clock = _Clock()
    logger = MagicMock()
    monkeypatch.setattr(env_module.time, "perf_counter", clock.now)
    monkeypatch.setattr(env_module.time, "sleep", clock.sleep)
    monkeypatch.setitem(
        env_module.loggers,
        "env",
        SimpleNamespace(summary=logger),
    )

    environment = object.__new__(FlowGamesEnvironment)
    environment.name = "env"
    environment.state = state
    environment.state_lock = threading.Lock()
    environment._shutdown_requested = threading.Event()
    environment._closing = threading.Event()
    environment._rpc_calls_drained = threading.Condition()
    environment.component_startup_timeout_s = 0.025
    environment.component_ready_timeout_s = 0.025
    environment.data_collection_timeout_s = 0.025
    metric_log = MagicMock()
    environment._log = metric_log
    environment._last_on_topic_time = {}
    return environment, logger, metric_log


def _state_with_processing_component() -> FlowGamesEnvironmentState:
    """Return state containing one live component that never acknowledges."""
    return FlowGamesEnvironmentState(
        agents={},
        processes={"camera": _LiveProcess()},  # type: ignore[dict-item]
        processes_types={"camera": "camera"},
        component_status={"camera": ComponentStatus(state="processing")},
    )


def test_initial_component_wait_times_out_live_never_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live process stuck in ``starting`` cannot wedge setup forever."""
    state = _state_with_processing_component().set_component_status(
        "camera", ComponentStatus(state="starting")
    )
    environment, logger, metric_log = _bare_environment(
        monkeypatch, state=state
    )

    with pytest.raises(
        RuntimeError,
        match=r"startup.*camera.*state='starting'.*running=True.*pid=4321",
    ):
        environment._wait_for_initial_components()

    assert (
        environment.state.component_status["camera"].state == "fatal"
    ), "A startup timeout must leave the component in fatal state"
    assert (
        logger.error.called
    ), "The terminal startup failure must reach Goggles"
    metric_log.assert_called()


def test_command_readiness_times_out_and_marks_component_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reset command with no ready reply fails with process context."""
    environment, logger, _ = _bare_environment(
        monkeypatch, state=_state_with_processing_component()
    )

    with pytest.raises(
        RuntimeError,
        match=r"camera.*ready.*state='processing'.*running=True.*pid=4321",
    ):
        environment._wait_for_component_ready("camera")

    assert (
        environment.state.component_status["camera"].state == "fatal"
    ), "A missing command acknowledgement must mark the component fatal"
    assert logger.error.called, "The readiness expiry must be logged"


def test_data_collection_missing_input_times_out_and_unregisters_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent data topic fails the reset step and removes its callback."""
    environment, logger, _ = _bare_environment(
        monkeypatch, state=FlowGamesEnvironmentState(agents={})
    )
    environment.state = FlowGamesEnvironmentState(
        agents={},
        processes={"sensor": _LiveProcess()},  # type: ignore[dict-item]
        processes_types={"sensor": "torque"},
        component_status={"sensor": ComponentStatus(state="ready")},
    )
    environment.network_config = cast(
        Any,
        SimpleNamespace(
            connections={
                "sensor": {
                    "torque": [SimpleNamespace(actor="env")],
                }
            }
        ),
    )
    environment._last_on_topic_time = {"torque": None}
    environment._data_collection_callbacks = {}
    cmd = FlowGamesCmd(
        command="data_collection",
        data={"topic": "torque", "fn": lambda state, _msg: (state, {})},
    )

    with pytest.raises(
        RuntimeError,
        match=(
            r"data collection.*torque.*reset step 4.*last_message=never.*"
            r"producers=sensor\(running=True, pid=4321, state='ready'"
        ),
    ):
        environment._execute_data_collection(cmd, step_idx=4)

    assert (
        "torque" not in environment._data_collection_callbacks
    ), "The timed-out temporary callback must be unregistered"
    assert logger.error.called, "The missing input must be logged as terminal"


def test_data_collection_callback_error_reaches_waiting_reset_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callback-thread failures are retained and raised by the reset call."""
    environment, _, _ = _bare_environment(
        monkeypatch, state=FlowGamesEnvironmentState(agents={})
    )
    environment._data_collection_callbacks = {}
    cmd = FlowGamesCmd(
        command="data_collection",
        data={
            "topic": "torque",
            "fn": lambda _state, _msg: (_ for _ in ()).throw(
                ValueError("bad sample")
            ),
        },
    )

    original_sleep = env_module.time.sleep
    delivered = False

    def deliver_once(duration: float) -> None:
        nonlocal delivered
        if not delivered:
            delivered = True
            environment._data_collection_callbacks["torque"](1.0)
        original_sleep(duration)

    monkeypatch.setattr(env_module.time, "sleep", deliver_once)

    with pytest.raises(RuntimeError, match=r"reset step 2.*bad sample"):
        environment._execute_data_collection(cmd, step_idx=2)

    assert (
        "torque" not in environment._data_collection_callbacks
    ), "A failed temporary callback must be unregistered"
