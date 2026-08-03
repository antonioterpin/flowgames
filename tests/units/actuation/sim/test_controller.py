"""Tests for ActuationController state machine and retry logic.

Verifies that the controller forwards commands to the underlying actuator,
retries on failure up to max_attempts, stops cleanly, and ignores commands
after stopping.
"""

from collections.abc import Generator
from unittest.mock import MagicMock

import numpy as np
import pytest
from tinyros import TinyNetworkConfig

import flowgames.logging as fg_logging
from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.controller import ActuationController
from flowgames.actuation.sim.ideal import ActuatorSim
from flowgames.logging import start_episode_logging


@pytest.fixture()
def actuator_config() -> ActuatorConfig:
    """Minimal valid actuator config compatible with the simulated actuator."""
    return ActuatorConfig(
        name="flowgames.actuation.sim",
        actuator_model="MyActuator",
        actuation_mode="speed",
        max_attempts=3,
    )


@pytest.fixture()
def tiny_network_config() -> TinyNetworkConfig:
    """Empty TinyNetworkConfig since the node-init path is bypassed."""
    return TinyNetworkConfig(nodes={}, connections={})


@pytest.fixture()
def controller(
    actuator_config: ActuatorConfig,
    monkeypatch: pytest.MonkeyPatch,
    tiny_network_config: TinyNetworkConfig,
) -> Generator[ActuationController, None, None]:
    """Controller with ActuatorSim injected and ComponentNode init bypassed."""

    def fake_componentnode_init(self, **kwargs) -> None:
        self.name = kwargs.get("name", actuator_config.name)
        self.info_topic = kwargs.get("info_topic", actuator_config.info_topic)

    monkeypatch.setattr(
        "flowgames.component.ComponentNode.__init__",
        fake_componentnode_init,
    )

    # Ensure episodic log_value calls in the controller have a start time set,
    # on a fresh state so the mutation cannot leak into other tests; the
    # previously installed global state is restored on teardown.
    saved_logging_state = fg_logging.logging_state
    fg_logging.logging_state = fg_logging.LoggingState()
    start_episode_logging(episode_start_time=0.0)

    sim_actuator = ActuatorSim(actuator_config)

    monkeypatch.setattr(
        "flowgames.actuation.controller.get_actuator",
        lambda actuator_config: sim_actuator,
    )

    controller = ActuationController(
        actuator_config=actuator_config,
        network_config=tiny_network_config,
    )
    controller.publish = MagicMock()  # type: ignore[attr-defined]
    yield controller
    fg_logging.logging_state = saved_logging_state


def test_on_actuation_command_sets_feedback(
    controller: ActuationController,
) -> None:
    """Valid dict command is applied and feedback mirrors it."""
    command = {0: 0.1, 1: 0.0, 2: -0.1}

    feedback = controller.on_actuation_command(command)

    assert np.allclose(
        feedback, [0.1, 0.0, -0.1]
    ), f"Expected feedback [0.1, 0.0, -0.1], got {feedback.tolist()}"
    assert np.allclose(
        controller.actuator.get_feedback(), [0.1, 0.0, -0.1]
    ), "Actuator feedback should mirror commanded values."


def test_on_actuation_command_accepts_ndarray(
    controller: ActuationController,
) -> None:
    """Positional ndarray commands are normalized to dicts internally."""
    feedback = controller.on_actuation_command(np.array([0.2, -0.2]))
    assert np.allclose(
        feedback, [0.2, -0.2]
    ), f"Expected [0.2, -0.2], got {feedback.tolist()}"


def test_on_actuation_command_retries_once_on_failure(
    controller: ActuationController,
) -> None:
    """Controller retries after the first failure and succeeds on attempt 2."""
    command = {0: 0.1, 1: 0.0, 2: -0.1}

    original_apply_command = controller.actuator._apply_command
    calls: dict[str, int] = {"n": 0}

    def flaky_apply(cmd: dict, wait: bool = False) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Simulated first-attempt failure")
        original_apply_command(cmd, wait=wait)

    controller.actuator._apply_command = flaky_apply  # type: ignore[assignment]

    feedback = controller.on_actuation_command(command)

    assert (
        calls["n"] == 2
    ), f"Expected exactly 2 apply attempts, got {calls['n']}"
    assert np.allclose(
        feedback, [0.1, 0.0, -0.1]
    ), "Feedback should reflect the eventually-successful command."


def test_on_actuation_command_gives_up_after_max_attempts(
    controller: ActuationController,
) -> None:
    """Controller stops retrying after max_attempts consecutive failures."""
    command = {0: 0.1, 1: 0.0, 2: -0.1}

    mock_apply = MagicMock(side_effect=RuntimeError("Always failing"))
    controller.actuator._apply_command = mock_apply  # type: ignore[assignment]
    controller.publish = MagicMock()  # type: ignore[attr-defined]

    controller.on_actuation_command(command)

    assert (
        mock_apply.call_count == controller.actuator.config.max_attempts
    ), f"Expected {controller.actuator.config.max_attempts} attempts, got {mock_apply.call_count}"


def test_on_stop_marks_stopping_and_zeros_feedback(
    controller: ActuationController,
) -> None:
    """stop() sets is_stopping and leaves the actuator at zero speed."""
    controller.on_actuation_command({0: 0.2, 1: -0.1, 2: 0.1})

    controller.stop()

    assert controller.is_stopping is True, "is_stopping flag should be set."
    assert np.allclose(
        controller.actuator.get_feedback(), 0.0
    ), "Feedback should be zeroed after stop()."


def test_actuation_command_ignored_when_stopping(
    controller: ActuationController,
) -> None:
    """Commands received after stop() are ignored and feedback stays zero."""
    controller.stop()

    feedback = controller.on_actuation_command({0: 0.2, 1: 0.2, 2: 0.2})

    assert np.allclose(
        feedback, 0.0
    ), f"Expected zero feedback while stopping, got {feedback.tolist()}"
