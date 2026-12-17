"""Tests for ActuationController state machine and retry logic.

Verifies that the controller forwards commands to the underlying actuator,
retries on failure up to max_attempts, stops cleanly, ignores commands
after stopping, and -- on the command path -- validates the payload,
normalizes any command representation, and restores the configured
actuation mode after a temporary switch.
"""

from collections.abc import Generator
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from tinyros import TinyNetworkConfig

import flowgames.logging as fg_logging
from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.controller import VALID_CMDS, ActuationController
from flowgames.actuation.ideal import ActuatorSim
from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import start_episode_logging


@pytest.fixture
def actuator_config() -> ActuatorConfig:
    """Minimal valid actuator config compatible with the simulated actuator."""
    return ActuatorConfig(
        name="flowgames.actuation.sim",
        actuator_model="MyActuator",
        actuation_mode="speed",
        max_attempts=3,
    )


@pytest.fixture
def controller(
    actuator_config: ActuatorConfig,
    monkeypatch: pytest.MonkeyPatch,
    empty_network_config: TinyNetworkConfig,
) -> Generator[ActuationController, None, None]:
    """Controller with ActuatorSim injected and ComponentNode init bypassed."""

    def fake_componentnode_init(self, **kwargs) -> None:
        self.name = kwargs.get("name", actuator_config.name)
        self.info_topic = kwargs.get("info_topic", actuator_config.info_topic)

    monkeypatch.setattr(
        "flowgames.component.ComponentNode.__init__",
        fake_componentnode_init,
    )

    # Ensure both the episodic and the summary log_value calls in the
    # controller have a start time set, on a fresh state so the mutation
    # cannot leak into other tests; the previously installed global state
    # is restored on teardown.
    saved_logging_state = fg_logging.logging_state
    fg_logging.logging_state = fg_logging.LoggingState()
    fg_logging.logging_state.summary_start_time = 0.0
    start_episode_logging(episode_start_time=0.0)

    sim_actuator = ActuatorSim(actuator_config)

    monkeypatch.setattr(
        "flowgames.actuation.controller.get_actuator",
        lambda actuator_config: sim_actuator,
    )

    controller = ActuationController(
        actuator_config=actuator_config,
        network_config=empty_network_config,
    )
    controller.publish = MagicMock()  # type: ignore[attr-defined]
    yield controller
    fg_logging.logging_state = saved_logging_state


def test_on_actuation_command_skips_feedback(
    controller: ActuationController,
) -> None:
    """Apply the command without reading or returning feedback."""
    command = {0: 0.1, 1: 0.0, 2: -0.1}

    read_feedback = MagicMock(wraps=controller.actuator.get_feedback)
    controller.actuator.get_feedback = read_feedback  # type: ignore[method-assign]

    result = controller.on_actuation_command(command)

    assert result is None, "The action callback should return no payload."
    read_feedback.assert_not_called()
    assert np.allclose(
        controller.actuator.get_feedback(), [0.1, 0.0, -0.1]
    ), "Actuator feedback should mirror commanded values."


def test_on_actuation_command_accepts_ndarray(
    controller: ActuationController,
) -> None:
    """Positional ndarray commands are normalized to dicts internally."""
    controller.on_actuation_command(np.array([0.2, -0.2]))
    feedback = controller.actuator.get_feedback()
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

    controller.on_actuation_command(command)
    feedback = controller.actuator.get_feedback()

    assert (
        calls["n"] == 2
    ), f"Expected exactly 2 apply attempts, got {calls['n']}"
    assert np.allclose(
        feedback, [0.1, 0.0, -0.1]
    ), "Feedback should reflect the eventually-successful command."


def test_on_actuation_command_gives_up_after_max_attempts(
    controller: ActuationController,
) -> None:
    """Controller stops retrying after max_attempts consecutive failures.

    It then reports fatal, so the environment ends the run: a propeller
    that never reaches its speed stops the run instead of running on.
    """
    command = {0: 0.1, 1: 0.0, 2: -0.1}

    mock_apply = MagicMock(side_effect=TimeoutError("speed not reached"))
    controller.actuator._apply_command = mock_apply  # type: ignore[assignment]
    controller.publish = MagicMock()  # type: ignore[attr-defined]
    controller.fatal = MagicMock()  # type: ignore[method-assign]

    controller.on_actuation_command(command)

    assert mock_apply.call_count == controller.actuator.config.max_attempts, (
        f"Expected {controller.actuator.config.max_attempts} attempts, got"
        f" {mock_apply.call_count}"
    )
    controller.fatal.assert_called_once()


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

    result = controller.on_actuation_command({0: 0.2, 1: 0.2, 2: 0.2})

    assert result is None, "A stopped controller should return no payload."
    assert np.allclose(
        controller.actuator.get_feedback(), 0.0
    ), "Feedback should stay zero while stopping."


# --------------------------------------------------------------------- #
# _to_actuation_command
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param({0: 0.1, 1: -0.2}, {0: 0.1, 1: -0.2}, id="int-keys"),
        pytest.param({"0": 0.1, "1": -0.2}, {0: 0.1, 1: -0.2}, id="str-keys"),
        pytest.param({"7": 1}, {7: 1.0}, id="int-value-widened-to-float"),
        pytest.param([0.1, -0.2], {0: 0.1, 1: -0.2}, id="list-positional"),
        pytest.param(
            np.array([[0.1], [-0.2]]), {0: 0.1, 1: -0.2}, id="ndarray-ravelled"
        ),
        pytest.param({}, {}, id="empty-dict"),
    ],
)
def test_to_actuation_command_normalizes_every_representation(
    raw: object, expected: dict[int, float]
) -> None:
    """Commands arrive dict- or array-shaped and normalize to motor -> float.

    Agents send decimal-string keys through the RPC payload while the
    actuator layer keys on ints, so the conversion is what keeps a
    string-keyed command from addressing no motor at all.
    """
    command = ActuationController._to_actuation_command(raw)  # type: ignore[arg-type]

    assert command == pytest.approx(
        expected
    ), f"Every representation must normalize to the same command, got {command}"
    assert all(
        isinstance(motor_id, int) for motor_id in command
    ), f"Motor ids must be ints, got {[type(k) for k in command]}"
    assert all(
        isinstance(v, float) for v in command.values()
    ), f"A normalized command holds plain floats, got {command}"


@pytest.mark.parametrize(
    "key", [pytest.param("motor_1", id="name"), pytest.param(None, id="none")]
)
def test_to_actuation_command_rejects_a_non_integer_motor_id(
    key: object,
) -> None:
    """A key that is not an integer or decimal string names no motor."""
    with pytest.raises(ValueError, match="motor id must be an integer"):
        ActuationController._to_actuation_command({key: 0.1})  # type: ignore[dict-item]


# --------------------------------------------------------------------- #
# _on_cmd
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "data",
    [
        pytest.param(
            {"actuation_mode": "speed", "wait": False}, id="missing-values"
        ),
        pytest.param({"values": {0: 0.1}, "wait": False}, id="missing-mode"),
        pytest.param(
            {"values": {0: 0.1}, "actuation_mode": "speed"}, id="missing-wait"
        ),
        pytest.param({}, id="missing-everything"),
    ],
)
def test_on_cmd_set_actuators_requires_its_full_payload(
    controller: ActuationController, data: dict
) -> None:
    """An incomplete payload is rejected instead of partially applied.

    Each field decides a different part of the command, so defaulting any
    of them would silently drive the motor differently from what the
    caller asked for.
    """
    with pytest.raises(ValueError, match="requires 'values'"):
        controller._on_cmd(FlowGamesCmd(command="set_actuators", data=data))


def test_on_cmd_set_actuators_applies_and_reports_ready(
    controller: ActuationController,
) -> None:
    """A complete payload reaches the actuator and the node reports ready."""
    controller._on_cmd(
        FlowGamesCmd(
            command="set_actuators",
            data={
                "values": {"0": 0.3, "1": -0.3},
                "actuation_mode": "speed",
                "wait": False,
            },
        )
    )

    assert np.allclose(controller.actuator.get_feedback(), [0.3, -0.3]), (
        "The payload must reach the actuator, got"
        f" {controller.actuator.get_feedback()}"
    )
    published = [
        call.args[1]["state"]
        for call in cast(MagicMock, controller.publish).mock_calls
    ]
    assert (
        "ready" in published
    ), f"Expected a ready report, published {published}"


def test_on_cmd_keeps_the_configured_mode_when_it_already_matches(
    controller: ActuationController,
) -> None:
    """A command in the default mode does not touch the actuator's mode."""
    set_mode = MagicMock()
    controller.actuator.set_mode = set_mode  # type: ignore[method-assign]

    controller._on_cmd(
        FlowGamesCmd(
            command="set_actuators",
            data={
                "values": {0: 0.1},
                "actuation_mode": controller.config.actuation_mode,
                "wait": False,
            },
        )
    )

    assert (
        set_mode.mock_calls == []
    ), "Switching to the mode already configured is pointless bus traffic"


def test_on_cmd_restores_the_default_mode_after_a_temporary_switch(
    controller: ActuationController,
) -> None:
    """A command in another mode switches out and back, in that order."""
    modes: list[str] = []
    controller.actuator.set_mode = modes.append  # type: ignore[method-assign]

    controller._on_cmd(
        FlowGamesCmd(
            command="set_actuators",
            data={
                "values": {0: 0.1},
                "actuation_mode": "current",
                "wait": False,
            },
        )
    )

    assert modes == ["current", controller.config.actuation_mode], (
        "The temporary mode must be entered before the command and the "
        f"default restored after it, got {modes}"
    )


def test_on_cmd_restores_the_default_mode_even_when_the_command_raises(
    controller: ActuationController,
) -> None:
    """The restore is a safety property, so it survives a failing command.

    Without the ``finally`` the motor would stay in the temporary mode
    for every subsequent command.
    """
    modes: list[str] = []
    controller.actuator.set_mode = modes.append  # type: ignore[method-assign]
    command = MagicMock(side_effect=RuntimeError("bus went away"))
    controller.on_actuation_command = command  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="bus went away"):
        controller._on_cmd(
            FlowGamesCmd(
                command="set_actuators",
                data={
                    "values": {0: 0.1},
                    "actuation_mode": "current",
                    "wait": False,
                },
            )
        )

    assert modes == [
        "current",
        controller.config.actuation_mode,
    ], f"The default mode must be restored on the failing path too, got {modes}"


def test_on_cmd_rejects_an_unknown_command_and_lists_the_valid_ones(
    controller: ActuationController,
) -> None:
    """An unrecognized command names what would have been accepted."""
    with pytest.raises(ValueError, match="Received invalid command") as excinfo:
        controller._on_cmd(FlowGamesCmd(command="spin_faster"))

    message = str(excinfo.value)
    for command in BASE_VALID_CMDS + VALID_CMDS:
        assert (
            command in message
        ), f"The error must list the valid command {command!r}, got: {message}"


def test_on_cmd_is_ignored_while_stopping(
    controller: ActuationController,
) -> None:
    """Commands arriving after stop() never reach the actuator.

    stop() is terminal and may already have released the hardware, so a
    late command must be dropped rather than raise or re-drive the motor.
    """
    controller.stop()
    apply_command = MagicMock()
    controller.actuator._apply_command = apply_command  # type: ignore[method-assign]

    controller._on_cmd(FlowGamesCmd(command="spin_faster"))

    assert apply_command.mock_calls == [], (
        "A command arriving after stop() must not reach the actuator, got"
        f" {apply_command.mock_calls}"
    )
