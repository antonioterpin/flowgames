"""Tests for the dashboard's actuator-driving agent.

The agent mirrors the demos' sine agents on the env's action RPC plane; its
waveform parameters live in a command table the web app writes over the
agent's own RPC server (``set_command`` / ``zero_all``), normalized units
end to end, clamped per motor to the safety/UI cap.
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.dashboard import agent as agent_mod
from flowgames.dashboard.agent import (
    MotorSine,
    _CommandTable,
    launch_dashboard_agent,
)

# ---- the command table ------------------------------------------------------


def test_set_command_replaces_one_motor_only() -> None:
    """A push replaces the addressed motor and leaves the others alone."""
    table = _CommandTable([1, 2])
    assert table.set_command(
        {"motor_id": 1, "bias": 0.2, "amplitude": 0.1, "freq_hz": 2.0}
    ), "a push for a known motor must be accepted"
    sines = table.snapshot()
    assert sines[1] == MotorSine(
        bias=0.2, amplitude=0.1, freq_hz=2.0
    ), "the push must replace the addressed motor"
    assert sines[2] == MotorSine(), "the other motor stays untouched"


def test_set_command_rejects_unknown_motors() -> None:
    """A push for a motor the actuator does not drive is refused."""
    table = _CommandTable([1])
    assert not table.set_command(
        {"motor_id": 9, "bias": 0.5}
    ), "an unknown motor must be refused"
    assert (
        table.snapshot()[1] == MotorSine()
    ), "a refused push must change nothing"


def test_set_command_floors_amplitude_and_frequency_at_zero() -> None:
    """Negative amplitude/frequency have no meaning; they clamp to zero."""
    table = _CommandTable([1])
    table.set_command(
        {"motor_id": 1, "bias": -0.5, "amplitude": -1.0, "freq_hz": -2.0}
    )
    assert table.snapshot()[1] == MotorSine(
        bias=-0.5
    ), "negative amplitude/frequency floor at zero"


def test_zero_all_zeroes_every_motor() -> None:
    """The stop button path: every motor's parameters reset at once."""
    table = _CommandTable([1, 2])
    table.set_command({"motor_id": 1, "bias": 0.4})
    table.set_command({"motor_id": 2, "bias": -0.4})
    assert table.zero_all(), "zero_all must be accepted"
    assert all(
        s == MotorSine() for s in table.snapshot().values()
    ), "every motor must be zeroed"


def test_sample_clamps_to_the_cap() -> None:
    """The instantaneous value clips to the cap, never silently rescales."""
    sine = MotorSine(bias=0.8, amplitude=0.5, freq_hz=0.0)
    assert (
        sine.sample(elapsed_s=0.0, cap=0.25) == 0.25
    ), "a bias beyond the cap clamps to it"
    assert (
        MotorSine(bias=-0.9).sample(0.0, cap=0.25) == -0.25
    ), "the clamp is symmetric"


def test_sample_is_the_configured_sinusoid() -> None:
    """Bias + amplitude*sin(2*pi*f*t), sampled at the loop's elapsed time."""
    sine = MotorSine(bias=0.1, amplitude=0.2, freq_hz=0.5)
    t = 0.5  # sin(2*pi*0.5*0.5) = sin(pi/2) = 1
    assert sine.sample(t, cap=1.0) == pytest.approx(
        0.1 + 0.2 * math.sin(math.pi * 0.5 * 2 * t)
    ), "the sample follows the configured sinusoid"


# ---- the agent loop ---------------------------------------------------------


class _Future:
    """A resolved portal future."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


class _FakeClient:
    """Scripted env RPC client: feedbacks per get_obs, recorded actions."""

    def __init__(self, feedbacks: list[dict[str, Any]]) -> None:
        self._feedbacks = list(feedbacks)
        self.actions: list[dict[str, Any]] = []

    def get_obs(self, _agent_id: str) -> _Future:
        return _Future(
            self._feedbacks.pop(0) if self._feedbacks else {"run_done": True}
        )

    def perform_action(self, action: dict[str, Any]) -> _Future:
        self.actions.append(action)
        return _Future(True)


class _FakeServer:
    """Records the bound command handlers instead of serving them."""

    def __init__(self, **_kwargs: Any) -> None:
        self.bound: dict[str, Any] = {}
        self.closed = False

    def bind(self, name: str, fn: Any) -> None:
        self.bound[name] = fn

    def start(self, block: bool) -> None:
        assert not block, "the agent's loop needs the main thread"

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Swap the agent's portal for scripted fakes; return them for asserts."""
    created: dict[str, Any] = {}

    class _Portal:
        @staticmethod
        def Server(  # noqa: N802 - mirrors portal.Server
            **kwargs: Any,
        ) -> _FakeServer:
            created["server"] = _FakeServer(**kwargs)
            return created["server"]

        @staticmethod
        def Client(  # noqa: N802 - mirrors portal.Client
            *_args: Any, **_kwargs: Any
        ) -> _FakeClient:
            return created["client"]

    monkeypatch.setattr(agent_mod, "portal", _Portal)
    return created


def _agent_config(**extra: Any) -> dict[str, Any]:
    config = {
        "agent_id": "myactuator_agent",
        "action_topic": "/myactuator/action",
        "motor_ids": [1, 19],
        "command_hz": 0.0,  # unpaced: the scripted run finishes immediately
        "status_hz": 0.0,  # lifecycle check every scripted iteration
        "command_port": 2431,
        "caps": {"1": 1.0, "19": 0.25},
    }
    config.update(extra)
    return config


def _agents_config() -> AgentsConfig:
    """A minimal real AgentsConfig carrying the env RPC port."""
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=2422,
        env_agent_server_name="flowgames_dashboard",
    )


# The network config is unused by the agent; the tests pass a typed None.
_NO_NETWORK = cast(TinyNetworkConfig, None)


def test_agent_publishes_the_table_and_exits_on_run_done(
    fake_portal: dict[str, Any],
) -> None:
    """One action per ready poll, all motors, clamped, then a clean exit."""
    client = _FakeClient(
        [
            {"ready": False},  # startup: wait it out
            {"ready": True},
            {"run_done": True},
        ]
    )
    fake_portal["client"] = client

    exit_code = launch_dashboard_agent(
        _agent_config(), _agents_config(), _NO_NETWORK
    )

    assert exit_code == 0, "a run_done poll must exit cleanly"
    assert len(client.actions) == 1, "one ready poll -> one action"
    action = client.actions[0]
    assert (
        action["agent_id"] == "myactuator_agent"
    ), "the action must carry the agent id"
    assert action["actions"]["/myactuator/action"] == {
        "1": 0.0,
        "19": 0.0,
    }, "with no commands pushed every motor idles at zero"
    assert fake_portal["server"].closed, "the command server must be released"


def test_pushed_commands_shape_the_published_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A set_command push lands in the next action, clamped to the cap."""
    client = _FakeClient([{"ready": True}, {"run_done": True}])

    class _PushingServer(_FakeServer):
        def start(self, block: bool) -> None:
            super().start(block)
            # The dashboard pushes as soon as the server is up: a constant
            # bias on motor 1, and one beyond motor 19's 0.25 cap.
            assert self.bound["set_command"](
                {"motor_id": 1, "bias": 0.5, "amplitude": 0.0, "freq_hz": 0.0}
            ), "a push for motor 1 must be accepted"
            assert self.bound["set_command"](
                {"motor_id": 19, "bias": 0.9, "amplitude": 0.0, "freq_hz": 0.0}
            ), "a push for motor 19 must be accepted"

    class _Portal:
        @staticmethod
        def Server(  # noqa: N802 - mirrors portal.Server
            **kwargs: object,
        ) -> _PushingServer:
            return _PushingServer(**kwargs)

        @staticmethod
        def Client(  # noqa: N802 - mirrors portal.Client
            *_args: object, **_kwargs: object
        ) -> _FakeClient:
            return client

    monkeypatch.setattr(agent_mod, "portal", _Portal)

    exit_code = launch_dashboard_agent(
        _agent_config(), _agents_config(), _NO_NETWORK
    )

    assert exit_code == 0, "a run_done poll must exit cleanly"
    action = client.actions[0]["actions"]["/myactuator/action"]
    assert action["1"] == pytest.approx(
        0.5
    ), "the in-cap command passes through"
    assert action["19"] == pytest.approx(
        0.25
    ), "an out-of-cap command clamps, never silently commands full scale"


def test_agent_raises_on_none_feedback(fake_portal: dict[str, Any]) -> None:
    """A None feedback is an env-contract violation, not a silent retry."""
    fake_portal["client"] = _FakeClient([None])  # type: ignore[list-item]
    with pytest.raises(RuntimeError, match="None feedback"):
        launch_dashboard_agent(_agent_config(), _agents_config(), _NO_NETWORK)
    assert fake_portal[
        "server"
    ].closed, "the command server must be released even on a contract failure"
