"""Tests for the sine agent launcher against a scripted agent server.

The fake portal server plays a fixed sequence of ``get_obs`` feedbacks
and records every ``perform_action`` payload, so the tests pin down when
the agent steps (clock-gated vs wall-clock) and what it publishes.
"""

from __future__ import annotations

import math
import socket
import threading
from typing import Any

import portal
import pytest

from experiments.shared.agents.sine import (
    MAX_TICK_WAIT_S,
    MIN_TICK_WAIT_S,
    launch_sine_agent,
    tick_wait_for,
)
from flowgames.agents.types import AgentsConfig

_CLOCK = "env.clock"
_ACTION_TOPIC = "motors.commanded_speed"
_JOIN_TIMEOUT_S = 10.0


def _free_port() -> int:
    """Reserve an ephemeral local TCP port long enough to learn its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _feedback(
    *,
    ready: bool = True,
    complete: bool = False,
    observation: dict[str, float] | None = None,
    episode_done: bool = False,
    run_done: bool = False,
) -> dict[str, Any]:
    """A get_obs feedback dict with the fields the agent reads."""
    return {
        "ready": ready,
        "complete": complete,
        "observation": observation,
        "reward": None,
        "episode_done": episode_done,
        "run_done": run_done,
    }


_RUN_DONE = _feedback(ready=False, run_done=True)


class _ScriptedAgentServer:
    """Serves a fixed get_obs sequence and records performed actions."""

    def __init__(self, feedbacks: list[dict[str, Any]]) -> None:
        self.port = _free_port()
        self._feedbacks = feedbacks
        self._next = 0
        self._lock = threading.Lock()
        self.actions: list[dict[str, Any]] = []
        self._server = portal.Server(
            name=f"scripted_env_{self.port}", port=self.port, logging=False
        )
        self._server.bind("get_obs", self._get_obs)
        self._server.bind("perform_action", self._perform_action)

    def _get_obs(self, _agent_id: str) -> dict[str, Any]:
        with self._lock:
            index = min(self._next, len(self._feedbacks) - 1)
            self._next += 1
            return self._feedbacks[index]

    def _perform_action(self, action: dict[str, Any]) -> bool:
        with self._lock:
            self.actions.append(action)
        return True

    def __enter__(self) -> _ScriptedAgentServer:
        self._server.start(block=False)
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.close(timeout=1.0)


def _run_agent(config: dict[str, Any], port: int) -> int:
    """Run launch_sine_agent against the scripted server; return its exit."""
    agents_config = AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=port,
        env_agent_server_name="scripted_env",
        agents={},
    )
    result: list[int] = []
    thread = threading.Thread(
        target=lambda: result.append(
            launch_sine_agent(config, agents_config, None)  # type: ignore[arg-type]
        ),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=_JOIN_TIMEOUT_S)
    assert not thread.is_alive(), "agent did not exit on run_done"
    assert result == [0], "agent exits with code 0"
    return result[0]


def _base_config(**overrides: Any) -> dict[str, Any]:
    """A one-motor agent config with distinctive sine parameters."""
    config: dict[str, Any] = {
        "agent_id": "team_test",
        "action_topic": _ACTION_TOPIC,
        "n_actuators": 1,
        "motor_ids": [7],
        "amp": [0.5],
        "bias": [0.25],
        "freq_hz": [0.75],
        "tick_wait_s": 0.001,
    }
    config.update(overrides)
    return config


class TestClockPacedMode:
    """clock_topic set: steps only on complete deliveries with a tick."""

    def test_steps_only_on_fresh_ticks_at_published_time(self) -> None:
        """Only complete deliveries with a fresh tick produce actions."""
        t1 = 1.0 / 3.0
        script = [
            # Episode transition: not ready.
            _feedback(ready=False, episode_done=True),
            # No tick yet: partial delivery.
            _feedback(complete=False, observation={}),
            # Tick 0: a step.
            _feedback(complete=True, observation={_CLOCK: 0.0}),
            # Between ticks: the stale clock value must not step.
            _feedback(complete=False, observation={_CLOCK: 0.0}),
            # Tick 1: a step at the published simulated time.
            _feedback(complete=True, observation={_CLOCK: t1}),
            _RUN_DONE,
        ]
        with _ScriptedAgentServer(script) as server:
            _run_agent(_base_config(clock_topic=_CLOCK), server.port)

        assert (
            len(server.actions) == 2
        ), "exactly one action per complete delivery with a fresh tick"
        values = [a["actions"][_ACTION_TOPIC]["7"] for a in server.actions]
        # u(t) = 0.25 + 0.5 * sin(2*pi*0.75*t): 0.25 at t=0, 0.75 at t=1/3.
        assert values[0] == pytest.approx(0.25), "tick 0 samples phase 0"
        assert values[1] == pytest.approx(
            0.25 + 0.5 * math.sin(2.0 * math.pi * 0.75 * t1)
        ), "tick 1 samples the sine at the published simulated time"
        assert values[1] == pytest.approx(0.75), "sin(pi/2) peak at t=1/3"

    def test_constant_command_is_bias_plus_amp_every_tick(self) -> None:
        """A freq-0 team publishes its constant on every tick."""
        script = [
            _feedback(complete=True, observation={_CLOCK: 0.0}),
            _feedback(complete=True, observation={_CLOCK: 1.0}),
            _RUN_DONE,
        ]
        config = _base_config(
            clock_topic=_CLOCK, amp=[0.1], bias=[0.9], freq_hz=[0.0]
        )
        with _ScriptedAgentServer(script) as server:
            _run_agent(config, server.port)

        values = [a["actions"][_ACTION_TOPIC]["7"] for a in server.actions]
        assert values == pytest.approx(
            [1.0, 1.0]
        ), "freq 0 publishes the constant bias + amp on every tick"

    def test_exits_cleanly_when_run_done_is_immediate(self) -> None:
        """run_done before any tick exits without publishing."""
        with _ScriptedAgentServer([_RUN_DONE]) as server:
            _run_agent(_base_config(clock_topic=_CLOCK), server.port)
        assert server.actions == [], "no actions after an immediate run_done"


class TestWallClockMode:
    """No clock_topic: the legacy free-running wall-clock behavior."""

    def test_acts_on_every_ready_poll(self) -> None:
        """Without a clock the agent acts on each ready poll."""
        script = [
            _feedback(ready=True),
            _feedback(ready=True),
            _feedback(ready=True),
            _RUN_DONE,
        ]
        with _ScriptedAgentServer(script) as server:
            _run_agent(_base_config(), server.port)

        assert (
            len(server.actions) == 3
        ), "the wall-clock mode acts on every ready poll"
        for action in server.actions:
            value = action["actions"][_ACTION_TOPIC]["7"]
            assert -0.25 <= value <= 0.75, "commands stay within bias +/- amp"


class TestParamValidation:
    """Config validation errors raised before any RPC traffic."""

    def test_motor_ids_length_mismatch(self) -> None:
        """motor_ids must match n_actuators."""
        config = _base_config(motor_ids=[1, 2])
        with pytest.raises(ValueError, match="motor_ids"):
            launch_sine_agent(config, _agents_cfg(), None)  # type: ignore[arg-type]

    def test_amplitude_bias_constraint(self) -> None:
        """abs(bias) + abs(amp) must stay within 1."""
        config = _base_config(amp=[0.8], bias=[0.5])
        with pytest.raises(ValueError, match="invalid amplitude/bias"):
            launch_sine_agent(config, _agents_cfg(), None)  # type: ignore[arg-type]

    def test_param_list_length_mismatch(self) -> None:
        """Per-actuator parameter lists must match n_actuators."""
        config = _base_config(amp=[0.1, 0.2])
        with pytest.raises(ValueError, match="'amp' list length"):
            launch_sine_agent(config, _agents_cfg(), None)  # type: ignore[arg-type]


def _agents_cfg() -> AgentsConfig:
    """An AgentsConfig whose RPC endpoint is never dialed."""
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=1,
        env_agent_server_name="unused",
        agents={},
    )


class TestCommandRate:
    """command_hz decides when to act; the clock still gates the loop."""

    def test_command_hz_decimates_actions_without_dropping_ticks(
        self,
    ) -> None:
        """The agent acts at command_hz, consuming every tick in between.

        A tick rate is the simulation's time resolution and its episode
        budget; how often a controller acts is a separate choice. Acting
        on every tick welded the two together, so raising the resolution
        also raised the control rate.
        """
        # 100 Hz clock over 0.20 s, acting at 25 Hz -> every 4th tick.
        script = [
            _feedback(complete=True, observation={_CLOCK: k / 100.0})
            for k in range(21)
        ] + [_RUN_DONE]
        with _ScriptedAgentServer(script) as server:
            _run_agent(
                _base_config(clock_topic=_CLOCK, command_hz=25.0), server.port
            )

        assert len(server.actions) == 6, (
            "25 Hz over 0.20 s of simulated time is 6 actions, got"
            f" {len(server.actions)}"
        )

    def test_without_command_hz_every_tick_acts(self) -> None:
        """The default is unchanged: one action per tick."""
        script = [
            _feedback(complete=True, observation={_CLOCK: k / 100.0})
            for k in range(5)
        ] + [_RUN_DONE]
        with _ScriptedAgentServer(script) as server:
            _run_agent(_base_config(clock_topic=_CLOCK), server.port)

        assert (
            len(server.actions) == 5
        ), f"every tick must act, got {len(server.actions)}"

    def test_a_new_episode_re_anchors_the_command_clock(self) -> None:
        """An episode restarts the clock at 0; the agent acts again.

        Without re-anchoring, every episode after the first would skip
        its opening ticks as "too soon" and the waveform would start
        late by up to one command period.
        """
        script = [
            _feedback(complete=True, observation={_CLOCK: t})
            for t in (0.0, 0.04, 0.0, 0.04)
        ] + [_RUN_DONE]
        with _ScriptedAgentServer(script) as server:
            _run_agent(
                _base_config(clock_topic=_CLOCK, command_hz=25.0), server.port
            )

        assert len(server.actions) == 4, (
            "a restarted clock must act from phase 0 again, got"
            f" {len(server.actions)}"
        )


@pytest.mark.parametrize(
    ("tick_hz", "expected"),
    [
        (0.0, MAX_TICK_WAIT_S),  # unknown -> the cap
        (30.0, MAX_TICK_WAIT_S),  # 0.1/30 is over the cap
        (100.0, 0.001),  # 10 ms tick -> 1 ms
        (10000.0, MIN_TICK_WAIT_S),  # floored: an RPC poll is not free
    ],
)
def test_tick_wait_scales_with_the_clock(
    tick_hz: float, expected: float
) -> None:
    """The poll granularity is a fraction of a tick, capped and floored.

    A fixed wait keeps a constant absolute jitter, so at a high tick rate
    it becomes a large fraction of the period -- and once two ticks fit
    between polls, one is lost to the freshness protocol.
    """
    assert tick_wait_for(tick_hz) == pytest.approx(
        expected
    ), f"a {tick_hz} Hz clock must wait {expected}s between polls"


def test_command_slots_stay_on_the_grid() -> None:
    """Actions land on the command grid, not on last-action + period.

    Anchoring each action on the previous one accumulates the float
    comparison's error: at 25 Hz over a 100 Hz clock the third slot
    boundary computes as 0.039999999999999994 < 0.04, so that action is
    dropped and every later one shifts off the grid (0, .04, .08, .13,
    .17 instead of every .04). Deriving the slot from the grid keeps the
    phase exact however the ticks round.
    """
    script = [
        _feedback(complete=True, observation={_CLOCK: k / 100.0})
        for k in range(21)
    ] + [_RUN_DONE]
    with _ScriptedAgentServer(script) as server:
        _run_agent(
            _base_config(
                clock_topic=_CLOCK, command_hz=25.0, freq_hz=[0.0], amp=[0.0]
            ),
            server.port,
        )

    assert len(server.actions) == 6, (
        "0.20 s at 25 Hz is 6 evenly spaced actions, got"
        f" {len(server.actions)}"
    )
