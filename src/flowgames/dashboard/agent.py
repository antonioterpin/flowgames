"""Actuator-driving agents for the dashboard.

Each agent is spawned by the environment as its own process -- exactly like
the demos' sine agents -- and drives one actuator node through the env's
action RPC at the actuator's configured rate. What the demos fix in config,
the dashboard changes live: the agent runs a small command RPC server, and
the web app pushes the operator's slider settings to it (``set_command``
replaces one motor's sinusoid parameters, ``zero_all`` zeroes every motor).
Commands stay in the environment's normalized ``[-1, 1]`` units end to end;
the web app owns the RPM <-> normalized conversion because only it knows the
UI's native-unit presentation.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import portal
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesAction
from flowgames.utils import POLLING_TIME_S, flag_to_bool


@dataclass(frozen=True)
class MotorSine:
    """One motor's live sinusoid, in normalized command units."""

    bias: float = 0.0
    amplitude: float = 0.0
    freq_hz: float = 0.0

    def sample(self, elapsed_s: float, cap: float) -> float:
        """The clamped normalized command at ``elapsed_s`` seconds.

        Args:
            elapsed_s: Time since the agent's loop started.
            cap: Normalized clamp (the safety/UI ceiling over the native
                max); the instantaneous value is clipped to ``[-cap, cap]``
                so an out-of-range slider clamps rather than commanding
                full scale.

        Returns:
            The command value to send for this motor.
        """
        value = self.bias + self.amplitude * math.sin(
            2.0 * math.pi * self.freq_hz * elapsed_s
        )
        return max(-cap, min(cap, value))


class _CommandTable:
    """Thread-safe per-motor sinusoid parameters, updated over RPC."""

    def __init__(self, motor_ids: list[int]) -> None:
        self._lock = threading.Lock()
        self._sines: dict[int, MotorSine] = {
            motor_id: MotorSine() for motor_id in motor_ids
        }

    def set_command(self, payload: dict[str, Any]) -> bool:
        """Replace one motor's sinusoid; unknown motors are rejected."""
        motor_id = int(payload["motor_id"])
        with self._lock:
            if motor_id not in self._sines:
                return False
            self._sines[motor_id] = MotorSine(
                bias=float(payload.get("bias", 0.0)),
                amplitude=max(0.0, float(payload.get("amplitude", 0.0))),
                freq_hz=max(0.0, float(payload.get("freq_hz", 0.0))),
            )
        return True

    def zero_all(self, _payload: Any = None) -> bool:
        """Emergency: zero every motor's parameters immediately."""
        with self._lock:
            for motor_id in self._sines:
                self._sines[motor_id] = MotorSine()
        return True

    def snapshot(self) -> dict[int, MotorSine]:
        """The current per-motor parameters (a consistent copy)."""
        with self._lock:
            return dict(self._sines)


def _pace(next_tick: float | None, period: float) -> float | None:
    """Wait for the next steady-rate command deadline (see the sine agent)."""
    if period <= 0.0:
        return next_tick
    now = time.perf_counter()
    if next_tick is None:
        next_tick = now
    elif now < next_tick:
        time.sleep(next_tick - now)
    return max(next_tick + period, time.perf_counter())


def launch_dashboard_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    _: TinyNetworkConfig,
) -> int:
    """Drive one actuator with per-motor sinusoids set over RPC.

    Poll ``get_obs`` until the env is ready, then check lifecycle at
    ``status_hz`` while publishing actions independently at ``command_hz``. The
    difference is where the waveform parameters come from -- a live
    ``_CommandTable`` the dashboard writes through this agent's command
    server instead of static config values.

    Args:
        config: Agent config: ``agent_id``, ``action_topic``, ``motor_ids``,
            ``command_hz``, ``status_hz``, ``command_port``, and ``caps``
            (normalized per-motor
            clamp, keyed by motor id).
        agents_config: AgentsConfig (provides the env agent RPC port).
        _: TinyNetworkConfig (unused).

    Returns:
        Exit code 0 when the environment reports the run done.

    Raises:
        RuntimeError: If the environment returns no observation feedback.
    """
    agent_id = str(config["agent_id"])
    action_topic = str(config["action_topic"])
    motor_ids = [int(m) for m in config["motor_ids"]]
    caps = {int(k): float(v) for k, v in dict(config["caps"]).items()}
    command_hz = float(config["command_hz"])
    period = 1.0 / command_hz if command_hz > 0.0 else 0.0
    status_hz = float(config.get("status_hz", 10.0))
    status_period = 1.0 / status_hz if status_hz > 0.0 else 0.0

    table = _CommandTable(motor_ids)
    server = portal.Server(
        name=f"dashboard-agent-{agent_id}",
        port=int(config["command_port"]),
        logging=False,
    )
    server.bind("set_command", table.set_command)
    server.bind("zero_all", table.zero_all)
    server.start(block=False)

    client = portal.Client(
        f"127.0.0.1:{agents_config.env_agent_rpc_port}",
        name=f"dashboard-agent-{agent_id}",
        logging=False,
        maxinflight=1,  # one in-flight request at a time
    )

    t_start: float | None = None
    next_tick: float | None = None
    next_status_at = float("-inf")
    ready = False
    try:
        while True:
            now = time.perf_counter()
            if not ready or now >= next_status_at:
                feedback = client.get_obs(agent_id).result()
                if feedback is None:
                    raise RuntimeError(
                        f"Agent {agent_id!r} received None feedback"
                    )
                if flag_to_bool(feedback.get("run_done", False)):
                    return 0
                ready = flag_to_bool(feedback.get("ready", False))
                next_status_at = now + status_period
                if not ready:
                    time.sleep(POLLING_TIME_S)
                    continue

            if t_start is None:
                t_start = time.perf_counter()
            next_tick = _pace(next_tick, period)

            elapsed = time.perf_counter() - t_start
            sines = table.snapshot()
            action_value = {
                str(motor_id): sines[motor_id].sample(
                    elapsed, caps.get(motor_id, 1.0)
                )
                for motor_id in motor_ids
            }
            action = FlowGamesAction(
                agent_id=agent_id,
                actions={action_topic: action_value},
            )
            client.perform_action(action.to_dict()).result()
    finally:
        server.close()
