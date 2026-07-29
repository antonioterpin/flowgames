"""Launcher for trajectory-replay agents in FlowGames experiments."""

from __future__ import annotations

import time
from typing import Any

import portal
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesAction
from flowgames.utils import POLLING_TIME_S, flag_to_bool

from .loader import load_trajectory

_ON_EXHAUSTED_CHOICES: frozenset[str] = frozenset({"hold", "stop", "loop"})
_ON_EXHAUSTED_DEFAULT: str = "stop"


def launch_replay_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    _: TinyNetworkConfig,
) -> int:
    """Launch a trajectory-replay agent.

    Args:
        config: Agent config dictionary.
        agents_config: AgentsConfig instance.
        _: TinyNetworkConfig (unused).

    Returns:
        Exit code (0 = clean exit).
    """
    agent_id = str(config["agent_id"])
    action_topic = str(config["action_topic"])
    trajectory_path = str(config["trajectory_path"])

    motor_names_param = config.get("motor_names")
    motor_ids_param = config.get("motor_ids")
    if motor_names_param is None or motor_ids_param is None:
        raise ValueError("'motor_names' and 'motor_ids' are required")
    motor_names = tuple(str(n) for n in motor_names_param)
    motor_ids = [int(m) for m in motor_ids_param]
    if len(motor_names) != len(motor_ids):
        raise ValueError(
            f"'motor_names' length ({len(motor_names)}) != "
            f"'motor_ids' length ({len(motor_ids)})"
        )

    rate_hz_param = config.get("rate_hz")
    rate_hz = float(rate_hz_param) if rate_hz_param is not None else None

    on_exhausted = str(config.get("on_exhausted", _ON_EXHAUSTED_DEFAULT))
    if on_exhausted not in _ON_EXHAUSTED_CHOICES:
        raise ValueError(
            f"'on_exhausted' must be one of {sorted(_ON_EXHAUSTED_CHOICES)}, "
            f"got {on_exhausted!r}"
        )

    trajectory = load_trajectory(
        trajectory_path, rate_hz=rate_hz, motor_names=motor_names
    )

    client = portal.Client(
        f"127.0.0.1:{agents_config.env_agent_rpc_port}",
        name=f"replay-agent-{agent_id}",
        logging=False,
        maxinflight=1,
    )

    # The trajectory clock is anchored to the *ready* transition, not to the
    # agent process start, and re-anchored at every not-ready -> ready edge so
    # that each episode replays from t=0 (mirroring the sine agent, which resets
    # its phase per episode). The whole run outlives any single episode: exit
    # only when ``run_done`` arrives, never on per-episode trajectory
    # exhaustion.
    t_start: float | None = None
    was_ready = False

    while True:
        # Inner polling loop: wait until ready
        while True:
            feedback = client.get_obs(agent_id).result()
            if feedback is None:
                raise RuntimeError(f"Agent '{agent_id}' received None feedback")

            run_done = flag_to_bool(feedback.get("run_done", False))
            if run_done:
                return 0

            ready = flag_to_bool(feedback.get("ready", False))
            if ready:
                break

            was_ready = False
            time.sleep(POLLING_TIME_S)

        # Re-anchor the trajectory clock at each episode start (not-ready ->
        # ready transition) so every episode replays from t=0.
        if not was_ready or t_start is None:
            t_start = time.monotonic()
            was_ready = True
        t = time.monotonic() - t_start

        if trajectory.is_exhausted(t):
            if on_exhausted == "stop":
                # The trajectory is done for this episode. Do not tear the
                # process down: more episodes may follow. Idle (emitting
                # nothing) until the episode ends; the next ready edge
                # re-anchors and ``run_done`` exits the run.
                time.sleep(POLLING_TIME_S)
                continue
            if on_exhausted == "loop":
                t_start = time.monotonic()
                t = 0.0
            # "hold" falls through--command_at clamps to the last value.

        commands = trajectory.command_at(t)
        action_value = {
            str(motor_ids[i]): commands[motor_names[i]]
            for i in range(len(motor_names))
        }

        action = FlowGamesAction(
            agent_id=agent_id, actions={action_topic: action_value}
        )
        client.perform_action(action.to_dict()).result()
