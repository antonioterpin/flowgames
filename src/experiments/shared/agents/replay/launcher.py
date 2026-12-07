"""Play recorded or configured actions in the experiment environment."""

from __future__ import annotations

import signal
import time
from typing import Any

import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.utils import POLLING_TIME_S

from .loader import load_trajectories
from .trajectory import ReplayTrajectory


class ReplayPolicy:
    """Sample a trajectory and encode its commands for an actuator."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Load file or inline events and validate playback settings."""
        self.names = tuple(str(name) for name in config["motor_names"])
        self.topic = str(config["action_topic"])
        self.format = str(config.get("action_format", "motor_ids"))
        self.motor_ids = list(config.get("motor_ids") or [])
        if self.format not in {"motor_ids", "vector"}:
            raise ValueError("action_format must be 'motor_ids' or 'vector'")
        if self.format == "motor_ids" and (
            len(self.names) != len(self.motor_ids)
        ):
            raise ValueError("'motor_names' length must match 'motor_ids'")
        self.on_exhausted = str(config.get("on_exhausted", "stop"))
        if self.on_exhausted not in {"hold", "stop", "loop"}:
            raise ValueError("'on_exhausted' must be one of hold, stop, loop")
        self.clock = str(config.get("clock", "elapsed"))
        if self.clock not in {"elapsed", "steps"}:
            raise ValueError("clock must be 'elapsed' or 'steps'")
        if (config.get("events") is None) == (
            config.get("trajectory_path") is None
        ):
            raise ValueError("Supply exactly one of events or trajectory_path")
        if config.get("events") is not None:
            self.trajectories = [
                ReplayTrajectory.from_events(
                    config["events"], motor_names=self.names
                )
            ]
        else:
            self.trajectories = load_trajectories(
                config["trajectory_path"],
                rate_hz=config.get("rate_hz"),
                motor_names=self.names,
            )
        self.trajectory = self.trajectories[0]
        self._episode = -1
        self._origin = 0.0

    def __call__(self, step: int, elapsed: float) -> dict[str, Any] | None:
        """Restart per episode and apply stop, hold or loop at exhaustion.

        Step 0 starts an episode: episode N plays trajectory N, starting
        again from the first after the last (a single file plays in every
        episode).
        """
        if step == 0:
            self._episode += 1
            self.trajectory = self.trajectories[
                self._episode % len(self.trajectories)
            ]
            self._origin = 0.0
        position = float(step) if self.clock == "steps" else elapsed
        t = position - self._origin
        if self.trajectory.is_exhausted(t):
            if self.on_exhausted == "stop":
                return None
            if self.on_exhausted == "loop":
                self._origin = position
                t = 0.0
        commands = self.trajectory.command_at(t)
        values = [commands[name] for name in self.names]
        return {self.topic: np.asarray(values, dtype=np.float32)}


def launch_replay_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> int:
    """Play a trajectory through the standard environment wrapper.

    Args:
        config: Trajectory source, action format and environment settings.
        agents_config: Agent/environment RPC configuration.
        network_config: Network configuration supplied by the launcher.

    Returns:
        Zero when the environment completes the run.
    """
    policy = ReplayPolicy(config)
    wrapper = config.get("env_wrapper_config") or {
        "agent_id": config["agent_id"],
        "env_node_name": config["env_node_name"],
        "action_descriptions": {
            policy.topic: {
                "type": "continuous",
                "size": len(policy.names),
                **(
                    {"action_keys": [str(mid) for mid in policy.motor_ids]}
                    if policy.format == "motor_ids"
                    else {}
                ),
            }
        },
        "obs_shapes": {},
        "obs_polling_freq": config.get("obs_polling_freq", 1 / POLLING_TIME_S),
    }
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    env = make_env(wrapper, agents_config, network_config)
    try:
        while True:
            env.reset()
            origin = time.monotonic()
            step = 0
            while True:
                elapsed = 0.0 if step == 0 else time.monotonic() - origin
                actions = policy(step, elapsed)
                if actions is None:
                    feedback = env.poll_observations(only_wait_for_ready=False)
                    if feedback.run_done:
                        return 0
                    if feedback.episode_done:
                        break
                    time.sleep(POLLING_TIME_S)
                    continue
                _, _, terminated, truncated, _ = env.step(actions)
                if terminated or truncated:
                    break
                step += 1
    except FlowGamesRunDoneError:
        return 0
    finally:
        env.close()
