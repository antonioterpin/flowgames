"""Replay configured trajectories through the shared episode lifecycle."""

from __future__ import annotations

import signal
import time
from collections.abc import Callable
from typing import Any, Protocol

import goggles as gg
import numpy as np
import portal
from tinyros import TinyNetworkConfig

from experiments.shared.episodes import (
    IncompleteEpisodeError,
    MeasurementWindow,
    run_episode,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

from .environment import ReplayEnvironment
from .loader import load_trajectory
from .trajectory import ReplayTrajectory

logger = gg.get_logger(__name__, scope="flowgames.experiments.replay")


class ReplayObserver(Protocol):
    """Experiment-owned processing of completed replay measurements."""

    def record(self, episode: int, window: MeasurementWindow) -> None:
        """Consume a completed measurement window."""
        ...

    def close(self) -> None:
        """Finalize reports from completed episodes."""
        ...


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
            self.trajectory = ReplayTrajectory.from_events(
                config["events"], motor_names=self.names
            )
        else:
            self.trajectory = load_trajectory(
                config["trajectory_path"],
                rate_hz=config.get("rate_hz"),
                motor_names=self.names,
            )
        self._origin = 0.0

    def __call__(self, step: int, elapsed: float) -> dict[str, Any] | None:
        """Restart per episode and apply stop, hold or loop at exhaustion."""
        if step == 0:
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
        action = (
            np.asarray(values, dtype=np.float32)
            if self.format == "vector"
            else {
                str(mid): value
                for mid, value in zip(self.motor_ids, values, strict=True)
            }
        )
        return {self.topic: action}


def launch_replay_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
    *,
    observer_factory: Callable[[dict[str, Any]], ReplayObserver] | None = None,
) -> int:
    """Play a trajectory each episode, with optional measurement reporting.

    Existing replay configs use direct RPC and motor-ID actions. Experiments
    can supply a Gym wrapper, vector actions, inline events, step timing and
    an observer factory without adding another execution loop.

    Args:
        config: Playback, transport and optional measurement settings.
        agents_config: Agent/environment RPC configuration.
        network_config: Network configuration for the Gym wrapper.
        observer_factory: Experiment-specific consumer of completed windows.

    Returns:
        Zero after playback ends and connections are closed.
    """
    policy = ReplayPolicy(config)
    wrapped = "env_wrapper_config" in config
    episodes = _episode_budget(config, policy, observer_factory)
    env: Any
    if wrapped:
        # The environment handles group SIGINT and signals run completion.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        env = make_env(
            config["env_wrapper_config"], agents_config, network_config
        )
    else:
        client = portal.Client(
            f"127.0.0.1:{agents_config.env_agent_rpc_port}",
            name=f"replay-agent-{config['agent_id']}",
            logging=False,
            maxinflight=1,
        )
        env = ReplayEnvironment(client, config["agent_id"])
    observer = None
    try:
        if observer_factory is not None:
            observer = observer_factory(config)
        episode = 0
        try:
            while episodes is None or episode < episodes:
                window = run_episode(
                    env,
                    policy,
                    settle_steps=config.get("settle_steps", 0),
                    window_steps=config.get("window_steps"),
                    clock=time.monotonic,
                )
                episode += 1
                if observer is not None:
                    observer.record(episode, window)
        except FlowGamesRunDoneError:
            pass
        except (IncompleteEpisodeError, TimeoutError) as error:
            logger.warning(f"Replay stopped: {error}")
    finally:
        try:
            if wrapped or episodes is not None:
                env.finish_run()
        finally:
            try:
                env.close()
            finally:
                if observer is not None:
                    observer.close()
    return 0


def _episode_budget(
    config: dict[str, Any],
    policy: ReplayPolicy,
    observer_factory: Callable[[dict[str, Any]], ReplayObserver] | None,
) -> int | None:
    """Validate episode settings before opening a connection."""
    wrapped = "env_wrapper_config" in config
    if wrapped and policy.on_exhausted == "stop":
        raise ValueError("Gym replay requires on_exhausted='hold' or 'loop'")
    episodes = config.get("episodes")
    if episodes is not None and (
        isinstance(episodes, bool)
        or not isinstance(episodes, int)
        or episodes < 1
    ):
        raise ValueError("episodes must be a positive integer")
    if observer_factory is not None and config.get("window_steps") is None:
        raise ValueError("A replay observer requires window_steps")
    return episodes
