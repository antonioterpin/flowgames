"""Compose quieting components and actors through the FlowGames environment."""

import socket
from contextlib import ExitStack
from dataclasses import asdict
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.environment.assemble import (
    AgentSpec,
    ComponentSpec,
    build_agents_config,
    build_env_config,
    build_network,
    build_process_configs,
    force_kill_spawned,
    zero_reward,
)
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.types import FlowGamesCmd

from .actor import launch_actor
from .components import (
    ACTION,
    OBSERVATIONS,
    SCENE,
    launch_camera,
    launch_channel,
)
from .config import Study


def build_configs(study: Study, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Wire a water channel, simulated camera and actor into one environment."""
    return build_simulation_configs(
        asdict(study),
        jobs,
        intervals=study.task.intervals,
        bounds=study.controller.limits(getattr(study.task, "command_count", 2)),
    )


def build_simulation_configs(
    study: dict[str, Any],
    jobs: list[dict[str, Any]],
    *,
    intervals: int,
    bounds: tuple[float, ...],
) -> dict[str, Any]:
    """Wire an action-paced plant, particle camera, and feedback actor."""
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(4)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        env_port, channel_port, camera_port, rpc_port = (
            sock.getsockname()[1] for sock in sockets
        )
    components = [
        ComponentSpec(
            name="quieting_channel",
            type="water channel",
            launch_fn_name="channel",
            port=channel_port,
            config={
                "seeds": [job["seed"] for job in jobs],
                "parameters": {
                    "task": study["task"],
                    "seed": jobs[0]["seed"],
                    "image_size": study["camera"]["size"],
                    "particle_count": round(
                        study["camera"]["density"]
                        * study["camera"]["size"] ** 2
                    ),
                    "bounds": bounds,
                    "action_topic": ACTION,
                    "scene_topic": SCENE,
                },
            },
            data_topics={"scene": SCENE},
            action_topic=ACTION,
            action_cb="on_force",
        ),
        ComponentSpec(
            name="quieting_camera",
            type="vision",
            launch_fn_name="camera",
            port=camera_port,
            config={"camera": study["camera"]},
            data_topics=OBSERVATIONS,
            observe_topics=list(OBSERVATIONS.values()),
        ),
    ]
    agents = [
        AgentSpec(
            agent_id="quieting_actor",
            config={"study": study, "jobs": jobs},
            obs_spec=[
                {"topic": topic, "include_age": False}
                for topic in OBSERVATIONS.values()
            ],
            launch_fn_name="actor",
        )
    ]
    network = build_network(components, "quieting_environment", env_port)
    network["connections"]["quieting_channel"][SCENE] = [
        {"actor": "quieting_camera", "cb_name": "on_scene"}
    ]
    return {
        "config": build_env_config(
            components,
            "quieting_environment",
            experiment="quieting",
            training_run_name="quieting",
            use_wandb=False,
            max_episodes=len(jobs),
            max_steps_per_episode=intervals + 1,
            reset_spec=[[("quieting_channel", FlowGamesCmd(command="reset"))]],
        ),
        "agents_config": build_agents_config(
            agents, rpc_port=rpc_port, server_name="quieting_agent_rpc"
        ),
        "network_config": TinyNetworkConfig.load_from_config(network),
        "process_configs": build_process_configs(
            components, agents, default_agent_launch_fn="actor"
        ),
        "launcher_fns": {
            "channel": launch_channel,
            "camera": launch_camera,
            "actor": launch_actor,
        },
        "reward_fns": {"zero_reward": zero_reward},
    }


def run_jobs(study: Study, jobs: list[dict[str, Any]]) -> None:
    """Run episodes with core startup, reset, action routing and teardown."""
    if not jobs:
        return
    run_environment(build_configs(study, jobs))


def run_environment(configs: dict[str, Any]) -> None:
    """Run configured components through setup, episode resets, and shutdown."""
    env = FlowGamesEnvironment(**configs)
    try:
        with gg.GracefulShutdown() as shutdown:
            env.setup()
            while not env.wait_for_shutdown(timeout=0.1):
                if shutdown.stop:
                    raise KeyboardInterrupt
                failed = [
                    name
                    for name, proc in env.state.processes.items()
                    if not proc.running
                ]
                if failed and not env._shutdown_requested.is_set():
                    raise RuntimeError(
                        f"Quieting processes exited before completing: {failed}"
                    )
            for name, status in env.state.component_status.items():
                if status.state in ("fatal", "error"):
                    message = (
                        f"Quieting component {name}: {status.error_message}"
                    )
                    if "Nonfinite flow" in message:
                        raise FloatingPointError(message)
                    raise RuntimeError(message)
            if env._lifecycle_error:
                raise RuntimeError(env._lifecycle_error)
    finally:
        try:
            env.request_shutdown(wait=True)
        finally:
            force_kill_spawned(env, tag="quieting")
