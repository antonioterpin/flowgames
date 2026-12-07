"""Compose tracking components through the shared environment lifecycle."""

from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from experiments.shared.isolated_run import free_ports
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

from .components import (
    ACTION,
    OBSERVATIONS,
    SCENE,
    launch_camera,
    launch_channel,
)


def build_simulation_configs(
    study: dict[str, Any],
    jobs: list[dict[str, Any]],
    *,
    intervals: int,
    bounds: tuple[float, ...],
) -> dict[str, Any]:
    """Wire an action-paced plant, particle camera, and feedback actor."""
    env_port, channel_port, camera_port, rpc_port = free_ports(4)
    components = [
        ComponentSpec(
            name="channel_tracking_channel",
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
            name="channel_tracking_camera",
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
            agent_id="channel_tracking_actor",
            config={"study": study, "jobs": jobs},
            obs_spec=[
                {"topic": topic, "include_age": False}
                for topic in OBSERVATIONS.values()
            ],
            launch_fn_name="actor",
        )
    ]
    network = build_network(
        components, "channel_tracking_environment", env_port
    )
    network["connections"]["channel_tracking_channel"][SCENE] = [
        {"actor": "channel_tracking_camera", "cb_name": "on_scene"}
    ]
    return {
        "config": build_env_config(
            components,
            "channel_tracking_environment",
            experiment="channel_tracking",
            training_run_name="channel_tracking",
            use_wandb=False,
            max_episodes=len(jobs),
            max_steps_per_episode=intervals + 1,
            reset_spec=[
                [("channel_tracking_channel", FlowGamesCmd(command="reset"))]
            ],
        ),
        "agents_config": build_agents_config(
            agents, rpc_port=rpc_port, server_name="channel_tracking_agent_rpc"
        ),
        "network_config": TinyNetworkConfig.load_from_config(network),
        "process_configs": build_process_configs(
            components, agents, default_agent_launch_fn="actor"
        ),
        "launcher_fns": {
            "channel": launch_channel,
            "camera": launch_camera,
        },
        "reward_fns": {"zero_reward": zero_reward},
    }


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
                        f"Tracking processes exited before completing: {failed}"
                    )
            for name, status in env.state.component_status.items():
                if status.state in ("fatal", "error"):
                    message = (
                        f"Tracking component {name}: {status.error_message}"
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
            force_kill_spawned(env, tag="channel_tracking")
