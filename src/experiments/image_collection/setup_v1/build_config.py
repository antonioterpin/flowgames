"""Compose existing replay, actuator, vision and environment components."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from tinyros import TinyNetworkConfig

from experiments.replay.setup_v1.build_config import RESET_SLEEP_S, resolve_spec
from experiments.replay.shared.agents.replay import launch_replay_agent
from experiments.replay.shared.agents.replay.loader import load_trajectory
from experiments.shared.composition import load_shared_config
from experiments.shared.experiment_lifecycle import wandb_enabled_from_env
from experiments.viewer_demo.shared.vision import (
    IMAGES_TOPIC,
    load_vision_config,
)
from flowgames.actuation import launch_actuator
from flowgames.environment.assemble import (
    AgentSpec,
    ComponentSpec,
    build_agents_config,
    build_env_config,
    build_network,
    build_process_configs,
    collect_ports,
    zero_reward,
)
from flowgames.environment.types import FlowGamesCmd
from flowgames.viewer.app import launch_viewer_agent
from flowgames.vision.camera_launcher import launch_camera

CLOCK_TOPIC = "environment.clock"
ACTION_TOPIC = "/myactuator/action"
FEEDBACK_TOPIC = "/myactuator/feedback"
EXPERIMENT = "image_collection"


def camera_only_config(
    overrides: dict[str, Any], image_hz: float
) -> dict[str, Any]:
    """Compose camera-only acquisition and configured image-pair logging.

    Stream controls disable flow and seeding estimation even when overrides
    enable them. Camera and laser settings come from the viewer demo's shared
    configuration, including local overlays.

    Args:
        overrides: Vision configuration edits applied before stream controls.
        image_hz: Image-pair publication and logging rate in Hz.

    Returns:
        Vision-node configuration with only the image stream active.

    Raises:
        ValueError: If the image rate is not finite and positive.
    """
    image_hz = float(image_hz)
    if not math.isfinite(image_hz) or image_hz <= 0:
        raise ValueError("recording.image_hz must be finite and positive")
    vision = load_vision_config(overrides)
    vision["sampling_hz"]["image"] = image_hz
    vision["publish"].update(image=True, flow=False, seeding_density=False)
    vision["log"].update(image=False, flow=False, seeding_density=False)
    # Full logging has a separate deadline from publication. Keep it due for
    # every selected pair despite scheduler jitter; zero disables logging.
    vision["log_full_s"] = {"image": 1e-9, "flow": None}
    vision["image_display_shape"] = None
    vision["preallocate"] = False
    # Launcher validation requires even inactive topics to be wired.
    vision.pop("flow_topic", None)
    vision.pop("seeding_density_topic", None)
    return vision


def build_configs(config: dict[str, Any], run_name: str) -> dict[str, Any]:
    """Validate the replay inputs and assemble the standard episode lifecycle.

    The replay agent follows the environment clock. Each episode stops the
    motors and waits for the replay experiment's settling interval on reset.
    The optional viewer observes images and commanded/measured motor speeds.

    Args:
        config: Resolved Hydra configuration with prepared replay settings.
        run_name: Name used by the environment and experiment logging.

    Returns:
        Network, agent, environment, process and launcher configurations for
        the shared lifecycle, plus ports to check before launching processes.

    Raises:
        ValueError: If episode counts, rates, motor limits or trajectory data
            are invalid, or the trajectory does not cover the episode.
    """
    execution = config["execution"]
    episodes = execution["n_episodes"]
    if (
        isinstance(episodes, bool)
        or not isinstance(episodes, int)
        or episodes < 1
    ):
        raise ValueError("execution.n_episodes must be a positive integer")
    duration = float(execution["duration_s"])
    command_hz = float(execution["command_hz"])
    rate = float(config["replay"]["rate_hz"])
    for name, value in (
        ("duration_s", duration),
        ("command_hz", command_hz),
        ("replay.rate_hz", rate),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    path = Path(config["replay"]["trajectory_path"]).expanduser().resolve()
    if path.suffix.lower() != ".npz":
        raise ValueError("Image collection requires an NPZ trajectory")
    spec = resolve_spec(
        motors=config["motors"],
        trajectory_path=str(path),
        rate_hz=rate,
        on_exhausted="stop",
    )
    layout = spec.layout
    if len(set(layout.motor_names)) != 4:
        raise ValueError("Motor names must be unique")
    for scale in layout.max_actuation_speed:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("max_rpm must be finite and positive")
    trajectory = load_trajectory(
        path, rate_hz=rate, motor_names=layout.motor_names
    )
    lengths = {len(array) for array in trajectory.dense.values()}
    if len(lengths) != 1 or any(
        not math.isfinite(float(value))
        for array in trajectory.dense.values()
        for value in array
    ):
        raise ValueError(
            "Trajectory arrays must have equal lengths and finite values"
        )
    if trajectory.duration() + 1e-9 < duration:
        raise ValueError(
            "Trajectory must cover duration_s (include the endpoint sample)"
        )

    motors = {**load_shared_config("myactuator"), **config.get("actuator", {})}
    motors.update(
        motor_ids=list(layout.motor_ids),
        max_actuation_speed=list(layout.max_actuation_speed),
        actuation_mode="speed",
        publish_feedback=True,
        log_feedback=True,
    )
    network = config["network"]
    components = [
        ComponentSpec(
            name="myactuator",
            type="actuator",
            launch_fn_name="launch_actuator",
            config=motors,
            port=int(network["motors_port"]),
            data_topics={"feedback": FEEDBACK_TOPIC},
            action_topic=ACTION_TOPIC,
        ),
        ComponentSpec(
            name="vision",
            type="vision",
            launch_fn_name="launch_camera",
            config=camera_only_config(
                config.get("vision", {}), config["recording"]["image_hz"]
            ),
            port=int(network["vision_port"]),
            data_topics={"images": IMAGES_TOPIC},
        ),
    ]
    agents = [
        AgentSpec(
            agent_id="replay",
            launch_fn_name="launch_replay_agent",
            config={
                "action_topic": ACTION_TOPIC,
                "trajectory_path": str(path),
                "motor_names": list(layout.motor_names),
                "motor_ids": list(layout.motor_ids),
                "rate_hz": rate,
                "on_exhausted": "stop",
            },
            obs_spec=[CLOCK_TOPIC],
        )
    ]
    launchers = {
        "launch_actuator": launch_actuator,
        "launch_camera": launch_camera,
        "launch_replay_agent": launch_replay_agent,
    }
    viewer = config.get("viewer", {})
    extra_ports = {}
    if viewer.get("enabled", False):
        viewer_config = {
            "host": "127.0.0.1",
            "port": int(viewer["port"]),
            "title": "Image collection",
            "pull_hz": 160,
            "ui_hz": 10,
            "streams": [
                {
                    "name": "Images",
                    "topic": IMAGES_TOPIC,
                    "kind": "image",
                    "node": "vision",
                    "transform": "image_pair",
                },
            ],
            "panels": [
                {
                    "name": f"Motor {mid}",
                    "unit": "RPM",
                    "series": [
                        {
                            "label": "commanded",
                            "topic": ACTION_TOPIC,
                            "kind": "feedback",
                            "node": "env",
                            "index": i,
                            "scale": scale,
                        },
                        {
                            "label": "measured",
                            "topic": FEEDBACK_TOPIC,
                            "kind": "feedback",
                            "node": "myactuator",
                            "index": i,
                        },
                    ],
                }
                for i, (mid, scale) in enumerate(
                    zip(layout.motor_ids, layout.max_actuation_speed)
                )
            ],
        }
        components[0].observe_topics = [FEEDBACK_TOPIC]
        components[1].observe_topics = [IMAGES_TOPIC]
        agents.append(
            AgentSpec(
                agent_id="viewer",
                launch_fn_name="launch_viewer_agent",
                is_async=True,
                config={"viewer_config": viewer_config},
                obs_spec=[IMAGES_TOPIC, FEEDBACK_TOPIC, ACTION_TOPIC],
            )
        )
        launchers["launch_viewer_agent"] = launch_viewer_agent
        extra_ports[int(viewer["port"])] = "viewer HTTP"

    raw_network = build_network(components, "env", int(network["env_port"]))
    agents_config = build_agents_config(
        agents,
        rpc_port=int(network["agent_rpc_port"]),
        server_name="image_collection",
    )
    env = build_env_config(
        components,
        "env",
        experiment=EXPERIMENT,
        training_run_name=run_name,
        use_wandb=bool(config["logging"]["wandb"]) and wandb_enabled_from_env(),
        max_episodes=episodes,
        # Standard environment clock budget, including the endpoint tick.
        max_steps_per_episode=math.ceil(duration * command_hz) + 1,
        reset_spec=[
            [
                (
                    "myactuator",
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "wait": False,
                            "values": {
                                str(mid): 0.0 for mid in layout.motor_ids
                            },
                        },
                    ),
                )
            ],
            [
                (
                    "env",
                    FlowGamesCmd(
                        command="sleep",
                        data={"duration": RESET_SLEEP_S},
                    ),
                )
            ],
        ],
    )
    env["clock"] = {"topic": CLOCK_TOPIC, "tick_hz": command_hz}
    return {
        "network_config": TinyNetworkConfig.load_from_config(
            config=raw_network
        ),
        "agents_config": agents_config,
        "env_config": env,
        "process_configs": build_process_configs(
            components,
            agents,
            default_agent_launch_fn="launch_replay_agent",
        ),
        "launcher_fns": launchers,
        "reward_fns": {"zero_reward": zero_reward},
        "ports": collect_ports(raw_network, agents_config, extra_ports),
    }
