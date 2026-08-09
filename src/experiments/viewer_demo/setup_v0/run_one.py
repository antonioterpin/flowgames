"""Execute one resolved setup-v0 viewer-demo configuration."""

from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Any, cast

from omegaconf import OmegaConf

from experiments.viewer_demo.common import run_demo
from experiments.viewer_demo.common.timing_check import (
    check_timing,
    format_report,
)
from experiments.viewer_demo.common.vision import VisionMode
from experiments.viewer_demo.setup_v0.components import (
    AGENT_RPC_PORT_ENV,
    ENV_PORT_ENV,
    build_agents,
    build_components,
    build_viewer_config,
    expected_timing,
)


def _run_name(config: dict[str, Any]) -> str | None:
    """Build an axis-rich run name only for Hydra sweep jobs."""
    if not bool(config.get("_hydra_multirun", False)):
        return None

    configured_hz = config.get("topic_hz")
    rate_segment = (
        f"_hz{format(float(configured_hz), 'g')}"
        if configured_hz is not None
        else ""
    )

    timestamp = os.environ.get(
        "FLOWGAMES_EXPERIMENT_TIMESTAMP",
        datetime.now().strftime("%Y%m%d-%H%M%S"),
    )

    configured_shape = config.get("image_shape")
    shape_segment = (
        f"_shape{int(configured_shape)}" if configured_shape is not None else ""
    )

    return (
        f"viewer_demo_v0{shape_segment}{rate_segment}"
        f"_{config['vision_mode']}_{timestamp}"
    )


def run_one(config: dict[str, Any]) -> None:
    """Run one setup-v0 demo using its established assembly path."""
    image_shape_value = config.get("image_shape")
    image_shape = (
        int(image_shape_value) if image_shape_value is not None else None
    )
    topic_hz_value = config.get("topic_hz")
    topic_hz = float(topic_hz_value) if topic_hz_value is not None else None
    if image_shape is not None and image_shape <= 0:
        raise ValueError("image_shape must be positive.")
    if topic_hz is not None and topic_hz <= 0:
        raise ValueError("topic_hz must be positive.")
    vision_mode = cast(VisionMode, str(config["vision_mode"]))
    viewer = bool(config.get("viewer", False))
    viewer_port = int(config.get("viewer_port", 9925))
    timing_test_value = config.get("timing_test")
    timing_test = (
        float(timing_test_value) if timing_test_value is not None else None
    )

    results_dir = run_demo(
        build_components(
            topic_hz=topic_hz,
            ground_truth_flow=bool(config.get("ground_truth_flow", False)),
            log_full_s=(
                float(config["log_full_s"])
                if config.get("log_full_s") is not None
                else None
            ),
            image_shape=image_shape,
            vision_mode=vision_mode,
            vision_gpu=int(config["vision_gpu"]),
        ),
        build_agents(topic_hz=topic_hz),
        viewer_config=(
            build_viewer_config(
                topic_hz=topic_hz,
                vision_mode=vision_mode,
                port=viewer_port,
            )
            if viewer
            else None
        ),
        env_port=int(os.environ.get(ENV_PORT_ENV, "2000")),
        agent_rpc_port=int(os.environ.get(AGENT_RPC_PORT_ENV, "2222")),
        experiment="viewer_demo_v0",
        training_run_name=_run_name(config),
        max_episodes=(
            int(config["n_episodes"])
            if config.get("n_episodes") is not None
            else None
        ),
        max_steps_per_episode=(
            int(config["max_steps_per_episode"])
            if config.get("max_steps_per_episode") is not None
            else None
        ),
        run_seconds=timing_test,
    )
    if timing_test is not None:
        verdicts = check_timing(
            results_dir,
            expected_timing(topic_hz=topic_hz),
            run_seconds=timing_test,
        )
        print(format_report(verdicts))
        if not all(verdict.ok for verdict in verdicts):
            raise SystemExit(1)


def run_config_file(config_path: str) -> None:
    """Load and execute one fully resolved YAML configuration."""
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, dict):
        raise TypeError("Resolved viewer-demo config must be a dictionary.")
    run_one(cast(dict[str, Any], config))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    run_config_file(sys.argv[1])
