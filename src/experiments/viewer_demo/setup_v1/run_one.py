"""Execute one resolved setup-v1 viewer-demo configuration."""

from __future__ import annotations

import os
import sys
from typing import Any, cast

from omegaconf import OmegaConf

from experiments.viewer_demo.setup_v1.components import (
    AGENT_RPC_PORT_ENV,
    ENV_PORT_ENV,
    build_agents,
    build_components,
    build_viewer_config,
    expected_timing,
)
from experiments.viewer_demo.shared import run_demo
from experiments.viewer_demo.shared.timing_check import (
    check_timing,
    format_report,
)


def run_one(config: dict[str, Any]) -> None:
    """Build every part from the resolved job and run its finite demo."""
    layout = {
        "cylinders": config.get("cylinders"),
        "cylinder_ids": config.get("cylinder_ids"),
        "propeller_ids": config.get("propeller_ids"),
        "motor_config": config.get("motors"),
        "topic_hz": config.get("topic_hz"),
    }
    components = build_components(
        ground_truth_flow=bool(config.get("ground_truth_flow", False)),
        log_full_s=config.get("log_full_s"),
        **layout,
    )
    agents = build_agents(**layout)
    viewer = (
        build_viewer_config(**layout) if config.get("viewer", False) else None
    )
    if viewer is not None and config.get("viewer_port") is not None:
        viewer["port"] = int(config["viewer_port"])
    timing_test = config.get("timing_test")
    results_dir = run_demo(
        components,
        agents,
        viewer_config=viewer,
        env_port=int(os.environ.get(ENV_PORT_ENV, "2000")),
        agent_rpc_port=int(os.environ.get(AGENT_RPC_PORT_ENV, "2222")),
        experiment="viewer_demo_v1",
        training_run_name=config.get("_run_name"),
        max_episodes=config.get("n_episodes"),
        max_steps_per_episode=config.get("max_steps_per_episode"),
        run_seconds=timing_test,
    )
    if timing_test is not None:
        verdicts = check_timing(
            results_dir,
            expected_timing(topic_hz=config.get("topic_hz")),
            run_seconds=timing_test,
        )
        print(format_report(verdicts))
        if not all(verdict.ok for verdict in verdicts):
            raise SystemExit(1)


def run_config_file(config_path: str) -> None:
    """Load and execute the resolved YAML written by the dispatcher."""
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, dict):
        raise TypeError("Resolved viewer-demo config must be a dictionary.")
    run_one(cast(dict[str, Any], config))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    run_config_file(sys.argv[1])
