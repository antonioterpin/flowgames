"""Run assembly of multielementwing_control setup_v1, and a simulated run.

``build_run`` turns the Hydra config into everything the experiment
lifecycle needs: every process has a launcher, the agent's reward is in
the registry, the reset sends the configured home pose, and the model
and logs go to the run's output directory. The integration test runs the
experiment in simulation for two short Dreamer episodes on CPU.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig

from experiments.multielementwing_control.setup_v1.build_config import (
    home_command,
)
from experiments.multielementwing_control.setup_v1.configs.agents import (
    Agents,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
)
from experiments.multielementwing_control.setup_v1.run import build_run

_REPO = Path(__file__).resolve().parents[3]


def _compose(overrides: list[str] | None = None) -> DictConfig:
    """The shipped Hydra config, with optional overrides."""
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        return compose(config_name="config", overrides=overrides or [])


def _run(tmp_path: Path) -> dict[str, Any]:
    """The lifecycle arguments built from the shipped config."""
    return build_run(_compose(), str(tmp_path))


def test_every_process_has_a_launcher(tmp_path: Path) -> None:
    """Each process names a launcher of the run's registry."""
    run = _run(tmp_path)
    for name, process in run["process_configs"].items():
        assert (
            process["launch_fn_name"] in run["launcher_fns"]
        ), f"Process '{name}' must have a launcher"


def test_the_agent_reward_is_in_the_registry(tmp_path: Path) -> None:
    """The agent's reward function name resolves in the reward registry."""
    run = _run(tmp_path)
    agent = run["agents_config"].agents[Agents.AGENT_0]
    assert (
        agent.reward_fn in run["reward_fns"]
    ), "The environment must find the agent's reward"


def test_the_reset_sends_the_configured_home_pose(tmp_path: Path) -> None:
    """The first reset stage sends the home command of the config."""
    cfg = _compose()
    run = build_run(cfg, str(tmp_path))
    node, cmd = run["env_config"]["reset_spec"][0][0]
    wing = cfg.multielementwing
    assert node == Nodes.MULTIELEMENTWING, "The reset starts with homing"
    assert cmd.data["values"] == home_command(
        wing.home_pose, wing.coord_min, wing.coord_max
    ), "The reset must move to the configured home pose"


def test_model_and_logs_go_to_the_output_dir(tmp_path: Path) -> None:
    """Checkpoints and Dreamer logs are written under the run directory."""
    agent = _run(tmp_path)["process_configs"][Agents.AGENT_0]["config"]
    for key in ("model_save_path", "logdir"):
        assert Path(agent[key]).is_relative_to(
            tmp_path
        ), f"'{key}' must be inside the run's output directory"


def test_episode_values_reach_the_environment(tmp_path: Path) -> None:
    """Episode count, length and settle time come from the config."""
    cfg = _compose(
        ["agent.max_episodes=3", "max_steps_per_episode=9", "reset_settle_s=2"]
    )
    env = build_run(cfg, str(tmp_path))["env_config"]
    assert (env["max_episodes"], env["max_steps_per_episode"]) == (
        3,
        9,
    ), "The environment must run the configured episodes"
    _, sleep = env["reset_spec"][-1][0]
    assert sleep.data == {"duration": 2.0}, "The settle time is configured"


def test_active_elements_sizes_action_observation_and_reward(
    tmp_path: Path,
) -> None:
    """One override sets the agent, the filter and the reward to n elements."""
    run = build_run(_compose(["active_elements=3"]), str(tmp_path))
    configs = run["process_configs"]
    wrapper = configs[Agents.AGENT_0]["config"]["env_wrapper_config"]
    (action,) = wrapper["action_descriptions"].values()
    assert action["size"] == 9, "Three coordinates per active element"
    assert list(wrapper["obs_shapes"].values()) == [
        (15,)
    ], "Five observation values per active element"
    assert (
        configs[Nodes.FILTER]["config"]["active_elements"] == 3
    ), "The filter bank selects the active elements"
    assert (
        run["wandb_extras"]["active_elements"] == 3
    ), "The element count is logged with the run"


@pytest.mark.parametrize("value", ["1", "5", "2.5"])
def test_an_unsupported_element_count_stops_the_run(
    tmp_path: Path, value: str
) -> None:
    """active_elements outside 2..4, or not an integer, is rejected."""
    with pytest.raises(ValueError, match="active_elements"):
        build_run(_compose([f"active_elements={value}"]), str(tmp_path))


@pytest.mark.integration
def test_two_short_dreamer_episodes_run_in_simulation(tmp_path: Path) -> None:
    """The simulated run trains two Dreamer episodes on CPU and saves them."""
    env = {
        **os.environ,
        "FLOWGAMES_SIM": "true",
        "FLOWGAMES_USE_WANDB": "false",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.multielementwing_control.setup_v1.run",
            "agent.max_episodes=2",
            "max_steps_per_episode=30",
            "reset_settle_s=0.5",
            "+agent.dreamer_overrides.jax.platform=cpu",
            "+agent.dreamer_overrides.jax.train_devices=[0]",
            f"hydra.run.dir={tmp_path}",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, f"The run must finish cleanly:\n{output}"
    checkpoints = list((tmp_path / "logs").rglob("ckpt*"))
    assert checkpoints, f"Dreamer must save a checkpoint:\n{output}"


def test_run_selects_an_available_agent_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running service on the former default cannot block a new run."""
    with socket.socket() as occupied:
        occupied.bind(("", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        monkeypatch.setattr(
            "experiments.multielementwing_control.setup_v1.configs.agents.ENV_AGENT_RPC_PORT",
            port,
        )
        run = build_run(_compose(), str(tmp_path))
        selected = run["agents_config"].env_agent_rpc_port
        assert selected != port, "Choose an unoccupied RPC endpoint"
        with socket.socket() as endpoint:
            endpoint.bind(("", selected))


def test_run_preserves_an_explicit_agent_port(tmp_path: Path) -> None:
    """An explicit RPC port reaches the environment and its agents."""
    run = build_run(_compose(["agent_rpc_port=25234"]), str(tmp_path))
    assert (
        run["agents_config"].env_agent_rpc_port == 25234
    ), "Respect the selected endpoint"


@pytest.mark.parametrize("value", ["true", "0", "65536", "6000"])
def test_invalid_or_conflicting_agent_ports_are_rejected(
    tmp_path: Path, value: str
) -> None:
    """Reject unusable endpoints before any components are launched."""
    with pytest.raises(ValueError, match="agent_rpc_port"):
        build_run(_compose([f"agent_rpc_port={value}"]), str(tmp_path))
