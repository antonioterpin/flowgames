"""Run assembly of multielementwing_control setup_v1, and a simulated run."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig
from tinyros import TinyNetworkConfig, TinyNodeDescription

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
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from flowgames.environment.network import resolve_network_ports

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
            "agent=dreamer_cpu",
            "objective=drag_min_lift_1pct",
            "reward.lift_constraint.target_mn=10",
            "reward.elements=[2]",
            "agent.max_episodes=2",
            "max_steps_per_episode=100",
            "reset_settle_s=0.5",
            "+agent.dreamer_overrides.batch_size=1",
            "+agent.dreamer_overrides.batch_length=8",
            "+agent.dreamer_overrides.report_length=8",
            "+agent.dreamer_overrides.run.train_ratio=1",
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
    logs = tmp_path / "logs"
    for kind in ("agent", "agent_best"):
        assert (
            logs / "ckpt" / kind / "latest"
        ).is_file(), f"Save latest and best episode checkpoints:\n{output}"
    scores = [
        json.loads(line)
        for line in (logs / "scores.jsonl").read_text().splitlines()
    ]
    assert (
        len(scores) == 2
    ), f"Complete both episodes before shutdown:\n{output}"
    assert all(
        np.isfinite(row["episode/score"]) for row in scores
    ), "Keep episode scores finite"


@pytest.mark.parametrize("override", ["null", "0"])
def test_run_defers_port_allocation_to_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    """Component and RPC ports are allocated together at environment setup."""
    monkeypatch.setattr(
        "experiments.multielementwing_control.setup_v1.configs.agents.ENV_AGENT_RPC_PORT",
        0,
    )
    run = build_run(_compose([f"agent_rpc_port={override}"]), str(tmp_path))
    assert run["agents_config"].env_agent_rpc_port == 0, "Defer RPC allocation"
    network, agents = resolve_network_ports(
        run["network_config"], run["agents_config"], env_name=Nodes.ENV
    )
    ports = [node.port for node in network.nodes.values()]
    ports.append(agents.env_agent_rpc_port)
    assert len(set(ports)) == len(ports), "All endpoints must be distinct"
    for port in ports:
        with socket.socket() as endpoint:
            endpoint.bind(("", port))


def test_run_preserves_an_explicit_agent_port(tmp_path: Path) -> None:
    """An explicit RPC port reaches the environment and its agents."""
    run = build_run(_compose(["agent_rpc_port=25234"]), str(tmp_path))
    assert (
        run["agents_config"].env_agent_rpc_port == 25234
    ), "Respect the selected endpoint"


@pytest.mark.parametrize("value", ["true", "-1", "65536", "2.5"])
def test_invalid_or_conflicting_agent_ports_are_rejected(
    tmp_path: Path, value: str
) -> None:
    """Reject unusable endpoints before any components are launched."""
    with pytest.raises(ValueError, match="agent_rpc_port"):
        build_run(_compose([f"agent_rpc_port={value}"]), str(tmp_path))


def test_run_honors_the_shared_rpc_environment_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A null Hydra override preserves FLOWGAMES_AGENT_RPC_PORT."""
    monkeypatch.setattr(
        "experiments.multielementwing_control.setup_v1.configs.agents.ENV_AGENT_RPC_PORT",
        25345,
    )
    assert (
        _run(tmp_path)["agents_config"].env_agent_rpc_port == 25345
    ), "Preserve the shared RPC default"


def test_component_collision_is_rejected_by_shared_allocator(
    tmp_path: Path,
) -> None:
    """Fixed component and agent ports cannot bind the same endpoint."""
    run = _run(tmp_path)
    original = run["network_config"]
    network = TinyNetworkConfig(
        nodes={
            **original.nodes,
            Nodes.ENV: TinyNodeDescription(host="localhost", port=25234),
        },
        connections=original.connections,
    )
    agents = run["agents_config"].update(env_agent_rpc_port=25234)
    with pytest.raises(ValueError, match="share endpoint"):
        resolve_network_ports(network, agents, env_name=Nodes.ENV)


def test_control_rate_paces_actions_observations_and_polling(
    tmp_path: Path,
) -> None:
    """The selected rate reaches every component of the closed loop."""
    run = build_run(_compose(["control_hz=12"]), str(tmp_path))
    agent = run["agents_config"].agents[Agents.AGENT_0]
    assert agent.min_action_interval_s == pytest.approx(
        1 / 12
    ), "Actions must respect the selected rate"
    assert agent.min_obs_interval_s == pytest.approx(
        1 / 12
    ), "Observation deliveries must respect the selected rate"
    configs = run["process_configs"]
    assert (
        configs[Agents.AGENT_0]["config"]["env_wrapper_config"][
            "obs_polling_freq"
        ]
        == 36
    ), "Poll three times per control period"
    for node in (Nodes.MULTIELEMENTWING, Nodes.MOTORS, Nodes.FILTER):
        assert (
            configs[node]["config"]["sampling_hz"] == 12
        ), "Feedback and filtered observations use the selected rate"


@pytest.mark.parametrize("value", ["0", "-1", ".inf", ".nan", "true"])
def test_invalid_control_rates_fail_before_launch(
    tmp_path: Path, value: str
) -> None:
    """Reject invalid rates during run construction."""
    with pytest.raises(ValueError, match="control_hz"):
        build_run(_compose([f"control_hz={value}"]), str(tmp_path))


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["novelty", "objective", "replay"])
def test_search_and_replay_finish_in_simulation(
    tmp_path: Path, kind: str
) -> None:
    """Real processes complete candidate resets, measurement and shutdown."""
    overrides = [
        "active_elements=4",
        "reward.elements=[1,3]",
        "max_steps_per_episode=6",
        "reset_settle_s=0.1",
    ]
    if kind == "replay":
        overrides += [
            "agent=replay",
            "agent.max_episodes=2",
            "objective=lift_std_min",
        ]
    else:
        overrides += [
            "agent=beacon",
            "agent.budget=3",
            "agent.init_size=2",
            "agent.gp_n_iter=1",
            "agent.candidate_pool_size=8",
        ]
        if kind == "objective":
            overrides += [
                "objective=drag_min_lift_1pct",
                "reward.lift_constraint.target_mn=10",
            ]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.multielementwing_control.setup_v1.run",
            *overrides,
            f"hydra.run.dir={tmp_path}",
        ],
        cwd=_REPO,
        env={
            **os.environ,
            "FLOWGAMES_SIM": "true",
            "FLOWGAMES_USE_WANDB": "false",
        },
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, f"The run must finish cleanly:\n{output}"
    if kind != "replay":
        trials = read_trials(tmp_path)
        assert len(trials) == 3, f"Persist all candidate episodes:\n{output}"
        for trial in trials:
            assert (
                trial.scores["lift_mn"] == 0
            ), "The echo actuator has no forces"
            assert (
                trial.scores["drag_mn"] == 0
            ), "The echo actuator has no forces"
            assert (
                trial.scores["n_readings"] > 0
            ), "Collect episode observations"
            assert np.isfinite(
                trial.scores["mean_reward"]
            ), "Keep rewards finite"


@pytest.mark.integration
@pytest.mark.parametrize("flow", ["live", "zero"])
def test_dreamer_trains_with_reduced_flow_observations(
    tmp_path: Path, flow: str
) -> None:
    """A camera or matching zero grid supports actual CPU policy training."""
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
            "agent=dreamer_cpu",
            "observations=drag_time_action_feedback_flow",
            "agent.observation_elements=[2]",
            "agent.sum_observed_forces=true",
            f"agent.zero_observations={'[flow]' if flow == 'zero' else '[]'}",
            "objective=drag_min_lift_1pct",
            "reward.lift_constraint.target_mn=10",
            "reward.elements=[1]",
            "agent.max_episodes=2",
            "max_steps_per_episode=40",
            "reset_settle_s=0.1",
            "+vision.flow_height=16",
            "+vision.flow_width=16",
            "+vision.flow_input_height=64",
            "+vision.flow_input_width=64",
            "+vision.camera_config.sim_config.image_shape=[64,64]",
            "+vision.camera_config.sim_config.pregenerate_pairs=4",
            "+agent.dreamer_overrides.batch_size=1",
            "+agent.dreamer_overrides.batch_length=8",
            "+agent.dreamer_overrides.report_length=8",
            "+agent.dreamer_overrides.run.train_ratio=1",
            f"hydra.run.dir={tmp_path}",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, f"Complete flow-enabled training:\n{output}"
    scores_path = tmp_path / "logs" / "scores.jsonl"
    assert scores_path.is_file(), f"Write episode scores:\n{output}"
    scores = [json.loads(line) for line in scores_path.read_text().splitlines()]
    assert len(scores) == 2, f"Complete both flow episodes:\n{output}"
    assert all(
        np.isfinite(row["episode/score"]) for row in scores
    ), "Retain finite force rewards"
    for kind in ("agent", "agent_best"):
        assert (
            tmp_path / "logs" / "ckpt" / kind / "latest"
        ).is_file(), "Save the trained flow policy"


@pytest.mark.integration
def test_ppo_trains_with_only_derived_observations(tmp_path: Path) -> None:
    """Removing all sensor inputs still delivers rewards and trains PPO."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.multielementwing_control.setup_v1.run",
            "agent=ppo",
            "agent.add_observations=[episode_time,previous_action]",
            "agent.remove_observations=[pose,forces]",
            "objective=lift_max",
            "agent.max_episodes=2",
            "max_steps_per_episode=8",
            "reset_settle_s=0.1",
            "agent.train_epochs_per_episode=1",
            "agent.train_batch_size=4",
            f"hydra.run.dir={tmp_path}",
        ],
        cwd=_REPO,
        env={
            **os.environ,
            "FLOWGAMES_SIM": "true",
            "FLOWGAMES_USE_WANDB": "false",
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    assert (
        result.returncode == 0
    ), f"Complete sensor-free PPO training:\n{output}"
    for name in ("model_latest.zip", "model_best.zip"):
        assert (
            tmp_path / name
        ).is_file(), f"Save trained PPO checkpoints:\n{output}"


@pytest.mark.parametrize("mode", ["lift_to_drag_std", "lift_to_drag_windowed"])
def test_removed_reward_modes_fail_before_startup(
    tmp_path: Path, mode: str
) -> None:
    """Reject removed objectives without mapping them to another reward."""
    with pytest.raises(ValueError, match=f"Unknown wing reward mode {mode!r}"):
        build_run(_compose([f"mode={mode}"]), str(tmp_path))
