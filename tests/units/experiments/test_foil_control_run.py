"""Tests for the foil experiment's run (foil_control, setup_v1).

``build_run`` turns the shipped config into everything a run hands the
environment, with no process started: the agent its type asks for, built
from its preset, saving under the run's output folder; the environment's
config and the agents' config, scored by the run's mode; and the run's
W&B identity. A BEACON run is one episode of its poses' steps. The
opt-in integration tests then run the whole chain in simulation: the
pose oracle holding the offline optimum, every episode's settled reward
checked against the optimum's lift over drag; and a short BEACON
campaign, every pose measured and the boundary drawn.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import optimum
from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Nodes
from experiments.foil_control.setup_v1.run import (
    ORACLE_SUMMARY,
    build_run,
)
from experiments.shared.composition import load_shared_config

# One episode is 10 s, plus the reset and every process's startup.
_RUN_TIMEOUT_S = 300.0
# A settled step's L/D carries the load cell's noise, about 1.9; the
# mean of ~150 settled steps, about 0.16. 0.5 is about 3 sigma.
_SETTLED_TOLERANCE = 0.5


def _noisy_mean_lift_to_drag(pose: optimum.FoilPose) -> float:
    """The mean L/D of many noisy readings of ``pose``.

    Dividing by a noisy drag raises the mean: to second order,
    E[L / (D + e)] = (L / D) * (1 + (s / D)^2) for zero-mean noise e of
    standard deviation s. About +0.24 at the optimum; lift's noise has no
    such effect.
    """
    _, drag_noise_mn = load_shared_config("load_cell")["sim_noise_mn"]
    return pose.lift_to_drag * (1.0 + (drag_noise_mn / pose.drag_mn) ** 2)


def _composed(*overrides: str) -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


# --------------------------------------------------------------------- #
# build_run
# --------------------------------------------------------------------- #
def test_the_default_run_trains_ppo_from_its_preset(tmp_path: Path) -> None:
    """PPO for 100 episodes of 300 steps, its model in the output folder."""
    run = build_run(_composed(), output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_ppo_agent"
    ), f"The default agent is PPO, got {agent}"
    assert (
        agent["config"]["total_timesteps"] == 100 * 300
    ), f"PPO runs 100 episodes of 300 steps, got {agent['config']}"
    assert agent["config"]["model_save_path"] == str(
        tmp_path / "model"
    ), "PPO's model must be saved in the run's output folder"
    assert (
        run.env_config["max_episodes"],
        run.env_config["max_steps_per_episode"],
    ) == (100, 300), f"The environment runs the same, got {run.env_config}"
    assert run.training_run_name.startswith(
        "ppo_foil_"
    ), f"The run is named after its agent, got {run.training_run_name}"


def test_the_run_drives_its_propellers_and_settles_60_s(tmp_path: Path) -> None:
    """The preset's propellers run as a device; each reset waits 60 s."""
    run = build_run(_composed(), output_dir=str(tmp_path))

    propellers = run.process_configs[Nodes.PROPELLERS]["config"]
    assert (propellers["motor_ids"], propellers["max_actuation_speed"]) == (
        [19, 22],
        [300.0, 300.0],
    ), f"The run must drive propellers 19 and 22 at 300 RPM, got {propellers}"
    first, settle = run.env_config["reset_spec"]
    flow = dict(first)[Nodes.PROPELLERS]
    assert flow.data["values"] == [
        -1.0,
        1.0,
    ], f"19 turns backward and 22 forward, got {flow.data}"
    ((_, sleep),) = settle
    assert sleep.data == {
        "duration": 60.0
    }, f"The reset must settle for 60 s, got {sleep.data}"


def test_the_oracle_run_sums_up_into_its_output_folder(
    tmp_path: Path,
) -> None:
    """agent=oracle: 2 episodes at its pose, summed up next to the run."""
    config = _composed("agent=oracle")

    run = build_run(config, output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_pose_oracle"
    ), f"agent=oracle must run the pose oracle, got {agent}"
    assert (
        agent["config"]["pose_deg"] == config["agent"]["pose_deg"]
    ), "The oracle must hold its preset's pose"
    assert agent["config"]["summary_path"] == str(
        tmp_path / ORACLE_SUMMARY
    ), "The oracle must sum up into the run's output folder"
    assert (
        run.env_config["max_episodes"] == 2
    ), f"The oracle runs 2 episodes, got {run.env_config}"


@pytest.mark.parametrize("preset", ["dreamer", "dreamer_cpu"])
def test_the_dreamer_run_logs_and_saves_in_its_output_folder(
    tmp_path: Path, preset: str
) -> None:
    """agent=dreamer: 50 episodes, its logs and model next to the run."""
    config = _composed(f"agent={preset}")

    run = build_run(config, output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_dreamer_agent"
    ), f"agent={preset} must run Dreamer, got {agent}"
    expected = {
        "total_timesteps": 50 * 300,
        "logdir": str(tmp_path / "logs"),
        "model_save_path": str(tmp_path / "model"),
        "dreamer_configs": config["agent"]["dreamer_configs"],
        "dreamer_overrides": config["agent"]["dreamer_overrides"],
        "model_load_path": None,
    }
    got = {key: agent["config"].get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"
    assert (
        run.env_config["max_episodes"] == 50
    ), f"The environment runs Dreamer's 50 episodes, got {run.env_config}"
    assert run.training_run_name.startswith(
        "dreamer_foil_"
    ), f"The run is named after its agent, got {run.training_run_name}"


def test_a_dreamer_run_resumes_from_its_checkpoint(tmp_path: Path) -> None:
    """agent.load_model reaches Dreamer as the checkpoint to resume from."""
    config = _composed("agent=dreamer", "agent.load_model=/old/run/ckpt")

    run = build_run(config, output_dir=str(tmp_path))

    loaded = run.process_configs[Agents.AGENT_0]["config"]["model_load_path"]
    assert (
        loaded == "/old/run/ckpt"
    ), f"Dreamer must resume from the given checkpoint, got {loaded}"


def test_a_beacon_run_is_one_episode_of_its_poses(tmp_path: Path) -> None:
    """500 poses of 450 steps each, plus the step that ends the episode."""
    run = build_run(_composed("agent=beacon"), output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_beacon_agent"
    ), f"agent=beacon must run BEACON, got {agent}"
    assert agent["config"]["artifacts_dir"] == str(
        tmp_path
    ), "BEACON must write into the run's output folder"
    assert (
        run.env_config["max_episodes"],
        run.env_config["max_steps_per_episode"],
    ) == (1, 500 * 450 + 1), f"Unexpected episode settings {run.env_config}"
    assert run.training_run_name.startswith(
        "beacon_foil_"
    ), f"The run is named after its agent, got {run.training_run_name}"


def test_the_agent_is_scored_by_the_mode_and_the_run_says_so() -> None:
    """The mode reaches the agents' config and the W&B run's extras."""
    run = build_run(_composed("agent=oracle"), output_dir="out")

    assert (
        run.agents_config.agents[Agents.AGENT_0].reward_fn == "lift_to_drag"
    ), "agent0 must be scored by the run's mode"
    assert run.wandb_extras == {
        "agent": "oracle",
        "mode": "lift_to_drag",
    }, f"W&B must know the agent and the mode, got {run.wandb_extras}"


# --------------------------------------------------------------------- #
# The whole run, in simulation
# --------------------------------------------------------------------- #
def _run_in_simulation(tmp_path: Path, *overrides: str) -> Path:
    """Run the experiment in simulation with W&B off; return its folder.

    The chain needs no 60 s to settle, so the reset is kept short.

    Raises:
        AssertionError: If the run fails; its log is in ``tmp_path``.
    """
    log = tmp_path / "run.log"
    run_dir = tmp_path / "run"
    # The logging socket's path must fit a Unix socket's ~108 characters,
    # which a deep tmp_path need not.
    with (
        tempfile.TemporaryDirectory(prefix="gg") as socket_dir,
        log.open("w") as output,
    ):
        env = dict(os.environ)
        env.update(
            FLOWGAMES_SIM="true",
            FLOWGAMES_USE_WANDB="false",
            GOGGLES_SOCKET=str(Path(socket_dir) / "goggles.sock"),
            PYTHONUNBUFFERED="1",
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.foil_control.setup_v1.run",
                *overrides,
                "reset_settle_s=0.5",
                f"hydra.run.dir={run_dir}",
            ],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=_RUN_TIMEOUT_S,
            check=False,
        )
    assert result.returncode == 0, f"The run failed; see {log}"
    return run_dir


@pytest.mark.integration
def test_the_oracle_run_reads_the_optimums_lift_to_drag(
    tmp_path: Path,
) -> None:
    """Joints, shape, NeuralFoil, load cell, reward: 16.02 once settled.

    16.26 on average, as the load cell's noise raises the mean of a ratio.
    """
    pytest.importorskip("neuralfoil")
    config = _composed("agent=oracle")
    speed = config["simulation"]["sim_params"]["water_speed_m_s"]
    expected = _noisy_mean_lift_to_drag(
        optimum.evaluate(
            optimum.law_settings(speed), config["agent"]["pose_deg"]
        )
    )
    run_dir = _run_in_simulation(tmp_path, "agent=oracle")

    summary = run_dir / ORACLE_SUMMARY
    episodes = [json.loads(line) for line in summary.read_text().splitlines()]
    assert len(episodes) == 2, f"The oracle runs 2 episodes, got {episodes}"
    for episode in episodes:
        assert episode["settled_mean_reward"] == pytest.approx(
            expected, abs=_SETTLED_TOLERANCE
        ), f"A settled episode must read L/D {expected:.2f}, got {episode}"


@pytest.mark.integration
def test_a_beacon_run_measures_its_poses_and_draws_their_boundary(
    tmp_path: Path,
) -> None:
    """Tare, flow, then each pose held and averaged; then the boundary."""
    pytest.importorskip("neuralfoil")
    pytest.importorskip("gpytorch")

    run_dir = _run_in_simulation(
        tmp_path,
        "agent=beacon",
        "agent.budget=4",
        "agent.init_size=3",
        "agent.settle_s=0.2",
        "agent.window_s=0.3",
    )

    records = [
        json.loads(line)
        for line in (run_dir / "trials.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4, f"BEACON measures its 4 poses, got {records}"
    for record in records:
        scores = record["scores"]
        assert all(
            math.isfinite(scores[key])
            for key in ("lift_mn", "drag_mn", "lift_std_mn", "drag_std_mn")
        ), f"Every pose must be measured, got {scores}"
    assert (run_dir / "boundary.csv").exists(), "The run draws its boundary"
