"""Tests for foil-control run configuration and simulated experiments.

Check agent selection, output paths, rewards and episode lengths. The
integration tests compare the static agent with the simulated force law and
verify that a short BEACON run records forces and boundary reports.
They also check local reward logs with W&B disabled.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.metrics import lift_to_drag
from experiments.foil_control.setup_v1.run import (
    build_run,
)
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from experiments.shared.composition import load_shared_config
from experiments.shared.isolated_run import free_ports
from experiments.shared.node_configs import load_network_recording_config
from flowgames.actuation.kstx06plus.actions import JointActionMap
from flowgames.actuation.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.kstx06plus.sim.actuator import shape_payload
from flowgames.actuation.kstx06plus.wall import scale_into_wall
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState
from flowgames.sim_water_channel.foil_force import ShapeForces, shape_forces

# Keep integration runs short while allowing motion and filtering to settle.
_SIM_EPISODE_STEPS = 300
# Includes process startup, resets and all test episodes.
_RUN_TIMEOUT_S = 300.0
# Allowed deviation of the settled mean from the noisy-force prediction.
_SETTLED_TOLERANCE = 0.5


def _noisy_mean_lift_to_drag(pose: ShapeForces) -> float:
    """The mean L/D of many noisy forces of ``pose``.

    Dividing by a noisy drag raises the mean: to second order,
    E[L / (D + e)] = (L / D) * (1 + (s / D)^2) for zero-mean noise e of
    standard deviation s. The load cell averages its last n readings, so
    s is a reading's noise over sqrt(n). Independent, zero-mean lift
    noise does not contribute to this correction.
    """
    load_cell = load_shared_config("load_cell")
    _, drag_noise_mn = load_cell["sim_noise_mn"]
    (average,) = load_cell["filter_configs"]
    noise_mn = drag_noise_mn / math.sqrt(average["parameters"]["window_size"])
    return lift_to_drag(pose.lift_mn, pose.drag_mn) * (
        1.0 + (noise_mn / pose.drag_mn) ** 2
    )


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
def test_ppo_run_uses_the_requested_training_budget(tmp_path: Path) -> None:
    """The PPO preset supplies training length and saves in the run folder."""
    config = _composed(
        "agent=ppo", "agent.max_episodes=3", "max_steps_per_episode=7"
    )
    run = build_run(config, output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_ppo_agent"
    ), f"The selected agent is PPO, got {agent}"
    assert (
        agent["config"]["total_timesteps"]
        == config["agent"]["max_episodes"] * config["max_steps_per_episode"]
    ), f"PPO must use the configured training length, got {agent['config']}"
    assert agent["config"]["model_save_path"] == str(
        tmp_path / "model"
    ), "PPO's model must be saved in the run's output folder"
    assert (
        run.env_config["max_episodes"],
        run.env_config["max_steps_per_episode"],
    ) == (
        config["agent"]["max_episodes"],
        config["max_steps_per_episode"],
    ), f"Environment episode settings must match, got {run.env_config}"
    assert run.training_run_name.startswith(
        "ppo_foil_"
    ), f"The run is named after its agent, got {run.training_run_name}"


@pytest.mark.parametrize(
    ("overrides", "attempts"),
    [((), 20), (("++propellers.actuator.max_attempts=5",), 5)],
)
def test_propellers_get_twenty_tries_to_reach_their_speeds(
    tmp_path: Path, overrides: tuple[str, ...], attempts: int
) -> None:
    """A reset sends the propeller speeds up to 20 times by default.

    On the rig, one propeller missed seven start commands in a row before it
    started. The limit can still be overridden per run.
    """
    run = build_run(
        _composed("agent=ppo", *overrides), output_dir=str(tmp_path)
    )
    propellers = run.process_configs[Nodes.PROPELLERS]["config"]
    assert (
        propellers["max_attempts"] == attempts
    ), f"Expected {attempts} tries, got {propellers['max_attempts']}"


def test_run_drives_selected_propellers_and_waits_for_settling(
    tmp_path: Path,
) -> None:
    """Propeller IDs, signed speeds and settling reach the reset sequence."""
    run = build_run(
        _composed(
            "agent=ppo",
            "propellers.prop_ids=[6,9]",
            "propellers.prop_speeds_rpm=[-125,240]",
            "reset_settle_s=2.5",
            "reference.topic=loadcell.forces",
            "reference.duration=1.7",
        ),
        output_dir=str(tmp_path),
    )

    propellers = run.process_configs[Nodes.PROPELLERS]["config"]
    assert (propellers["motor_ids"], propellers["max_actuation_speed"]) == (
        [6, 9],
        [125.0, 240.0],
    ), "Forward the selected motor IDs and speed magnitudes"
    first, settle, reference = run.env_config["reset_spec"]
    flow = dict(first)[Nodes.PROPELLERS]
    assert flow.data["values"] == [
        -1.0,
        1.0,
    ], f"Negative speeds command reverse rotation, got {flow.data}"
    ((_, sleep),) = settle
    assert sleep.data == {
        "duration": 2.5
    }, "Wait for the requested neutral settling period"
    assert (
        reference[0][1].data["duration"] == 1.7
    ), "Collect a timed reference after settling"


def test_the_static_agent_run_sums_up_into_its_output_folder(
    tmp_path: Path,
) -> None:
    """agent=static: 2 episodes at its pose, summed up next to the run."""
    config = _composed("agent=static", "agent.max_episodes=2")

    run = build_run(config, output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_oracle_agent"
    ), f"agent=static must run the static agent, got {agent}"
    bias = config["agent"]["action"]
    assert agent["config"]["sine"] == {
        "amp": 0.0,
        "bias": bias,
        "freq_hz": 0.0,
    }, "The static agent holds its preset pose with a zero-amplitude sine"
    ((node, move),) = agent["config"]["reset_options"]["reset_steps"][0]
    assert node == Nodes.FOIL, "Reset targets the foil"
    assert move.data["values"] == bias, "Reset and episode use the same pose"
    assert move.data["wait"], "Reset waits for joint arrival"
    assert run.env_config["reset_spec"][3] == {
        "from_agent": Agents.AGENT_0
    }, "Insert the static agent's reset before settling"

    assert (
        run.env_config["max_episodes"] == 2
    ), f"The static agent runs 2 episodes, got {run.env_config}"


def test_static_pose_settles_before_the_episode(tmp_path: Path) -> None:
    """Reset reaches the same pose the sinusoidal controller will hold."""
    config = _composed(
        "agent=static",
        "agent.max_episodes=2",
        "reset_settle_s=0.2",
        "reference=null",
    )
    run = build_run(config, output_dir=str(tmp_path))
    agent = run.process_configs[Agents.AGENT_0]
    assert agent["launch_fn_name"] == "launch_oracle_agent", "Use sine control"
    bias = config["agent"]["action"]
    assert agent["config"]["sine"] == {
        "amp": 0.0,
        "bias": bias,
        "freq_hz": 0.0,
    }, "Hold the normalized pose without oscillation"
    reset = run.env_config["reset_spec"]
    assert reset[0][0][1].data["values"] == [0.0] * 7, "Return to neutral"
    assert reset[1][0][1].data == {"duration": 0.2}, "Rest at neutral"
    assert reset[2] == {"from_agent": Agents.AGENT_0}, "Insert the static pose"
    move = agent["config"]["reset_options"]["reset_steps"][0][0][1]
    assert move.data["values"] == bias, "Reach the static pose"
    assert move.data["wait"], "Wait for arrival"
    assert reset[3][0][1].data == {
        "duration": config["reset_settle_s"]
    }, "Settle before measuring"
    assert run.env_config["max_episodes"] == 2, "Use the preset episode budget"


def test_a_search_may_settle_less_at_home_than_at_its_pose(
    tmp_path: Path,
) -> None:
    """home_settle_s reaches the reset's stop at home, and only that stop."""
    config = _composed(
        "agent=beacon",
        "home_settle_s=20.0",
        "reset_settle_s=50.0",
        "reference=null",
    )
    reset = build_run(config, output_dir=str(tmp_path)).env_config["reset_spec"]
    assert reset[1][0][1].data == {
        "duration": 20.0
    }, f"Wait home_settle_s at home, got {reset[1][0][1].data}"
    assert reset[2] == {
        "from_agent": Agents.AGENT_0
    }, f"Then move to BEACON's pose, got {reset[2]}"
    assert reset[3][0][1].data == {
        "duration": 50.0
    }, f"Settle reset_settle_s at the pose, got {reset[3][0][1].data}"


@pytest.mark.parametrize("preset", ["dreamer", "dreamer_cpu"])
def test_the_dreamer_run_logs_and_saves_in_its_output_folder(
    tmp_path: Path, preset: str
) -> None:
    """Dreamer uses the configured training length and run output paths."""
    config = _composed(f"agent={preset}")

    run = build_run(config, output_dir=str(tmp_path))

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_dreamer_agent"
    ), f"agent={preset} must run Dreamer, got {agent}"
    expected = {
        "total_timesteps": config["agent"]["max_episodes"]
        * config["max_steps_per_episode"],
        "logdir": str(tmp_path / "logs"),
        "dreamer_configs": config["agent"]["dreamer_configs"],
        "dreamer_overrides": config["agent"]["dreamer_overrides"],
        "model_load_path": None,
    }
    got = {key: agent["config"].get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"
    assert (
        "model_save_path" not in agent["config"]
    ), "Dreamer saves under logdir"
    assert (
        run.env_config["max_episodes"] == config["agent"]["max_episodes"]
    ), f"The environment must use Dreamer's episode count, got {run.env_config}"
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


@pytest.mark.parametrize(
    ("foil_hz", "force_hz", "poll_hz"),
    [(60, 60, 180), (60, 20, 90), (60, 60, 10)],
)
def test_beacon_uses_resolved_device_rates_and_pose_limits(
    tmp_path: Path,
    foil_hz: int,
    force_hz: int,
    poll_hz: int,
) -> None:
    """Device overrides reach the node, evaluator and episode timing."""
    config = _composed(
        "agent=beacon",
        f"obs_polling_freq={poll_hz}",
        f"+foil.sampling_hz={foil_hz}",
        f"+load_cell.sampling_hz={force_hz}",
        "+foil.wall_limit_mm=18",
        "+foil.max_angle_deg=2",
    )
    run = build_run(config, output_dir=str(tmp_path))
    agent = run.process_configs[Agents.AGENT_0]["config"]
    foil = run.process_configs[Nodes.FOIL]["config"]
    assert foil["wall_limit_mm"] == 18, "Clearance override must reach the node"
    assert foil["max_angle_deg"] == 2, "Angle override must reach the node"
    assert (
        agent["foil"] == foil
    ), "BEACON must judge poses by the foil node's own settings"
    assert (
        agent["env_wrapper_config"]["obs_polling_freq"] == poll_hz
    ), "Polling rate"
    assert (
        run.env_config["max_steps_per_episode"]
        == config["max_steps_per_episode"]
    ), "Use the configured full episode length"
    spec = run.env_config["reset_spec"]
    assert {
        "from_agent": Agents.AGENT_0
    } in spec, "Run the candidate reset steps"
    assert agent["actuator_node"] == Nodes.FOIL, "Address the configured foil"


def test_a_beacon_run_allocates_one_episode_per_pose(tmp_path: Path) -> None:
    """Derive each episode length and count from the agent configuration."""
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
    ) == (
        agent["config"]["beacon"]["budget"],
        _composed("agent=beacon")["max_steps_per_episode"],
    ), f"Unexpected episode settings {run.env_config}"
    assert run.training_run_name.startswith(
        "beacon_foil_"
    ), f"The run is named after its agent, got {run.training_run_name}"


@pytest.mark.parametrize("agent", ["beacon", "ppo", "dreamer", "static"])
def test_agent_selection_does_not_change_load_cell_config(
    tmp_path: Path, agent: str
) -> None:
    """Recording handlers must not add file management to device configs."""
    run = build_run(_composed(f"agent={agent}"), output_dir=str(tmp_path))
    assert run.process_configs[Nodes.LOADCELL]["config"] == load_shared_config(
        "load_cell"
    ), "All agents use the same load-cell configuration"


def _beacon_folder(tmp_path: Path) -> Path:
    """Create a measured pose within the default actuator limits."""
    run = tmp_path / "beacon_run"
    run.mkdir()
    trial = {
        "trial_id": "beacon_0000",
        "params": {f"action_{i}": 1.0 for i in range(1, 8)},
        "scores": {"lift_mn": 30.0, "drag_mn": 10.0},
    }
    (run / "trials.jsonl").write_text(json.dumps(trial) + "\n")
    return run


def _scored_folder(tmp_path: Path) -> Path:
    """Two measured poses: the better lift over drag, and the lower drag."""
    run = tmp_path / "scored_run"
    run.mkdir()
    trials = [
        {
            "trial_id": f"beacon_000{i}",
            "params": {f"action_{j}": action for j in range(1, 8)},
            "scores": {"lift_mn": lift, "drag_mn": drag, "mean_reward": -drag},
        }
        for i, (action, lift, drag) in enumerate(
            [(0.5, 60.0, 12.0), (-0.5, 10.0, 5.0)]
        )
    ]
    (run / "trials.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trials)
    )
    return run


def test_drag_min_searches_and_repeats_the_lowest_drag_pose(
    tmp_path: Path,
) -> None:
    """Minimizing drag warm-starts on minus drag and repeats its best pose."""
    scored = _scored_folder(tmp_path)
    search = build_run(
        _composed(
            "agent=ldmax_analysis",
            "objective=drag_min",
            f"agent.warm_start={scored}",
        ),
        output_dir=str(tmp_path / "search"),
    )
    config = search.process_configs[Agents.AGENT_0]["config"]
    assert (
        config["objective"] == "mean_reward"
    ), f"Search the episode reward, got {config}"
    assert (
        config["foil"] == search.process_configs[Nodes.FOIL]["config"]
    ), "The analysis must judge poses by the foil node's own settings"
    assert "objective" not in config["beacon"], "Not a BEACON solver setting"
    assert (
        search.agents_config.agents[Agents.AGENT_0].reward_fn == "drag_min"
    ), "Episodes are rewarded with minus drag"

    def repeated_pose(*overrides: str) -> list[float]:
        repeat = build_run(
            _composed(
                "agent=repeatability", f"agent.beacon_run={scored}", *overrides
            ),
            output_dir=str(tmp_path / "repeat"),
        )
        events = repeat.process_configs[Agents.AGENT_0]["config"]["events"]
        return [steps[0][1] for steps in events.values()]

    assert (
        repeated_pose("objective=drag_min") == [-0.5] * 7
    ), "Repeat the lowest-drag pose"
    assert repeated_pose() == [0.5] * 7, "Lift over drag remains the default"


@pytest.mark.parametrize(
    ("preset", "mode"),
    [
        ("lift_to_drag", "lift_to_drag"),
        ("lift_max", "lift_max"),
        ("drag_min", "drag_min"),
        ("lift_to_drag_std_min", "lift_to_drag_std_min"),
        ("lift_std_min", "lift_std_min"),
        ("drag_std_min", "drag_std_min"),
        ("drag_min_lift_1pct", "drag_min_lift_constrained"),
    ],
)
def test_every_objective_preset_drives_warm_searches_and_repeatability(
    tmp_path: Path, preset: str, mode: str
) -> None:
    """Any reward preset is searched and repeated through its mean reward."""
    scored = _scored_folder(tmp_path)
    target = (
        ["reward.lift_constraint.target_mn=100"]
        if preset == "drag_min_lift_1pct"
        else []
    )
    search = build_run(
        _composed(
            "agent=ldmax_analysis",
            f"objective={preset}",
            f"agent.warm_start={scored}",
            *target,
        ),
        output_dir=str(tmp_path / "search"),
    )
    assert (
        search.process_configs[Agents.AGENT_0]["config"]["objective"]
        == "mean_reward"
    ), "Search the preset's episode reward"
    repeat = build_run(
        _composed(
            "agent=repeatability",
            f"objective={preset}",
            f"agent.beacon_run={scored}",
            *target,
        ),
        output_dir=str(tmp_path / "repeat"),
    )
    events = repeat.process_configs[Agents.AGENT_0]["config"]["events"]
    assert [steps[0][1] for steps in events.values()] == [
        -0.5
    ] * 7, "Repeat the trial with the highest recorded mean reward"
    for run in (search, repeat):
        assert (
            run.agents_config.agents[Agents.AGENT_0].reward_fn == mode
        ), f"Episodes are rewarded by the {preset} preset"


def test_a_warm_search_without_an_objective_keeps_exploring(
    tmp_path: Path,
) -> None:
    """agent.objective=null continues the novelty search from the trials."""
    search = build_run(
        _composed(
            "agent=ldmax_analysis",
            "agent.objective=null",
            f"agent.warm_start={_scored_folder(tmp_path)}",
        ),
        output_dir=str(tmp_path / "search"),
    )
    assert (
        search.process_configs[Agents.AGENT_0]["config"]["objective"] is None
    ), "No objective explores lift and drag"


def test_a_repeatability_test_needs_a_beacon_run(tmp_path: Path) -> None:
    """There is no pose to repeat without one."""
    with pytest.raises(ValueError, match="beacon_run"):
        build_run(_composed("agent=repeatability"), output_dir=str(tmp_path))


def test_repeatability_uses_normal_episodes_and_reset_stages(
    tmp_path: Path,
) -> None:
    """The selected pose is reached and settled before replay begins."""
    beacon_run = _beacon_folder(tmp_path)
    run = build_run(
        _composed(
            "agent=repeatability",
            f"agent.beacon_run={beacon_run}",
            "agent.max_episodes=3",
            "max_steps_per_episode=50",
            "reset_settle_s=0.5",
            "reference=null",
        ),
        output_dir=str(tmp_path / "run"),
    )
    agent = run.process_configs[Agents.AGENT_0]
    assert agent["launch_fn_name"] == "launch_replay_agent", "Reuse replay"
    assert run.store_locally, "The run uses the configured storage handler"
    assert run.env_config["max_episodes"] == 3, "Use the episode budget"
    assert run.env_config["max_steps_per_episode"] == 50, "Use episode length"
    reset = run.env_config["reset_spec"]
    assert reset[0][0][1].data["values"] == [0.0] * 7, "Return to neutral"
    assert reset[1][0][1].data == {"duration": 0.5}, "Rest at neutral"
    targets = [events[0][1] for events in agent["config"]["events"].values()]
    assert reset[2][0][1].data["values"] == targets, "Reach the replay pose"
    assert reset[2][0][1].data["wait"], "Await joint arrival"
    assert reset[3][0][1].data == {"duration": 0.5}, "Settle before the episode"


def test_replay_uses_the_experiments_propeller_configuration(
    tmp_path: Path,
) -> None:
    """Replay uses the same propeller settings as other agent presets."""
    beacon_run = _beacon_folder(tmp_path)

    run = build_run(
        _composed(
            "agent=repeatability",
            f"agent.beacon_run={beacon_run}",
            "propellers.prop_speeds_rpm=[-200,200]",
        ),
        output_dir=str(tmp_path / "run"),
    )

    propellers = run.process_configs[Nodes.PROPELLERS]["config"]
    assert propellers["max_actuation_speed"] == [
        200.0,
        200.0,
    ], f"Both propellers at 200 RPM, got {propellers}"
    first = run.env_config["reset_spec"][0]
    assert dict(first)[Nodes.PROPELLERS].data["values"] == [
        -1.0,
        1.0,
    ], "19 still turns backward and 22 forward"


def test_the_agent_is_scored_by_the_mode_and_the_run_says_so() -> None:
    """The mode reaches the agents' config and the W&B run's extras."""
    run = build_run(_composed("agent=static"), output_dir="out")

    assert (
        run.agents_config.agents[Agents.AGENT_0].reward_fn == "lift_to_drag"
    ), "agent0 must be scored by the run's mode"
    assert run.wandb_extras["agent"] == "static", "Log the selected agent"
    assert run.wandb_extras["mode"] == "lift_to_drag", "Log the reward mode"
    foil = ActuatorConfigKstx06Plus.from_config(
        run.process_configs[Nodes.FOIL]["config"]
    )
    assert run.wandb_extras["foil"] == {
        "on_overcurrent": foil.on_overcurrent,
        "max_overcurrent_trips": foil.max_overcurrent_trips,
        "max_angle_deg": foil.max_angle_deg,
        "offset_deg": foil.offset_deg,
        "max_displacement_deg": foil.max_displacement_deg,
        "wall_limit_mm": foil.wall_limit_mm,
        "wall_violation": foil.wall_violation,
    }, "Log the resolved actuator settings"


@pytest.mark.parametrize(
    ("overrides", "stored"),
    [(("storage.enabled=true",), True), (("storage.enabled=false",), False)],
    ids=["shipped", "off"],
)
def test_the_run_keeps_its_log_in_its_folder_unless_told_not_to(
    overrides: tuple[str, ...], stored: bool
) -> None:
    """With storage on, every event of the run goes to its log.jsonl."""
    run = build_run(_composed("agent=static", *overrides), output_dir="out")

    assert (
        run.store_locally is stored
    ), f"storage {overrides or 'as shipped'} must store: {stored}"


def test_the_runs_over_current_settings_reach_the_foil(
    tmp_path: Path,
) -> None:
    """Carrying on through trips: 2 a joint on the foil."""
    config = _composed(
        "agent=static",
        "+foil.on_overcurrent=continue",
        "+foil.max_overcurrent_trips=2",
    )

    run = build_run(config, output_dir=str(tmp_path))

    foil = run.process_configs[Nodes.FOIL]["config"]
    assert (foil["on_overcurrent"], foil["max_overcurrent_trips"]) == (
        "continue",
        2,
    ), f"The foil must carry on through 2 trips a joint, got {foil}"


def test_components_select_channels_over_local_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One experiment can put the foil and propellers on different buses."""
    local = tmp_path / "local.yaml"
    local.write_text(
        "kstx06plus:\n  channel: 4\n"
        "load_cell:\n  channel: 5\n"
        "myactuator:\n  channel: 6\n  detect_channel: true\n"
        "  read_timeout_ms: 25\n"
    )
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    config = _composed(
        "agent=beacon",
        "+foil.channel=0",
        "+load_cell.channel=0",
        "+propellers.actuator.channel=1",
        "+propellers.actuator.detect_channel=false",
    )

    run = build_run(config, output_dir=str(tmp_path))
    processes = run.process_configs
    assert [
        processes[node]["config"]["channel"]
        for node in (Nodes.FOIL, Nodes.LOADCELL, Nodes.PROPELLERS)
    ] == [0, 0, 1], "Component channels must override machine defaults"
    motors = processes[Nodes.PROPELLERS]["config"]
    assert motors["detect_channel"] is False, "Explicit detection override"
    assert motors["read_timeout_ms"] == 25, "Retain other local defaults"
    assert (
        motors["motor_ids"] == config["propellers"]["prop_ids"]
    ), "The selected layout must still supply the motor IDs"

    defaults = build_run(_composed("agent=beacon"), output_dir=str(tmp_path))
    assert [
        defaults.process_configs[node]["config"]["channel"]
        for node in (Nodes.FOIL, Nodes.LOADCELL, Nodes.PROPELLERS)
    ] == [4, 5, 6], "Without overrides, each component uses its local default"


@pytest.mark.parametrize("agent", ["beacon", "static"])
@pytest.mark.parametrize("limits", [10.0, [6.0, 7.0, 8.0, 9.0, 10.0, 6.0, 7.0]])
def test_joint_limits_reach_the_driver_and_run_metadata(
    tmp_path: Path, agent: str, limits: float | list[float]
) -> None:
    """Changing actuator limits preserves agent controls and records units."""
    config = _composed(f"agent={agent}")
    config["foil"]["max_angle_deg"] = limits
    run = build_run(config, output_dir=str(tmp_path))
    foil = run.process_configs[Nodes.FOIL]["config"]
    expected = tuple(limits) if isinstance(limits, list) else (limits,) * 7
    assert foil["max_angle_deg"] == limits, "Preserve actuator limits"
    agent_config = run.process_configs[Agents.AGENT_0]["config"]
    if agent == "static":
        assert agent_config["sine"]["bias"] == pytest.approx(
            config["agent"]["action"]
        ), "Static inputs must be independent of the actuator limits"
    assert (
        run.wandb_extras["foil"]["max_angle_deg"] == expected
    ), "Log the resolved limits"


@pytest.mark.parametrize("agent", ["beacon", "static", "ppo", "dreamer"])
@pytest.mark.parametrize(
    "settings",
    [
        {"max_angle_deg": 0.0},
        {"max_angle_deg": -1.0},
        {"max_angle_deg": math.nan},
        {"max_angle_deg": 10.5},
        {"wall_limit_mm": 0.0},
        {"wall_limit_mm": 40.0},
        {"on_overcurrent": "invalid"},
        {"on_overcurrent": True},
        {"max_overcurrent_trips": True},
        {"max_overcurrent_trips": 1.5},
        {"max_overcurrent_trips": 0},
    ],
)
def test_invalid_actuator_settings_are_refused_before_startup(
    agent: str, settings: dict[str, Any]
) -> None:
    """All agents reject invalid actuator settings before starting processes."""
    config = _composed(f"agent={agent}")
    config["foil"].update(settings)
    with pytest.raises(
        ValueError,
        match=r"max_angle_deg|wall_limit_mm|on_overcurrent|max_overcurrent_trips",
    ):
        build_run(config, output_dir="out")


@pytest.mark.parametrize(
    "filters", ["[]", "[{type:AverageFilter,parameters:{window_size:11}}]"]
)
def test_component_filter_override_replaces_the_machine_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filters: str
) -> None:
    """A run can replace or disable averaging without changing the defaults."""
    local = tmp_path / "local.yaml"
    local.write_text(
        "load_cell:\n  filter_configs:\n    - type: AverageFilter\n"
        "      parameters: {window_size: 7}\n"
    )
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    config = _composed(f"+load_cell.filter_configs={filters}")

    run = build_run(config, output_dir=str(tmp_path))

    assert (
        run.process_configs[Nodes.LOADCELL]["config"]["filter_configs"]
        == config["load_cell"]["filter_configs"]
    ), "A component override must replace the complete filter chain"
    assert load_shared_config("load_cell")["filter_configs"] == [
        {"type": "AverageFilter", "parameters": {"window_size": 7}}
    ], "Other components must retain the machine default"


# --------------------------------------------------------------------- #
# The whole run, in simulation
# --------------------------------------------------------------------- #
def _run_in_simulation(tmp_path: Path, *overrides: str) -> Path:
    """Run the experiment in simulation with W&B off; return its folder.

    Use shorter reset and episode settings for the integration checks.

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
        names = (
            "ENVIRONMENT",
            "FOIL",
            "LOADCELL",
            "PROPELLERS",
            "NETWORK_CAMERA",
            "AGENT_RPC",
        )
        env.update(
            {
                f"FLOWGAMES_{name}_PORT": str(port)
                for name, port in zip(
                    names, free_ports(len(names)), strict=True
                )
            }
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.foil_control.setup_v1.run",
                "reference.duration=0.1",
                *overrides,
                "reset_settle_s=0.5",
                f"max_steps_per_episode={_SIM_EPISODE_STEPS}",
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


def _logged_rewards(log: Path) -> dict[int, int]:
    """How many steps' rewards each episode logged to a run's log.jsonl.

    Args:
        log: The run folder's ``log.jsonl``.

    Returns:
        Episode number to the count of ``agent0/reward`` values.
    """
    counts: dict[int, int] = {}
    for line in log.read_text().splitlines():
        event = json.loads(line)
        scope = str(event.get("scope", ""))
        payload = event.get("payload")
        if (
            event.get("kind") == "metric"
            and scope.startswith("flowgames.episode")
            and scope.endswith(".agent0")
            and isinstance(payload, dict)
            and "agent0/reward" in payload
        ):
            episode = int(scope.split(".")[1].removeprefix("episode"))
            counts[episode] = counts.get(episode, 0) + 1
    return counts


@pytest.mark.integration
def test_a_run_without_wandb_keeps_every_steps_reward_in_its_folder(
    tmp_path: Path,
) -> None:
    """Nothing to sync: the agent's reward each step is in log.jsonl."""
    pytest.importorskip("neuralfoil")
    run_dir = _run_in_simulation(tmp_path, "agent=static")

    rewards = _logged_rewards(run_dir / "log.jsonl")
    assert rewards == {
        0: _SIM_EPISODE_STEPS,
        1: _SIM_EPISODE_STEPS,
    }, f"Both episodes must log every step's reward, got {rewards}"


@pytest.mark.integration
@pytest.mark.parametrize("action_mapping", ["independent", "sequential"])
def test_the_static_agent_run_reads_the_simulated_lift_to_drag(
    tmp_path: Path,
    action_mapping: str,
) -> None:
    """The settled reward matches the prediction for averaged noisy forces."""
    pytest.importorskip("neuralfoil")
    config = _composed("agent=static", "agent.max_episodes=2")
    expected = _noisy_mean_lift_to_drag(
        shape_forces(
            config["simulation"]["sim_params"],
            shape_payload(
                JointActionMap(
                    [5.0] * 7, action_mapping=action_mapping, wall_limit_mm=25.0
                )
                .decode(config["agent"]["action"])
                .tolist()
            ),
        )
    )
    run_dir = _run_in_simulation(
        tmp_path, "agent=static", f"+foil.action_mapping={action_mapping}"
    )

    records = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text().splitlines()
    ]
    for episode in range(2):
        rewards = [
            event["payload"]["agent0/reward"]
            for event in records
            if event["scope"] == f"flowgames.episode{episode}.agent0"
            and isinstance(event["payload"], dict)
            and "agent0/reward" in event["payload"]
        ]
        assert len(rewards) == _SIM_EPISODE_STEPS, "Record the whole episode"
        assert sum(rewards) / len(rewards) == pytest.approx(
            expected, abs=_SETTLED_TOLERANCE
        ), "The episode's measured reward matches the simulated forces"


@pytest.mark.integration
@pytest.mark.parametrize("action_mapping", ["independent", "sequential"])
def test_a_beacon_run_records_poses_and_boundary_data(
    tmp_path: Path,
    action_mapping: str,
) -> None:
    """A simulated BEACON run records each pose and writes boundary reports."""
    pytest.importorskip("neuralfoil")

    run_dir = _run_in_simulation(
        tmp_path,
        "agent=beacon",
        "agent.budget=4",
        "agent.init_size=3",
        f"+foil.action_mapping={action_mapping}",
    )

    records = [asdict(trial) for trial in read_trials(run_dir)]
    assert len(records) == 4, f"BEACON measures its 4 poses, got {records}"
    for record in records:
        scores = record["scores"]
        assert all(
            math.isfinite(scores[key])
            for key in ("lift_mn", "drag_mn", "lift_std_mn", "drag_std_mn")
        ), f"Every pose must be measured, got {scores}"
    assert (
        run_dir / "artifacts" / f"boundary_{len(records)}.json"
    ).exists(), "Goggles stores boundary data"
    assert (run_dir / "log.jsonl").is_file(), "Goggles stores run events"
    assert len(list((run_dir / "artifacts").glob("trial_*.json"))) == len(
        records
    ), "Goggles stores each trial"

    events = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text().splitlines()
    ]
    for episode, record in enumerate(records):
        episode_events = [
            e
            for e in events
            if e.get("scope") == f"flowgames.episode{episode}.agent0"
            and e.get("kind") == "metric"
        ]
        for index, output in enumerate(("lift_mn", "drag_mn")):
            readings = [
                value
                for event in episode_events
                for key, value in event["payload"].items()
                if key == f"agent0/loadcell.forces_{index}"
            ]
            assert (
                len(readings) == _SIM_EPISODE_STEPS
            ), "Score every recorded episode observation"
            assert record["scores"][output] == pytest.approx(
                sum(readings) / len(readings)
            ), "Trial scores must match the full episode log"
        controls = list(record["params"].values())
        angles = JointActionMap(
            [5.0] * 7, action_mapping=action_mapping, wall_limit_mm=25.0
        ).decode(controls)
        angles, _ = scale_into_wall(angles, 25.0)
        for index, angle in enumerate(angles):
            readings = [
                value
                for event in episode_events
                for key, value in event["payload"].items()
                if key == f"agent0/foil.joint_angles_{index}"
            ]
            assert readings[0] == pytest.approx(
                angle, abs=0.1
            ), "Reach the candidate before the first observation"
    scales = [
        value
        for event in events
        if event.get("kind") == "metric"
        and isinstance(event.get("payload"), dict)
        for key, value in event["payload"].items()
        if key.endswith("/wall_scale")
    ]
    assert scales, "The actuator must log scaling factors during episodes"
    if action_mapping == "sequential":
        assert all(
            value == 1.0 for value in scales
        ), "Sequential controls must produce feasible targets"
    else:
        assert all(
            0.0 < value <= 1.0 for value in scales
        ), "The receiver corrects independent targets when needed"


@pytest.mark.integration
def test_repeatability_records_whole_episodes_with_standard_storage(
    tmp_path: Path,
) -> None:
    """Replay a recorded pose and store raw forces and rewards per episode."""
    pytest.importorskip("neuralfoil")
    beacon_run = _beacon_folder(tmp_path)
    test_run = _run_in_simulation(
        tmp_path,
        "agent=repeatability",
        f"agent.beacon_run={beacon_run}",
        "agent.max_episodes=2",
    )
    assert _logged_rewards(test_run / "log.jsonl") == {
        0: _SIM_EPISODE_STEPS,
        1: _SIM_EPISODE_STEPS,
    }, "Store each episode's complete reward sequence"
    records = [
        json.loads(line)
        for line in (test_run / "log.jsonl").read_text().splitlines()
    ]
    for episode in range(2):
        raw = [
            event
            for event in records
            if event["scope"] == f"flowgames.episode{episode}.loadcell"
            and isinstance(event["payload"], dict)
            and "loadcell/raw_forces_mn_0" in event["payload"]
        ]
        assert len(raw) > _SIM_EPISODE_STEPS, "Record at the acquisition rate"
        assert all(
            "time" in event["extra.custom_step"] for event in raw
        ), "Preserve episode timestamps for analysis"


def test_repeatability_uses_configured_joint_limits(tmp_path: Path) -> None:
    """Replay keeps normalized inputs while the driver receives joint limits."""
    beacon_run = _beacon_folder(tmp_path)
    limits = [2, 3, 4, 5, 6, 7, 8]
    run = build_run(
        _composed(
            "agent=repeatability",
            f"agent.beacon_run={beacon_run}",
            "+foil.max_angle_deg=[2,3,4,5,6,7,8]",
        ),
        output_dir=str(tmp_path / "run"),
    )
    agent = run.process_configs[Agents.AGENT_0]["config"]
    assert (
        run.process_configs[Nodes.FOIL]["config"]["max_angle_deg"] == limits
    ), "Configure the actuator's per-joint limits"
    expected = agent["action"]
    assert [
        events[0][1] for events in agent["events"].values()
    ] == expected, "Replay the recorded normalized controls unchanged"
    assert (
        run.env_config["reset_spec"][3][0][1].data["values"] == expected
    ), "The reset reaches the same pose"


@pytest.mark.parametrize("simulated", ["true", "false"])
def test_objective_selection_keeps_the_foil_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simulated: str
) -> None:
    """Only the objective changes when selecting a lift-to-drag search."""
    monkeypatch.setenv("FLOWGAMES_SIM", simulated)
    novelty = build_run(_composed("agent=beacon"), output_dir=str(tmp_path))
    objective = build_run(
        _composed("agent=beacon", "agent.objective=lift_to_drag"),
        output_dir=str(tmp_path),
    )
    # Compare bound callback settings rather than partial-object identities.
    for run in (novelty, objective):
        for stage in run.env_config["reset_spec"]:
            if isinstance(stage, dict):
                continue
            for _, command in stage:
                if command.command == "data_collection":
                    callback = command.data["fn"]
                    command.data["fn"] = (
                        callback.func,
                        callback.args,
                        callback.keywords,
                    )
    assert (
        objective.env_config == novelty.env_config
    ), "Reuse reset, timing, actions and observations"
    for node in (Nodes.FOIL, Nodes.LOADCELL, Nodes.PROPELLERS):
        assert (
            objective.process_configs[node] == novelty.process_configs[node]
        ), "Reuse device configuration"
    agent = objective.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_beacon_agent"
    ), "Reuse the search agent"
    assert (
        agent["config"]["objective"] == "lift_to_drag"
    ), "Forward the selected objective"
    assert (
        "objective" not in agent["config"]["beacon"]
    ), "Objective selection belongs to the experiment"


def _reset_steps(run: Any) -> list[Any]:
    """Each reset stage's commands and their durations, for comparison."""
    return [
        (
            stage
            if isinstance(stage, dict)
            else [
                (node, cmd.command, cmd.data.get("duration"))
                for node, cmd in stage
            ]
        )
        for stage in run.env_config["reset_spec"]
    ]


def test_the_random_search_preset_draws_every_pose_at_random(
    tmp_path: Path,
) -> None:
    """agent=random_search: the novelty run's measurements without its model.

    All poses are uniform draws from the command grid: ``init_size`` follows
    the budget, so the model is never fitted. Reset, devices and agent are
    the novelty search's.
    """
    novelty = build_run(_composed("agent=beacon"), output_dir=str(tmp_path))
    random = build_run(
        _composed("agent=random_search"), output_dir=str(tmp_path)
    )

    agent = random.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_beacon_agent"
    ), "Reuse the search agent"
    solver = agent["config"]["beacon"]
    assert (
        solver["init_sampler"] == "grid_uniform"
    ), f"Draw poses uniformly from the grid, got {solver}"
    assert (
        solver["init_size"] == solver["budget"] == 500
    ), f"Every one of the 500 poses must be a random draw, got {solver}"
    assert agent["config"]["objective"] is None, "No objective: novelty's"
    assert random.env_config["max_episodes"] == 500, "One episode per pose"
    assert _reset_steps(random) == _reset_steps(novelty), "Reuse the reset"
    for node in (Nodes.FOIL, Nodes.LOADCELL, Nodes.PROPELLERS):
        assert (
            random.process_configs[node] == novelty.process_configs[node]
        ), "Reuse device configuration"

    smaller = build_run(
        _composed("agent=random_search", "agent.budget=100"),
        output_dir=str(tmp_path),
    ).process_configs[Agents.AGENT_0]["config"]["beacon"]
    assert (
        smaller["init_size"] == 100
    ), f"The draws follow a changed budget, got {smaller}"


def test_unknown_objective_fails_during_run_configuration(
    tmp_path: Path,
) -> None:
    """Reject typos before the launcher starts any devices."""
    with pytest.raises(ValueError, match="Unknown foil objective"):
        build_run(
            _composed("agent=beacon", "agent.objective=missing"),
            output_dir=str(tmp_path),
        )


@pytest.mark.integration
def test_objective_search_runs_through_the_simulated_channel(
    tmp_path: Path,
) -> None:
    """Run the documented agent through actuator, channel and load cell."""
    run_dir = _run_in_simulation(
        tmp_path,
        "agent=beacon",
        "agent.objective=lift_to_drag",
        "agent.budget=4",
        "agent.init_size=3",
        "agent.candidate_pool_size=100",
        "agent.gp_n_iter=5",
        "+simulation.sim_params.aero_model=constant",
        "+simulation.sim_params.cl=0.5",
        "+simulation.sim_params.cd=0.1",
    )
    records = [asdict(trial) for trial in read_trials(run_dir)]
    assert len(records) == 4, "Measure the complete search budget"
    assert (
        records[-1]["extra"]["acquisition_mode"] == "lift_to_drag"
    ), "Select using the objective"
    assert all(
        row["scores"]["drag_mn"] > 0 for row in records
    ), "Receive forces through the channel"
    _assert_progress_metrics(run_dir, "objective/lift_to_drag", len(records))


def test_an_ldmax_analysis_needs_a_warm_start(tmp_path: Path) -> None:
    """Require a source run for warm-start analysis."""
    with pytest.raises(ValueError, match="warm_start"):
        build_run(_composed("agent=ldmax_analysis"), output_dir=str(tmp_path))


def test_an_ldmax_analysis_runs_its_episodes_in_this_runs_folder(
    tmp_path: Path,
) -> None:
    """Warm-start episodes hold the previous pose through the reset."""
    warm = _beacon_folder(tmp_path)
    second = json.loads((warm / "trials.jsonl").read_text())
    second["trial_id"] = "beacon_0001"
    with (warm / "trials.jsonl").open("a") as f:
        f.write(json.dumps(second) + "\n")
    out = tmp_path / "2026-10-29_16-00-00"

    run = build_run(
        _composed(
            "agent=ldmax_analysis",
            f"agent.warm_start={warm}",
            "agent.budget=7",
            "max_steps_per_episode=11",
            "reset_settle_s=2.5",
        ),
        output_dir=str(out),
    )

    agent = run.process_configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_ldmax_analysis_agent"
    ), f"agent=ldmax_analysis must run the analysis, got {agent}"
    config = agent["config"]
    assert (config["artifacts_dir"], config["warm_start"]) == (
        str(out),
        str(warm),
    ), f"Its files go in the run's folder, from the warm start: {config}"
    assert (
        config["beacon"]["budget"] == 7
    ), "The budget must count new candidates"
    assert (
        run.env_config["max_episodes"],
        run.env_config["max_steps_per_episode"],
    ) == (7, 11), f"Unexpected episode settings {run.env_config}"
    first, candidate, settle = run.env_config["reset_spec"]
    assert Nodes.FOIL not in dict(
        first
    ), "Warm starts must move directly from the previous pose"
    assert candidate == {
        "from_agent": Agents.AGENT_0,
    }, "Reset must run the command steps supplied by the agent"
    ((_, sleep),) = settle
    assert sleep.data == {
        "duration": 2.5
    }, "Candidate settling must happen before the episode"
    assert run.training_run_name.startswith(
        "ldmax_analysis_foil_"
    ), f"The run is named after its agent, got {run.training_run_name}"


@pytest.mark.integration
def test_warm_start_search_runs_through_the_simulated_channel(
    tmp_path: Path,
) -> None:
    """Measure new candidates with normal episode storage and rewards."""
    warm = tmp_path / "earlier"
    warm.mkdir()
    records = [
        {
            "trial_id": f"earlier_{i}",
            "params": {f"action_{j}": float(i) / 10 for j in range(1, 8)},
            "scores": {"lift_mn": 10.0 + i, "drag_mn": 2.0},
            "extra": {},
        }
        for i in range(3)
    ]
    (warm / "trials.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )
    run_dir = _run_in_simulation(
        tmp_path,
        "agent=ldmax_analysis",
        f"agent.warm_start={warm}",
        "agent.budget=2",
        "agent.candidate_pool_size=100",
        "agent.gp_n_iter=5",
        "+simulation.sim_params.aero_model=constant",
        "+simulation.sim_params.cl=0.5",
        "+simulation.sim_params.cd=0.1",
    )
    trials = [asdict(trial) for trial in read_trials(run_dir)]
    assert len(trials) == 2, "Measure the new candidate budget"
    for trial in trials:
        assert (
            trial["extra"]["acquisition_mode"] == "lift_to_drag"
        ), "Select from the fitted model"
        assert (
            trial["scores"]["n_readings"] == _SIM_EPISODE_STEPS
        ), "Score every episode observation, including reset's first sample"
        assert trial["scores"]["mean_reward"] == pytest.approx(
            trial["scores"]["lift_to_drag"]
        ), "Score the same observations as the environment"
    _assert_progress_metrics(run_dir, "objective/lift_to_drag", len(trials))


def test_a_run_has_no_camera_unless_it_asks(tmp_path: Path) -> None:
    """Off by default: no camera process, command topic or network node."""
    run = build_run(_composed("agent=static"), output_dir=str(tmp_path))

    assert Nodes.NETWORK_CAMERA not in run.process_configs, "No camera process"
    assert (
        Nodes.NETWORK_CAMERA not in run.env_config["command_topics"]
    ), "Nothing to command"
    assert (
        Nodes.NETWORK_CAMERA not in run.network_config.nodes
    ), "No camera node"


@pytest.mark.parametrize("mode", ["image", "video"])
def test_network_camera_mode_runs_the_recording_node(
    tmp_path: Path, mode: str
) -> None:
    """network_camera.mode: its node, its commands, its media in the run.

    30 s into each episode by default; a video's clips into the run's
    videos/network_camera.
    """
    out = tmp_path / "2026-10-30_17-00-00"

    run = build_run(
        _composed("agent=static", f"network_camera.mode={mode}"),
        output_dir=str(out),
    )

    network_camera = run.process_configs[Nodes.NETWORK_CAMERA]
    assert (
        network_camera["launch_fn_name"] == "launch_recording"
    ), f"{network_camera}"
    assert network_camera["config"] == load_network_recording_config(
        mode=mode,
        capture_at_s=30.0,
        video_dir=str(out / "videos" / "network_camera"),
    ), f"Got {network_camera['config']}"
    assert (
        run.env_config["command_topics"].get(Nodes.NETWORK_CAMERA)
        == Topics.NETWORK_CAMERA_CMD
    ), "The environment commands the camera"
    assert (
        Nodes.NETWORK_CAMERA in run.network_config.nodes
    ), "The camera is a node"


def test_an_unknown_camera_mode_is_refused(tmp_path: Path) -> None:
    """none, image or video: anything else is named, before a run starts."""
    with pytest.raises(ValueError, match=r"camera\.mode"):
        build_run(
            _composed("agent=static", "network_camera.mode=photo"),
            output_dir=str(tmp_path),
        )


def test_image_mode_needs_the_runs_storage(tmp_path: Path) -> None:
    """The images are kept by the run's storage: without it, refused."""
    with pytest.raises(ValueError, match=r"storage\.enabled"):
        build_run(
            _composed(
                "agent=static",
                "network_camera.mode=image",
                "storage.enabled=false",
            ),
            output_dir=str(tmp_path),
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "folder", "extension"),
    [
        ("image", "images", "jpg"),
        ("video", "videos", "mp4"),
    ],
)
def test_a_run_keeps_a_recording_of_each_episode(
    tmp_path: Path,
    mode: str,
    folder: str,
    extension: str,
) -> None:
    """The independent recorder stores an artifact for each foil episode."""
    pytest.importorskip("neuralfoil")

    run_dir = _run_in_simulation(
        tmp_path,
        "agent=static",
        f"network_camera.mode={mode}",
        "network_camera.capture_at_s=2",
    )

    artifacts = sorted((run_dir / folder / "network_camera").iterdir())
    assert [path.name for path in artifacts] == [
        f"0000.{extension}",
        f"0001.{extension}",
    ], "Save one artifact per episode and clean temporary sources"
    assert all(
        path.stat().st_size > 0 for path in artifacts
    ), "Keep completed artifacts"


def test_camera_settings_are_overridden_per_component(tmp_path: Path) -> None:
    """The selected camera and its rate come from the component config."""
    config = _composed(
        "network_camera.mode=image",
        "+network_camera.camera_config.url=srt://camera-b:8500",
        "+network_camera.camera_config.frame_rate=3",
    )
    network_camera = build_run(
        config, output_dir=str(tmp_path)
    ).process_configs[Nodes.NETWORK_CAMERA]["config"]
    assert (
        network_camera["camera_config"]["url"] == "srt://camera-b:8500"
    ), "Component URL reaches the device"
    assert (
        network_camera["camera_config"]["frame_rate"] == 3
    ), "Capture scheduling follows the configured frame rate"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("topic", "width"),
    [(Topics.LOADCELL_FORCES, 2), (Topics.FOIL_JOINT_ANGLES, 7)],
)
def test_neutral_reference_uses_standard_run_storage(
    tmp_path: Path,
    topic: str,
    width: int,
) -> None:
    """Record a settled neutral reference before each episode."""
    run = _run_in_simulation(
        tmp_path,
        "agent=static",
        "reference.duration=0.2",
        f"reference.topic={topic}",
    )
    events = [
        json.loads(line)
        for line in (run / "log.jsonl").read_text().splitlines()
    ]
    references = [
        (key, value)
        for event in events
        if event.get("kind") == "metric"
        for key, value in event["payload"].items()
        if f"{topic}_reference_" in key
    ]
    assert len(references) == 2 * width, "Record every component once per reset"
    for component in range(width):
        values = [
            value
            for key, value in references
            if key.endswith(f"_reference_{component}")
        ]
        assert len(values) == 2, "Retain one component mean per episode"
        assert np.isfinite(values).all(), "Store finite reference means"


def test_static_reset_settles_at_each_pose(tmp_path: Path) -> None:
    """Use the configured settling duration at neutral and the agent pose."""
    run = build_run(
        _composed("agent=static", "reset_settle_s=5", "reference=null"),
        output_dir=str(tmp_path),
    )
    reset = run.env_config["reset_spec"]
    assert reset[0][0][1].data["values"] == [0.0] * 7, "Reach neutral first"
    assert reset[1][0][1].data == {"duration": 5.0}, "Preserve neutral rest"
    assert reset[2] == {"from_agent": Agents.AGENT_0}, "Then insert agent steps"
    assert reset[3][0][1].command == "sleep", "Settle at the evaluation pose"
    assert reset[3][0][1].data == {"duration": 5.0}, "Use the same pose wait"


def _assert_progress_metrics(run_dir: Path, metric: str, count: int) -> None:
    """The standard run log stores one scalar per completed trial."""
    events = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text().splitlines()
    ]
    steps = [
        event["step"] for event in events if metric in event.get("payload", {})
    ]
    assert steps == list(
        range(1, count + 1)
    ), "Every completed trial has a scalar progress event"


@pytest.mark.parametrize("agent_name", ["beacon", "static", "ppo"])
def test_fluctuation_reward_uses_existing_agents_without_log_readback(
    tmp_path: Path, agent_name: str
) -> None:
    """Hydra changes the reward while preserving each agent's configuration."""
    overrides = [f"agent={agent_name}", "storage.enabled=false"]
    if agent_name == "beacon":
        overrides.append("agent.objective=mean_reward")
    normal = build_run(_composed(*overrides), output_dir=str(tmp_path))
    spread = build_run(
        _composed(*overrides, "mode=lift_to_drag_std_min"),
        output_dir=str(tmp_path),
    )
    assert (
        spread.process_configs == normal.process_configs
    ), "Reward selection does not introduce another agent or process"
    assert spread.agents_config.agents[Agents.AGENT_0].reward_fn == (
        "lift_to_drag_std_min"
    ), "The environment computes the selected reward"
    assert not spread.store_locally, "Scoring does not require saved logs"


@pytest.mark.integration
@pytest.mark.parametrize(
    "mode",
    [
        "lift_to_drag_std_min",
        "lift_std_min",
        "drag_std_min",
        "drag_min_lift_constrained",
    ],
)
def test_reward_search_runs_in_simulation(tmp_path: Path, mode: str) -> None:
    """BEACON optimizes the environment's fluctuations or constrained drag."""
    pytest.importorskip("neuralfoil")
    overrides = (
        ["objective=drag_min_lift_1pct", "reward.lift_constraint.target_mn=100"]
        if mode == "drag_min_lift_constrained"
        else [f"objective={mode}"]
    )
    run_dir = _run_in_simulation(
        tmp_path,
        "agent=beacon",
        *overrides,
        "action=project",
        "reward.average_readings=3",
        "reward.window_readings=7",
        "agent.budget=3",
        "agent.init_size=2",
        "agent.candidate_pool_size=100",
        "agent.gp_n_iter=5",
    )
    records = [asdict(trial) for trial in read_trials(run_dir)]
    rewards: dict[int, list[float]] = {}
    for line in (run_dir / "log.jsonl").read_text().splitlines():
        event = json.loads(line)
        if "agent0/reward" in event.get("payload", {}):
            episode = int(event["scope"].split(".")[1].removeprefix("episode"))
            rewards.setdefault(episode, []).append(
                event["payload"]["agent0/reward"]
            )
    assert len(records) == 3, "Evaluate the configured number of poses"
    for episode, record in enumerate(records):
        values = rewards[episode]
        assert len(values) == _SIM_EPISODE_STEPS, "Score the complete episode"
        if mode != "drag_min_lift_constrained":
            assert values[0] == 0.0, "Filter history restarts at each new pose"
        assert record["scores"]["mean_reward"] == pytest.approx(
            np.mean(values)
        ), "The solver uses the exact rewards delivered by the environment"
        assert (
            record["scores"]["mean_reward"] < 0
        ), "Fluctuations and drag with a soft lift constraint are penalized"
    assert (
        records[-1]["extra"]["acquisition_mode"] == "mean_reward"
    ), "Use reward acquisition after the initial two candidates"
    _assert_progress_metrics(run_dir, "scores/mean_reward", len(records))


@pytest.mark.integration
def test_replay_preset_runs_saved_sequence_in_simulation(
    tmp_path: Path,
) -> None:
    """Replay saved controls through resets, actuator mapping and rewards."""
    trajectory = tmp_path / "actions.npz"
    np.savez(
        trajectory,
        allow_pickle=False,
        **{f"action_{i}": [0.1, -0.1] for i in range(1, 8)},
    )
    run_dir = _run_in_simulation(
        tmp_path,
        "agent=replay",
        f"agent.trajectory_path={trajectory}",
        "agent.rate_hz=2",
        "objective=drag_min",
        "action=scale",
        "+simulation.sim_params.aero_model=constant",
        "+simulation.sim_params.cl=0.5",
        "+simulation.sim_params.cd=0.1",
    )
    assert _logged_rewards(run_dir / "log.jsonl") == {
        0: _SIM_EPISODE_STEPS,
        1: _SIM_EPISODE_STEPS,
    }, "Replay must complete and record both episodes"
    rewards = [
        event["payload"]["agent0/reward"]
        for line in (run_dir / "log.jsonl").read_text().splitlines()
        if "agent0/reward" in (event := json.loads(line)).get("payload", {})
    ]
    assert all(
        value < 0 for value in rewards
    ), "Minimize measured positive drag"


@pytest.mark.parametrize("field", ["average_readings", "window_readings"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true", "null"])
def test_reward_windows_are_validated_before_startup(
    tmp_path: Path, field: str, value: str
) -> None:
    """Invalid Hydra window overrides fail before spawning the environment."""
    with pytest.raises(ValueError, match=rf"reward\.{field}"):
        build_run(
            _composed("mode=lift_to_drag_std_min", f"reward.{field}={value}"),
            output_dir=str(tmp_path),
        )


def test_runs_keep_their_own_reward_window_settings(tmp_path: Path) -> None:
    """A later Hydra run cannot replace the previous run's reward settings."""
    runs = [
        build_run(
            _composed(
                "mode=lift_to_drag_std_min",
                f"reward.average_readings={average}",
                "reward.window_readings=2",
            ),
            output_dir=str(tmp_path / str(average)),
        )
        for average in (1, 2)
    ]
    for run, expected in zip(runs, (-2.0, -1.0), strict=True):
        state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
        reward = run.reward_fns[
            run.agents_config.agents[Agents.AGENT_0].reward_fn
        ]
        for lift in (0.0, 4.0):
            state = state.update_latest_measure(
                Topics.LOADCELL_FORCES, [lift, 1.0]
            )
            spread = reward(state)
            state = state.update_agent(
                Agents.AGENT_0, observation=dict(state.latest_measurements)
            )
        assert spread == pytest.approx(
            expected
        ), "Each environment receives the filter windows from its own run"


@pytest.mark.parametrize("action_mapping", ["independent", "sequential"])
@pytest.mark.parametrize("agent_type", ["static", "repeatability"])
def test_static_and_replay_keep_normalized_inputs_in_both_modes(
    tmp_path: Path, agent_type: str, action_mapping: str
) -> None:
    """Reset movement and episode actions reach the same physical pose."""
    overrides = [
        f"agent={agent_type}",
        f"+foil.action_mapping={action_mapping}",
    ]
    if agent_type == "repeatability":
        overrides.append(f"agent.beacon_run={_beacon_folder(tmp_path)}")
    run = build_run(_composed(*overrides), output_dir=str(tmp_path / "run"))
    agent = run.process_configs[Agents.AGENT_0]["config"]
    if agent_type == "static":
        reset_action = agent["reset_options"]["reset_steps"][0][0][1].data[
            "values"
        ]
        episode_action = agent["sine"]["bias"]
    else:
        reset_action = run.env_config["reset_spec"][3][0][1].data["values"]
        episode_action = [events[0][1] for events in agent["events"].values()]
    np.testing.assert_allclose(reset_action, agent["action"], atol=1e-8)
    np.testing.assert_allclose(episode_action, agent["action"], atol=1e-8)


@pytest.mark.parametrize("method", ["scale", "project"])
def test_wall_violation_method_reaches_the_actuator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """The experiment preserves the actuator's configured correction method."""
    local = tmp_path / "local.yaml"
    local.write_text(f"kstx06plus:\n  wall_violation: {method}\n")
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))

    run = build_run(_composed("agent=static"), output_dir=str(tmp_path))

    assert (
        run.process_configs[Nodes.FOIL]["config"]["wall_violation"] == method
    ), "The node must receive the selected correction method"


@pytest.mark.parametrize("method", ["scale", "project"])
def test_component_wall_violation_overrides_machine_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Each foil component can select its own correction method."""
    local = tmp_path / "local.yaml"
    local.write_text("kstx06plus:\n  wall_violation: scale\n")
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(local))
    run = build_run(
        _composed("agent=static", f"+foil.wall_violation={method}"),
        output_dir=str(tmp_path),
    )
    assert (
        run.process_configs[Nodes.FOIL]["config"]["wall_violation"] == method
    ), "Component setting takes precedence"


@pytest.mark.parametrize("mode", ["lift_to_drag_std", "lift_to_drag_windowed"])
def test_removed_reward_modes_fail_before_startup(
    tmp_path: Path, mode: str
) -> None:
    """Reject removed objectives without mapping them to another reward."""
    with pytest.raises(ValueError, match=f"Unknown foil reward mode {mode!r}"):
        build_run(_composed(f"mode={mode}"), output_dir=str(tmp_path))


@pytest.mark.integration
@pytest.mark.parametrize("subtract_initial", [False, True])
def test_mean_lift_to_drag_return_matches_final_estimate_in_simulation(
    tmp_path: Path,
    subtract_initial: bool,
) -> None:
    """Warmup precedes each episode and the first action receives credit."""
    min_drag_mn = 100.0
    min_readings = 30
    run_dir = _run_in_simulation(
        tmp_path,
        "agent=static",
        "agent.max_episodes=2",
        "objective=mean_lift_to_drag",
        f"reward.mean_lift_to_drag.min_readings={min_readings}",
        f"reward.mean_lift_to_drag.min_drag_mn={min_drag_mn}",
        f"reward.mean_lift_to_drag.subtract_initial_potential={str(subtract_initial).lower()}",
        "+simulation.sim_params.aero_model=constant",
        "+simulation.sim_params.cl=0.5",
        "+simulation.sim_params.cd=0.1",
    )
    metrics: dict[int, dict[str, list[float]]] = {}
    references: list[list[float]] = [[], []]
    for line in (run_dir / "log.jsonl").read_text().splitlines():
        event = json.loads(line)
        scope = event.get("scope", "")
        payload = event.get("payload")
        if event.get("kind") != "metric" or not isinstance(payload, dict):
            continue
        for component in range(2):
            key = f"data_collection/loadcell.forces_reference_{component}"
            if key in payload:
                references[component].append(payload[key])
        if not (
            scope.startswith("flowgames.episode") and scope.endswith(".agent0")
        ):
            continue
        episode = int(scope.split(".")[1].removeprefix("episode"))
        values = metrics.setdefault(episode, {})
        for key, value in payload.items():
            values.setdefault(key, []).append(value)
    assert set(metrics) == {0, 1}, "Both episodes must complete"
    assert all(
        len(component) == 2 for component in references
    ), "Collect fresh neutral lift and drag before each episode"
    previous_count: float | None = None
    for episode, values in metrics.items():
        rewards = values["agent0/reward"]
        lift = values["agent0/loadcell.force_mean_0"]
        drag = values["agent0/loadcell.force_mean_1"]
        count = values["agent0/loadcell.force_mean_2"]
        assert (
            len(rewards) == _SIM_EPISODE_STEPS
        ), "Record every reward delivery"
        assert (
            rewards[0] == 0
        ), "The reset sample must not consume reward credit"
        assert (
            count[0] >= min_readings
        ), "Warmup must be complete before the reset observation"
        assert count[-1] > count[0], "Episode samples extend the warmup means"
        if previous_count is not None:
            assert (
                count[0] < previous_count
            ), "A new episode must discard the previous episode's history"
        previous_count = count[-1]
        initial = (
            references[0][episode] / max(references[1][episode], min_drag_mn)
            if subtract_initial
            else 0.0
        )
        assert (
            max(drag[-1], references[1][episode]) < min_drag_mn
        ), "Exercise the floor for both episode and neutral drag"
        assert rewards[1] == pytest.approx(
            lift[1] / max(drag[1], min_drag_mn) - initial
        ), "The first action earns its full potential without warmup delay"
        assert sum(rewards) == pytest.approx(
            lift[-1] / max(drag[-1], min_drag_mn) - initial
        ), "The return must equal the final ratio minus its chosen offset"
        assert lift[-1] / drag[-1] == pytest.approx(
            5.0, abs=0.1
        ), "The ratio agrees with the constant simulated lift/drag coefficients"
        assert values["agent0/cumulative_reward"][-1] == pytest.approx(
            sum(rewards)
        ), "Use the cumulative reward to report the episode force ratio"
