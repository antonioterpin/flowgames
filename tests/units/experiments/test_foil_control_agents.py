"""Tests for foil-control agent configuration and rewards.

Check shared observations and actions, PPO and Dreamer training settings,
reward calculation, launcher selection and shipped presets. BEACON tests
cover the shared interface, pose timing and default search settings.

"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import optimum, repeatability
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_ppo_agent_config,
    build_repeatability_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import reward_fns
from experiments.replay.shared.agents.replay import launch_replay_agent
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
from flowgames.environment.state import FlowGamesEnvironmentState

_PROPELLERS = build_motor_layout(
    prop_ids=[19, 22],
    prop_speeds_rpm=[-300.0, 300.0],
    cylinder_ids=[],
    cylinder_max_rpm=0.0,
)


def _ppo(**overrides: Any) -> dict[str, Any]:
    """PPO's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "obs_polling_freq": 90.0,
        "max_episodes": 4,
        "max_steps_per_episode": 300,
        "train_epochs_per_episode": 10,
        "train_batch_size": 64,
        "model_save_path": "run/model",
    }
    return build_ppo_agent_config(**{**settings, **overrides})


def _dreamer(**overrides: Any) -> dict[str, Any]:
    """Dreamer's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "obs_polling_freq": 90.0,
        "max_episodes": 4,
        "max_steps_per_episode": 300,
        "model_save_path": "run/model",
        "logdir": "run/logs",
        "dreamer_configs": ["flowgames", "size25m"],
    }
    return build_dreamer_agent_config(**{**settings, **overrides})


def _beacon(**overrides: Any) -> dict[str, Any]:
    """Build a BEACON agent configuration with test defaults."""
    settings: dict[str, Any] = {
        "obs_polling_freq": 90.0,
        "settle_s": 5.0,
        "window_s": 10.0,
        "sample_hz": 30.0,
        "foil_config": load_shared_config("kstx06plus"),
        "artifacts_dir": "run",
        "beacon": {"budget": 4, "init_size": 3, "seed": 2},
    }
    return build_beacon_agent_config(**{**settings, **overrides})


def _state(forces: Any) -> FlowGamesEnvironmentState:
    """An environment state whose latest forces are ``forces``."""
    measurements = {} if forces is None else {Topics.LOADCELL_FORCES: forces}
    return FlowGamesEnvironmentState(
        agents={}, latest_measurements=measurements
    )


def _composed(*overrides: str) -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


def _resolved_dreamer(agent: dict[str, Any]) -> Any:
    """The Dreamer config the shared agent resolves from a preset."""
    from experiments.shared.agents.dreamer import (  # noqa: PLC0415 - imports the DreamerV3 fork
        runner,
    )

    return runner.build_config(
        {
            "dreamer_configs": agent["dreamer_configs"],
            "dreamer_overrides": agent["dreamer_overrides"],
            "logdir": "run/logs",
        }
    )


# --------------------------------------------------------------------- #
# What the agent sees and does
# --------------------------------------------------------------------- #
def test_the_agent_sees_the_joint_angles_and_the_forces() -> None:
    """One agent, scored by the run's mode; no previous action."""
    config = build_agents_config("lift_to_drag")

    assert set(config.agents) == {
        Agents.AGENT_0
    }, f"The run has one agent, got {set(config.agents)}"
    agent = config.agents[Agents.AGENT_0]
    assert agent.obs_spec == [
        Topics.FOIL_JOINT_ANGLES,
        Topics.LOADCELL_FORCES,
    ], f"The agent sees the joint angles and the forces, got {agent.obs_spec}"
    assert (
        agent.reward_fn == "lift_to_drag"
    ), f"The agent is scored by the run's mode, got {agent.reward_fn}"


def test_the_agent_commands_the_7_joint_targets() -> None:
    """7 angles and 2 forces in; 7 targets in [-1, 1] out, on the foil's."""
    wrapper = _ppo()["env_wrapper_config"]

    assert (wrapper["agent_id"], wrapper["env_node_name"]) == (
        Agents.AGENT_0,
        Nodes.ENV,
    ), f"The wrapper must speak for agent0 to the environment, got {wrapper}"
    assert wrapper["obs_shapes"] == {
        Topics.FOIL_JOINT_ANGLES: (7,),
        Topics.LOADCELL_FORCES: (2,),
    }, f"The observation is 7 angles and 2 forces, got {wrapper['obs_shapes']}"
    assert list(wrapper["obs_shapes"]) == (
        build_agents_config("lift_to_drag").agents[Agents.AGENT_0].obs_spec
    ), "The agent and the environment must agree on the observed topics"
    assert wrapper["action_descriptions"] == {
        Topics.FOIL_TARGET_ANGLES: {"type": "continuous", "size": 7}
    }, f"The action is 7 joint targets, got {wrapper['action_descriptions']}"


def test_ppo_trains_on_whole_episodes_for_the_runs_length() -> None:
    """Total timesteps are episodes x steps; the rest passes through."""
    config = _ppo(
        max_episodes=5,
        train_epochs_per_episode=7,
        train_batch_size=32,
        model_load_path="old/model",
        eval_only=True,
    )

    expected = {
        "total_timesteps": 5 * 300,
        "train_epochs_per_episode": 7,
        "train_batch_size": 32,
        "policy": "MlpPolicy",
        "model_save_path": "run/model",
        "model_load_path": "old/model",
        "eval_only": True,
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


def test_dreamer_sees_and_commands_what_ppo_does() -> None:
    """One bridge for every learner: same observation, same action."""
    assert (
        _dreamer()["env_wrapper_config"] == _ppo()["env_wrapper_config"]
    ), "Dreamer must see and command exactly what PPO does"


def test_dreamer_trains_on_whole_episodes_for_the_runs_length() -> None:
    """Steps are episodes x steps; checkpoints only at episode boundaries."""
    config = _dreamer(
        max_episodes=5,
        dreamer_configs=["flowgames", "size1m"],
        dreamer_overrides={"jax": {"platform": "cpu"}},
        model_load_path="old/ckpt",
    )

    expected = {
        "total_timesteps": 5 * 300,
        "steps": 5 * 300,
        "save_every": 0,
        "verbose": 1,
        "model_save_path": "run/model",
        "logdir": "run/logs",
        "dreamer_configs": ["flowgames", "size1m"],
        "dreamer_overrides": {"jax": {"platform": "cpu"}},
        "model_load_path": "old/ckpt",
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


def test_dreamers_config_passes_the_shared_agents_checks() -> None:
    """The shared Dreamer launcher accepts the foil's config as built."""
    from experiments.shared.agents.dreamer.utils import (  # noqa: PLC0415 - imports the DreamerV3 fork
        input_checks,
    )

    input_checks(_dreamer())
    input_checks(_dreamer(dreamer_overrides={"jax": {"platform": "cpu"}}))


def test_beacon_sees_and_commands_what_ppo_does() -> None:
    """BEACON and PPO use the same observation and action configuration."""
    assert (
        _beacon()["env_wrapper_config"] == _ppo()["env_wrapper_config"]
    ), "BEACON must see and command exactly what PPO does"


@pytest.mark.parametrize(
    "overrides",
    [
        {"sample_hz": 0},
        {"sample_hz": float("nan")},
        {"settle_s": -1},
        {"window_s": 0},
        {"window_s": 0.001},
        {"obs_polling_freq": -1},
    ],
)
def test_beacon_rejects_invalid_timing(overrides: dict[str, float]) -> None:
    """Reject timing that cannot produce a valid force-averaging window."""
    with pytest.raises(ValueError, match=r"timing|window_s|obs_polling_freq"):
        _beacon(**overrides)


def test_beacon_holds_each_pose_for_its_settle_then_its_window() -> None:
    """At 30 Hz, the 5 s and 10 s durations become 150 and 300 steps."""
    config = _beacon()

    expected = {
        "settle_steps": 150,
        "window_steps": 300,
        "forces_topic": Topics.LOADCELL_FORCES,
        "foil": load_shared_config("kstx06plus"),
        "artifacts_dir": "run",
        "beacon": {"budget": 4, "init_size": 3, "seed": 2},
        "raw_log_path": None,
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


def test_beacon_reads_the_load_cells_raw_log_when_given_one() -> None:
    """Every reading of a window, from the raw log the run names."""
    config = _beacon(raw_log_path="run/loadcell_raw/log.jsonl")

    assert (
        config["raw_log_path"] == "run/loadcell_raw/log.jsonl"
    ), f"BEACON must carry the run's raw log, got {config}"


def test_beacon_searches_the_joint_range_it_is_given() -> None:
    """The run's joint range reaches BEACON, which boxes and scales by it."""
    assert (
        _beacon(
            foil_config={
                **load_shared_config("kstx06plus"),
                "max_angle_deg": 10.0,
            }
        )["foil"]["max_angle_deg"]
        == 10.0
    ), "BEACON must carry the run's joint range"


# --------------------------------------------------------------------- #
# The reward
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "forces",
    [[159.0, 9.9], [-1.4, 9.8], np.array([50.0, 0.4])],
    ids=["optimum", "neutral", "drag-floored"],
)
def test_the_reward_is_the_optimums_lift_to_drag(forces: Any) -> None:
    """The reward and the known answer agree on what lift over drag is."""
    lift, drag = (float(force) for force in forces)

    reward = reward_fns["lift_to_drag"](_state(forces))

    assert reward == optimum.lift_to_drag(
        lift, drag
    ), f"Forces {forces} must score {optimum.lift_to_drag(lift, drag)}"


def test_the_reward_floors_drag_at_1_mn() -> None:
    """A near-zero drag must not blow the reward up."""
    reward = reward_fns["lift_to_drag"](_state([50.0, 0.4]))

    assert reward == 50.0, f"Drag below 1 mN counts as 1 mN, got {reward}"


@pytest.mark.parametrize(
    "forces",
    [None, [math.nan, 9.9], [159.0, math.nan], [math.inf, 9.9]],
    ids=["missing", "lift-nan", "drag-nan", "lift-inf"],
)
def test_the_reward_refuses_a_step_without_finite_forces(forces: Any) -> None:
    """A broken chain stops the run rather than training PPO on NaN."""
    with pytest.raises(ValueError, match="forces"):
        reward_fns["lift_to_drag"](_state(forces))


# --------------------------------------------------------------------- #
# The agent's process
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("agent_type", "launcher"),
    [
        ("ppo", "launch_ppo_agent"),
        ("dreamer", "launch_dreamer_agent"),
        ("beacon", "launch_beacon_agent"),
    ],
)
def test_the_agent_launches_through_its_registered_launcher(
    agent_type: str, launcher: str
) -> None:
    """agent0 runs its type's agent with the config it is given."""
    config = {"ppo": _ppo, "dreamer": _dreamer, "beacon": _beacon}[agent_type]()

    process = build_process_configs(
        agent_type=agent_type,
        agent_config=config,
        propellers=_PROPELLERS,
    )[Agents.AGENT_0]

    assert process == {
        "type": "agent",
        "launch_fn_name": launcher,
        "config": config,
    }, f"agent0 must launch {agent_type} on its config, got {process}"
    assert callable(
        launcher_fns.get(launcher)
    ), f"{agent_type}'s launcher must be registered"


def test_dreamer_is_imported_only_when_launched() -> None:
    """Building a run's launchers must not load the DreamerV3 fork."""
    probe = (
        "import sys\n"
        "import experiments.foil_control.setup_v1.launcher_fns\n"
        "print(sorted({'dreamerv3', 'embodied'} & set(sys.modules)))\n"
    )

    loaded = (
        subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )

    assert loaded == "[]", f"The fork must load only at launch, got {loaded}"


def test_an_unknown_agent_type_is_refused() -> None:
    """Only the agents the experiment builds can run."""
    with pytest.raises(ValueError, match="sac"):
        build_process_configs(
            agent_type="sac",
            agent_config=_ppo(),
            propellers=_PROPELLERS,
        )


# --------------------------------------------------------------------- #
# The shipped config
# --------------------------------------------------------------------- #
def test_the_shipped_config_trains_ppo_on_a_known_mode() -> None:
    """agent=ppo by default, and the mode names a registered reward."""
    config = _composed()

    assert (
        config["mode"] in reward_fns
    ), f"mode {config['mode']!r} must name a reward in {sorted(reward_fns)}"
    expected = {
        "type": "ppo",
        "max_episodes": 100,
        "train_epochs_per_episode": 10,
        "train_batch_size": 64,
        "load_model": None,
        "eval": False,
    }
    assert (
        config["agent"] == expected
    ), f"The PPO preset must be {expected}, got {config['agent']}"


def test_the_dreamer_preset_runs_the_shared_defaults() -> None:
    """agent=dreamer: 50 episodes, policy on GPU 0, training on GPU 1."""
    agent = _composed("agent=dreamer")["agent"]

    expected = {
        "type": "dreamer",
        "max_episodes": 50,
        "dreamer_configs": ["flowgames", "size25m"],
        "dreamer_overrides": {},
        "load_model": None,
    }
    assert agent == expected, f"The preset must be {expected}, got {agent}"
    jax = _resolved_dreamer(agent).jax
    assert (
        jax.platform,
        list(jax.policy_devices),
        list(jax.train_devices),
    ) == (
        "cuda",
        [0],
        [1],
    ), f"Dreamer must run on two GPUs by default, got {jax}"


def test_the_dreamer_cpu_preset_runs_on_the_cpu() -> None:
    """agent=dreamer_cpu: the same run, on one CPU device, a small model."""
    agent = _composed("agent=dreamer_cpu")["agent"]

    assert (agent["type"], agent["max_episodes"], agent["load_model"]) == (
        "dreamer",
        50,
        None,
    ), f"The CPU preset must be Dreamer's preset otherwise, got {agent}"
    assert agent["dreamer_configs"] == [
        "flowgames",
        "size1m",
    ], f"The CPU preset must use the smallest model, got {agent}"
    config = _resolved_dreamer(agent)
    assert (
        config.jax.platform,
        list(config.jax.policy_devices),
        list(config.jax.train_devices),
    ) == (
        "cpu",
        [0],
        [0],
    ), f"The CPU preset must put everything on the CPU, got {config.jax}"
    assert (
        config.agent.dyn.rssm.deter == 512
    ), "The CPU preset must resolve to the fork's size1m model"


def test_the_beacon_preset_uses_shared_solver_settings() -> None:
    """The agent composes the same solver settings as the registry preset."""
    agent = _composed("agent=beacon")["agent"]
    defaults = load_shared_config("beacon")
    assert all(
        agent[k] == v for k, v in defaults.items()
    ), "Shared solver settings"
    assert agent["max_episodes"] == agent["budget"], "One candidate per episode"


# --------------------------------------------------------------------- #
# The L/D-max repeatability test
# --------------------------------------------------------------------- #
_BEST = [1.0, -2.0, 3.0, -4.0, 5.0, -1.5, 0.5]


def _beacon_run(tmp_path: Path, best: list[float]) -> Path:
    """A BEACON run's folder whose best lift over drag is ``best``'s."""
    run = tmp_path / "beacon_run"
    run.mkdir(parents=True)
    trials = [
        {
            "trial_id": f"beacon_000{i}",
            "params": {f"joint_{j + 1}": a for j, a in enumerate(pose)},
            "scores": {"lift_mn": lift, "drag_mn": 10.0},
        }
        for i, (pose, lift) in enumerate([([0.0] * 7, 10.0), (best, 50.0)])
    ]
    (run / "trials.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trials)
    )
    return run


def _repeatability(beacon_run: Path, **overrides: Any) -> dict[str, Any]:
    """The test's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "beacon_run": str(beacon_run),
        "trials": 20,
        "settle_s": 5.0,
        "window_s": 10.0,
        "neutral_s": 5.0,
        "rpm": 300.0,
        "foil_config": load_shared_config(
            "kstx06plus", overrides={"wall_limit_mm": None}
        ),
        "obs_polling_freq": 90.0,
        "sample_hz": 30.0,
        "raw_log_path": "run/loadcell_raw/log.jsonl",
        "out_dir": "beacon_run/repeatability/run",
        "run_dir": "run",
    }
    return build_repeatability_agent_config(**{**settings, **overrides})


def test_the_repeatability_test_repeats_the_beacon_runs_best_pose(
    tmp_path: Path,
) -> None:
    """Record the selected pose, resolved settings and phase durations."""
    beacon_run = _beacon_run(tmp_path, _BEST)

    config = _repeatability(beacon_run)

    expected = {
        "pose_deg": _BEST,
        "max_angle_deg": (5.0,) * 7,
        "settle_steps": 150,
        "window_steps": 300,
        "neutral_steps": 150,
        "episodes": 20,
        "action_format": "vector",
        "clock": "steps",
        "raw_log_path": "run/loadcell_raw/log.jsonl",
        "out_dir": "beacon_run/repeatability/run",
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"
    assert (
        config["env_wrapper_config"] == _ppo()["env_wrapper_config"]
    ), "The test must see and command exactly what PPO does"
    assert config["test"] == {
        "beacon_run": str(beacon_run),
        "ldmax": {
            "trial_id": "beacon_0001",
            "pose_deg": _BEST,
            "lift_mn": 50.0,
            "drag_mn": 10.0,
            "lift_to_drag": 5.0,
        },
        "rpm": 300.0,
        "trials": 20,
        "settle_s": 5.0,
        "window_s": 10.0,
        "neutral_s": 5.0,
        "max_angle_deg": (5.0,) * 7,
        "foil": load_shared_config(
            "kstx06plus", overrides={"wall_limit_mm": None}
        ),
        "sample_hz": 30.0,
        "run_dir": "run",
    }, f"test.json's record, got {config['test']}"


def test_a_pose_the_run_cannot_hold_is_refused(tmp_path: Path) -> None:
    """Reject poses that the actuator would clip or scale."""
    wide = _beacon_run(tmp_path / "wide", [7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="max_angle_deg"):
        _repeatability(wide)

    far = _beacon_run(tmp_path / "far", [9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0])
    with pytest.raises(ValueError, match="wall_limit_mm"):
        _repeatability(
            far,
            foil_config=load_shared_config(
                "kstx06plus",
                overrides={"max_angle_deg": 10.0, "wall_limit_mm": 25.0},
            ),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trials", 0),
        ("trials", 2.5),
        ("settle_s", 0.0),
        ("window_s", -1.0),
        ("neutral_s", math.nan),
    ],
)
def test_the_tests_count_and_times_are_checked(
    tmp_path: Path, field: str, value: float
) -> None:
    """A whole number of trials, each phase a positive time."""
    with pytest.raises(ValueError, match=field):
        _repeatability(_beacon_run(tmp_path, _BEST), **{field: value})


def test_the_repeatability_test_launches_through_its_launcher() -> None:
    """agent0 runs the test's agent on the config it is given."""
    config = {"pose_deg": _BEST}

    process = build_process_configs(
        agent_type="repeatability",
        agent_config=config,
        propellers=_PROPELLERS,
        foil_config=load_shared_config("kstx06plus"),
    )[Agents.AGENT_0]

    assert process == {
        "type": "agent",
        "launch_fn_name": "launch_repeatability_replay",
        "config": config,
    }, f"agent0 must launch the test on its config, got {process}"
    launcher = launcher_fns["launch_repeatability_replay"]
    assert isinstance(launcher, partial), "The preset binds a report observer"
    assert (
        launcher.func is launch_replay_agent
    ), "Repeatability uses the shared replay launcher"
    assert (
        launcher.keywords["observer_factory"]
        is repeatability.RepeatabilityReport
    ), "Only measurement reporting is experiment-specific"


def test_the_repeatability_preset_assigns_one_episode_per_trial() -> None:
    """The repeat count determines the episode budget."""
    agent = _composed("agent=repeatability", "agent.trials=7")["agent"]
    assert agent["max_episodes"] == agent["trials"], "One trial per episode"
    assert agent["beacon_run"] is None, "The source run must be supplied"


@pytest.mark.parametrize("phase", ["settle_s", "window_s", "neutral_s"])
def test_repeatability_phases_must_cover_an_observation_step(
    tmp_path: Path, phase: str
) -> None:
    """Positive durations must not silently round to an empty phase."""
    with pytest.raises(ValueError, match=phase):
        _repeatability(
            _beacon_run(tmp_path, _BEST), sample_hz=10.0, **{phase: 0.01}
        )
