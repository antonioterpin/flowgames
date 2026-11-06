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
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import ldmax_analysis, metrics
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_ldmax_analysis_agent_config,
    build_ppo_agent_config,
    build_repeatability_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import build_reward_fns
from experiments.shared.agents.replay import launch_replay_agent
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState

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
        "logdir": "run/logs",
        "dreamer_configs": ["flowgames", "size25m"],
    }
    return build_dreamer_agent_config(**{**settings, **overrides})


def _beacon(**overrides: Any) -> dict[str, Any]:
    """Build a BEACON agent configuration with test defaults."""
    settings: dict[str, Any] = {
        "obs_polling_freq": 90.0,
        "artifacts_dir": "run",
        "beacon": {"budget": 4, "init_size": 3, "seed": 2},
    }
    return build_beacon_agent_config(**{**settings, **overrides})


def _state(forces: Any) -> FlowGamesEnvironmentState:
    """An environment state whose latest forces are ``forces``."""
    measurements = {} if forces is None else {Topics.LOADCELL_FORCES: forces}
    return FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()}, latest_measurements=measurements
    )


def _composed(*overrides: str) -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


@pytest.fixture
def reward_fns() -> dict[str, Any]:
    """Build rewards using the shipped Hydra settings."""
    return build_reward_fns(
        _composed(
            "objective=drag_min_lift_1pct",
            "reward.lift_constraint.target_mn=100",
        )["reward"]
    )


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
        {"topic": Topics.FOIL_JOINT_ANGLES, "include_age": False},
        {"topic": Topics.LOADCELL_FORCES, "include_age": False},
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
        build_agents_config("lift_to_drag").agents[Agents.AGENT_0].obs_topics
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
        "logdir": "run/logs",
        "dreamer_configs": ["flowgames", "size1m"],
        "dreamer_overrides": {"jax": {"platform": "cpu"}},
        "model_load_path": "old/ckpt",
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"
    assert "model_save_path" not in config, "Dreamer saves under logdir"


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


@pytest.mark.parametrize("poll_hz", [-1, 0, float("nan")])
def test_beacon_rejects_invalid_timing(poll_hz: float) -> None:
    """Validate the polling rate through the common agent interface."""
    with pytest.raises(ValueError, match="obs_polling_freq"):
        _beacon(obs_polling_freq=poll_hz)


def test_beacon_uses_the_shared_environment_configuration() -> None:
    """Carry the configured limits and solver settings into the agent."""
    config = _beacon()

    expected = {
        "forces_topic": Topics.LOADCELL_FORCES,
        "artifacts_dir": "run",
        "beacon": {"budget": 4, "init_size": 3, "seed": 2},
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


# --------------------------------------------------------------------- #
# The reward
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "forces",
    [[159.0, 9.9], [-1.4, 9.8], np.array([50.0, 0.4])],
    ids=["optimum", "neutral", "drag-floored"],
)
def test_the_reward_uses_the_shared_lift_to_drag_metric(
    forces: Any, reward_fns: dict[str, Any]
) -> None:
    """The reward uses the same force metric as search and reports."""
    lift, drag = (float(force) for force in forces)

    reward = reward_fns["lift_to_drag"](_state(forces))

    assert reward == metrics.lift_to_drag(
        lift, drag
    ), f"Forces {forces} must score {metrics.lift_to_drag(lift, drag)}"


def test_the_reward_floors_drag_at_1_mn(reward_fns: dict[str, Any]) -> None:
    """A near-zero drag must not blow the reward up."""
    reward = reward_fns["lift_to_drag"](_state([50.0, 0.4]))

    assert reward == 50.0, f"Drag below 1 mN counts as 1 mN, got {reward}"


@pytest.mark.parametrize(
    "forces",
    [None, [math.nan, 9.9], [159.0, math.nan], [math.inf, 9.9]],
    ids=["missing", "lift-nan", "drag-nan", "lift-inf"],
)
@pytest.mark.parametrize(
    "mode",
    [
        "lift_to_drag",
        "lift_max",
        "drag_min",
        "lift_to_drag_std",
        "lift_to_drag_std_min",
        "lift_std_min",
        "drag_std_min",
        "drag_min_lift_constrained",
    ],
)
def test_the_reward_refuses_a_step_without_finite_forces(
    forces: Any, mode: str, reward_fns: dict[str, Any]
) -> None:
    """A broken chain stops the run rather than training PPO on NaN."""
    with pytest.raises(ValueError, match="forces"):
        reward_fns[mode](_state(forces))


def _deliver_fluctuation_reward(
    state: FlowGamesEnvironmentState,
    reward_fns: dict[str, Any],
    mode: str = "lift_to_drag_std",
) -> tuple[FlowGamesEnvironmentState, float]:
    """Deliver a reward and retain the observation as the environment does."""
    reward = reward_fns[mode](state)
    state = state.update_agent(
        Agents.AGENT_0,
        observation=dict(state.latest_measurements),
        reward=reward,
    )
    return state, reward


@pytest.mark.parametrize("constant_ratio", [True, False])
@pytest.mark.parametrize(
    "mode",
    [
        "lift_to_drag_std",
        "lift_to_drag_std_min",
        "lift_std_min",
        "drag_std_min",
    ],
)
@pytest.mark.parametrize(
    ("average_readings", "window_readings"), [(1, 2), (3, 7), (5, 100)]
)
def test_fluctuation_reward_smooths_values_before_measuring_spread(
    constant_ratio: bool,
    average_readings: int,
    window_readings: int,
    mode: str,
) -> None:
    """Smooth each force or ratio before its signed rolling deviation."""
    drag = np.linspace(0.5, 8.0, 112)
    lift = 3 * np.maximum(drag, 1) if constant_ratio else drag**2
    values = {"lift_std_min": lift, "drag_std_min": drag}.get(
        mode, lift / np.maximum(drag, 1)
    )
    config = _composed(
        f"reward.average_readings={average_readings}",
        f"reward.window_readings={window_readings}",
    )
    rewards = build_reward_fns(config["reward"])
    averages = [
        values[max(0, i + 1 - average_readings) : i + 1].mean()
        for i in range(112)
    ]
    expected = [
        (-1 if mode.endswith("_min") else 1)
        * np.std(averages[max(0, i + 1 - window_readings) : i + 1])
        for i in range(112)
    ]
    state = _state(None)
    actual = []
    for step, forces in enumerate(zip(lift, drag, strict=True)):
        state = state.update_agent(Agents.AGENT_0, n_steps=step)
        state = state.update_latest_measure(Topics.LOADCELL_FORCES, forces)
        state, reward = _deliver_fluctuation_reward(state, rewards, mode)
        actual.append(reward)

    assert actual == pytest.approx(
        expected, abs=1e-7
    ), "Reward is the signed rolling deviation of the selected smoothed values"


def test_fluctuation_history_is_local_to_each_environment_and_episode(
    reward_fns: dict[str, Any],
) -> None:
    """Interleaved runs and one-step episodes never share filter history."""
    left, right = _state([0.0, 1.0]), _state([100.0, 1.0])
    spread = 0.0
    for step, lift in enumerate([0.0, 4.0, 8.0]):
        left = left.update_agent(Agents.AGENT_0, n_steps=step)
        left = left.update_latest_measure(Topics.LOADCELL_FORCES, [lift, 1.0])
        right = right.update_agent(Agents.AGENT_0, n_steps=step)
        left, spread = _deliver_fluctuation_reward(left, reward_fns)
        right, steady = _deliver_fluctuation_reward(right, reward_fns)
        assert steady == 0.0, "A separate steady run stays steady"
    assert spread > 0, "The varying run accumulates its own samples"
    for lift in [200.0, -100.0]:
        left = left.update_agent(Agents.AGENT_0, n_steps=0, observation={})
        left = left.update_latest_measure(Topics.LOADCELL_FORCES, [lift, 1.0])
        left, spread = _deliver_fluctuation_reward(left, reward_fns)
        assert spread == 0.0, "Each episode starts with one sample"


@pytest.mark.parametrize("applied_actions", [0, 1, 7])
def test_fluctuation_history_counts_reward_deliveries(
    applied_actions: int,
    reward_fns: dict[str, Any],
) -> None:
    """Observation deliveries accumulate even without a new applied action."""
    state = _state(None).update_agent(Agents.AGENT_0, n_steps=applied_actions)
    for lift in [0.0, 4.0, 8.0]:
        state = state.update_latest_measure(Topics.LOADCELL_FORCES, [lift, 1.0])
        state, spread = _deliver_fluctuation_reward(state, reward_fns)
    assert spread == pytest.approx(
        np.std([0.0, 2.0, 4.0])
    ), "Reward history follows observations independently of action counting"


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
def test_the_shipped_config_trains_ppo_on_a_known_mode(
    reward_fns: dict[str, Any],
) -> None:
    """agent=ppo by default, and the mode names a registered reward."""
    config = _composed()

    assert (
        config["mode"] in reward_fns
    ), f"mode {config['mode']!r} must name a reward in {sorted(reward_fns)}"
    expected = {
        "type": "ppo",
        "add_observations": [],
        "remove_observations": [],
        "zero_observations": [],
        "estimator": "dis_jax",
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
        "add_observations": [],
        "remove_observations": [],
        "zero_observations": [],
        "estimator": "dis_jax",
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
    decoder = config.agent.dec.simple
    assert (
        decoder.depth * decoder.mults[-1]
    ) % decoder.bspace == 0, (
        "Decoder channel groups must accept spatial flow observations"
    )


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
_BEST = [0.2, -0.4, 0.6, -0.8, 1.0, -0.3, 0.1]


def _beacon_run(tmp_path: Path, best: list[float]) -> Path:
    """A BEACON run's folder whose best lift over drag is ``best``'s."""
    run = tmp_path / "beacon_run"
    run.mkdir(parents=True)
    trials = [
        {
            "trial_id": f"beacon_000{i}",
            "params": {f"action_{j + 1}": a for j, a in enumerate(pose)},
            "scores": {"lift_mn": lift, "drag_mn": 10.0},
        }
        for i, (pose, lift) in enumerate([([0.0] * 7, 10.0), (best, 50.0)])
    ]
    (run / "trials.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trials)
    )
    return run


def _repeatability(beacon_run: Path, **overrides: Any) -> dict[str, Any]:
    """Build the replay preset with configurable actuator limits."""
    return build_repeatability_agent_config(
        **{
            "beacon_run": str(beacon_run),
            "obs_polling_freq": 90.0,
            **overrides,
        }
    )


def test_repeatability_configures_the_existing_replay_agent(
    tmp_path: Path,
) -> None:
    """Replay the selected physical pose for every step of an episode."""
    config = _repeatability(_beacon_run(tmp_path, _BEST))
    assert config["action"] == _BEST, "Select the trial with the best ratio"
    assert config["on_exhausted"] == "hold", "Hold for the entire episode"
    assert config["agent_id"] == Agents.AGENT_0, "Use the experiment's agent"
    assert config["events"] == {
        f"action_{i + 1}": [(0.0, angle)] for i, angle in enumerate(_BEST)
    }, "Replay the selected normalized controls unchanged"
    processes = build_process_configs(
        agent_type="replay",
        agent_config=config,
        propellers=build_motor_layout(
            prop_ids=[19, 20],
            prop_speeds_rpm=[300.0, -300.0],
            cylinder_ids=[],
            cylinder_max_rpm=0.0,
        ),
    )
    assert (
        processes[Agents.AGENT_0]["launch_fn_name"] == "launch_replay_agent"
    ), "The preset uses the standard replay launcher"
    assert (
        launcher_fns["launch_replay_agent"] is launch_replay_agent
    ), "Use the shared replay implementation"


@pytest.mark.parametrize("value", [1.01, -1.01, math.nan, math.inf])
def test_repeatability_rejects_invalid_controls(
    tmp_path: Path, value: float
) -> None:
    """Reject invalid controls before launching devices."""
    run = _beacon_run(tmp_path, [value] + [0.0] * 6)
    with pytest.raises(ValueError, match="seven finite values"):
        _repeatability(run)


@pytest.mark.parametrize("consumer", ["repeatability", "warm_start"])
def test_degree_trials_cannot_be_reused_as_normalized_controls(
    tmp_path: Path, consumer: str
) -> None:
    """Even small degree values cannot silently change units during replay."""
    run = _beacon_run(tmp_path, [0.1] * 7)
    path = run / "trials.jsonl"
    path.write_text(path.read_text().replace("action_", "joint_"))
    consume = _repeatability if consumer == "repeatability" else _ldmax_analysis
    with pytest.raises(ValueError, match="degree-based joint parameters"):
        consume(run)


def test_lift_to_drag_preset_inherits_the_beacon_agent() -> None:
    """Select the objective through the common solver and episode settings."""
    agent = _composed("agent=beacon_ldmax")["agent"]
    shared = _composed("agent=beacon")["agent"]
    assert agent["objective"] == "lift_to_drag", "Select the ratio objective"
    for key in shared.keys() - {"objective", "budget", "max_episodes"}:
        assert agent[key] == shared[key], f"Inherit shared setting {key}"
    assert agent["max_episodes"] == agent["budget"], "One episode per candidate"


def _earlier_search(
    tmp_path: Path, poses: list[list[float]], lifts: list[float]
) -> Path:
    """An earlier L/D search's folder: these poses, drag 10 mN each."""
    run = tmp_path / "earlier_search"
    run.mkdir(parents=True)
    trials = [
        {
            "trial_id": f"lift_to_drag_{i:04d}",
            "params": {f"action_{j + 1}": a for j, a in enumerate(pose)},
            "scores": {"lift_mn": lift, "drag_mn": 10.0},
            "extra": {"acquisition_mode": "init"},
        }
        for i, (pose, lift) in enumerate(zip(poses, lifts, strict=True))
    ]
    (run / "trials.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trials)
    )
    return run


def _ldmax_analysis(warm_start: Path, **overrides: Any) -> dict[str, Any]:
    """The analysis's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "warm_start": str(warm_start),
        "obs_polling_freq": 90.0,
        "artifacts_dir": "run",
        "beacon": {"budget": 100, "seed": 0},
    }
    return build_ldmax_analysis_agent_config(**{**settings, **overrides})


def test_the_ldmax_analysis_measures_each_pose_as_an_episode(
    tmp_path: Path,
) -> None:
    """BEACON uses earlier measurements to initialize its model.

    It sees and commands what every agent does. BEACON's own random start
    is not used with a warm start: 2 keeps its settings valid.
    """
    warm = _earlier_search(tmp_path, [[0.0] * 7, _BEST], [10.0, 50.0])

    config = _ldmax_analysis(warm)

    expected = {
        "forces_topic": Topics.LOADCELL_FORCES,
        "artifacts_dir": "run",
        "warm_start": str(warm),
        "beacon": {"init_size": 2, "budget": 100, "seed": 0},
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"
    assert (
        config["env_wrapper_config"] == _ppo()["env_wrapper_config"]
    ), "The analysis must see and command exactly what PPO does"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("budget", 1),
        ("budget", 2.5),
    ],
)
def test_the_analysis_budget_is_checked(
    tmp_path: Path, field: str, value: float
) -> None:
    """The new candidate budget must be a valid whole number."""
    warm = _earlier_search(tmp_path, [[0.0] * 7, _BEST], [10.0, 50.0])
    overrides: dict[str, Any] = (
        {"beacon": {"budget": value, "seed": 0}}
        if field == "budget"
        else {field: value}
    )

    with pytest.raises(ValueError, match=field):
        _ldmax_analysis(warm, **overrides)


def test_a_warm_start_must_be_an_earlier_search_in_this_box(
    tmp_path: Path,
) -> None:
    """Require two measured actions within the normalized bounds."""
    with pytest.raises(ValueError, match="recorded trials"):
        _ldmax_analysis(tmp_path)
    one = _earlier_search(
        tmp_path / "one", [[0.0] * 7, _BEST], [10.0, math.nan]
    )
    with pytest.raises(ValueError, match="measured"):
        _ldmax_analysis(one)
    wide = _earlier_search(
        tmp_path / "wide", [[0.0] * 7, [1.01] * 7], [10.0, 50.0]
    )
    with pytest.raises(ValueError, match="seven finite values"):
        _ldmax_analysis(wide)


def test_the_ldmax_analysis_launches_through_its_launcher() -> None:
    """agent0 runs the analysis's agent on the config it is given."""
    config = {"warm_start": "earlier_search"}

    process = build_process_configs(
        agent_type="ldmax_analysis",
        agent_config=config,
        propellers=_PROPELLERS,
    )[Agents.AGENT_0]

    assert process == {
        "type": "agent",
        "launch_fn_name": "launch_ldmax_analysis_agent",
        "config": config,
    }, f"agent0 must launch the analysis on its config, got {process}"
    assert (
        launcher_fns["launch_ldmax_analysis_agent"]
        is ldmax_analysis.launch_ldmax_analysis_agent
    ), "The analysis's launcher must be registered"


def test_the_ldmax_analysis_preset_searches_100_episodes() -> None:
    """The analysis preset selects the warm-start solver settings.

    The earlier search to start from is named on the command line.
    """
    agent = _composed("agent=ldmax_analysis")["agent"]

    expected = {
        "type": "ldmax_analysis",
        "warm_start": None,
        "budget": 100,
        "seed": 0,
    }
    assert {
        key: agent[key] for key in expected
    } == expected, f"The preset must be {expected}, got {agent}"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("lift_to_drag_std", 2.5),
        ("lift_to_drag_std_min", -2.5),
        ("lift_std_min", -5.0),
        ("drag_std_min", -1.5),
    ],
)
def test_fluctuation_history_survives_sensor_free_policy_inputs(
    mode: str, expected: float
) -> None:
    """Empty inputs do not imply reset after a complete reward delivery."""
    rewards = build_reward_fns({"average_readings": 1, "window_readings": 2})
    state = _state(None)
    actual = []
    for count, forces in enumerate(([10.0, 1.0], [20.0, 4.0])):
        state = state.update_agent(Agents.AGENT_0, n_observations=count)
        state = state.update_latest_measure(Topics.LOADCELL_FORCES, forces)
        actual.append(rewards[mode](state))
    assert actual == pytest.approx(
        [0.0, expected]
    ), "Accumulate fluctuations with no policy sensor inputs"
    state = state.update_agent(Agents.AGENT_0, n_observations=0)
    assert (
        rewards[mode](state) == 0.0
    ), "Reset only at the next episode boundary"
