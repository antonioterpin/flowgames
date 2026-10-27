"""Tests for foil-control agent configuration and rewards.

Check shared observations and actions, PPO and Dreamer training settings,
reward calculation, launcher selection and shipped presets. BEACON tests
cover the shared interface, pose timing and default search settings.
"""

from __future__ import annotations

import math
import subprocess
import sys
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import optimum
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_ppo_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import (
    build_reward_fns,
    reward_fns,
)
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


def _state(
    forces: Any, trips: float | None = None
) -> FlowGamesEnvironmentState:
    """A state with these latest forces and, if given, the foil's trips.

    The foil's feedback is its 7 joint angles, here 0, then the run's
    over-current trips so far.
    """
    measurements: dict[str, Any] = (
        {} if forces is None else {Topics.LOADCELL_FORCES: forces}
    )
    if trips is not None:
        measurements[Topics.FOIL_JOINT_ANGLES] = np.array([0.0] * 7 + [trips])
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
    """7 angles, the trips so far and 2 forces in; 7 targets out."""
    wrapper = _ppo()["env_wrapper_config"]

    assert (wrapper["agent_id"], wrapper["env_node_name"]) == (
        Agents.AGENT_0,
        Nodes.ENV,
    ), f"The wrapper must speak for agent0 to the environment, got {wrapper}"
    assert wrapper["obs_shapes"] == {
        Topics.FOIL_JOINT_ANGLES: (8,),
        Topics.LOADCELL_FORCES: (2,),
    }, f"Unexpected observation {wrapper['obs_shapes']}"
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
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


def test_beacon_searches_the_joint_range_it_is_given() -> None:
    """The run's joint range reaches BEACON, which boxes and scales by it."""
    assert (
        _beacon(joint_range_deg=10.0)["joint_range_deg"] == 10.0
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


def test_each_new_over_current_trip_costs_the_penalty_once() -> None:
    """Taken off at the first step the foil's count shows it, never again."""
    reward = build_reward_fns(trip_penalty=10.0)["lift_to_drag"]

    # Lift over drag is 4 throughout.
    rewards = [reward(_state([40.0, 10.0], trips)) for trips in (0, 1, 1, 3, 3)]

    assert rewards == [
        4.0,
        -6.0,
        4.0,
        -16.0,
        4.0,
    ], f"Each trip must cost 10 once, got {rewards}"


def test_without_a_penalty_a_trip_costs_nothing() -> None:
    """The default scores lift over drag alone, with or without the foil."""
    reward = build_reward_fns()["lift_to_drag"]

    with_trips = reward(_state([40.0, 10.0], trips=2))
    without_foil = reward(_state([40.0, 10.0]))

    assert with_trips == 4.0, f"A trip must cost nothing, got {with_trips}"
    assert without_foil == 4.0, f"The foil is not needed, got {without_foil}"


def test_a_trip_penalty_needs_the_foils_feedback() -> None:
    """Without the foil's count, the step cannot be scored."""
    reward = build_reward_fns(trip_penalty=10.0)["lift_to_drag"]

    with pytest.raises(ValueError, match="foil"):
        reward(_state([40.0, 10.0]))


@pytest.mark.parametrize(
    "penalty", [-1.0, math.nan, math.inf], ids=["negative", "nan", "inf"]
)
def test_a_trip_penalty_below_0_or_not_finite_is_refused(
    penalty: float,
) -> None:
    """A trip may only cost a finite amount, or nothing."""
    with pytest.raises(ValueError, match="trip_penalty"):
        build_reward_fns(trip_penalty=penalty)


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
        on_overcurrent="stop",
        max_overcurrent_trips=3,
        joint_range_deg=5.0,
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
            on_overcurrent="stop",
            max_overcurrent_trips=3,
            joint_range_deg=5.0,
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
