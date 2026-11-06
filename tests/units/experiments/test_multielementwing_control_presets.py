"""Foil-equivalent objectives applied to independently selected wings."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from experiments.foil_control.setup_v1.configs.network import (
    Topics as FoilTopics,
)
from experiments.foil_control.setup_v1.reward_fns import (
    build_reward_fns as foil_rewards,
)
from experiments.multielementwing_control.setup_v1.configs.agents import Agents
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.multielementwing_control.setup_v1.forces import WingForces
from experiments.multielementwing_control.setup_v1.run import build_run
from experiments.shared.agents.replay.launcher import ReplayPolicy
from flowgames.actuation.multielementwing.feedback import FEEDBACK_NAMES
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState


def _run(tmp_path: Path, *overrides: str) -> dict:
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=dreamer",
                "active_elements=2",
                "mode=lift_to_drag",
                "reward.min_drag=1",
                "reward.lift_sign=1",
                "reward.drag_sign=1",
                "reward.average_readings=1",
                "reward.window_readings=2",
                "reward.window_s=1",
                "control_hz=10",
                "++reward.lift_constraint.target_mn=10",
                "++reward.lift_constraint.tolerance_pct=1",
                "++reward.lift_constraint.weight=1",
                "++reward.lift_constraint.penalty=huber",
                "++reward.lift_constraint.huber_delta_mn=1",
                *overrides,
            ],
        )
    return build_run(cfg, str(tmp_path))


def _sample(selected: tuple[int, ...], lift: float, drag: float) -> np.ndarray:
    sample = np.zeros(len(FEEDBACK_NAMES))
    for wing in range(1, 5):
        sample[FEEDBACK_NAMES.index(f"L{wing}")] = (
            lift / len(selected) if wing in selected else 10000
        )
        sample[FEEDBACK_NAMES.index(f"D{wing}")] = (
            drag / len(selected) if wing in selected else 9000
        )
    return sample


@pytest.mark.parametrize(
    "agent", ["beacon", "replay", "dreamer", "dreamer_cpu", "ppo"]
)
@pytest.mark.parametrize("elements", [None, [2], [1, 3]])
@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        ("lift_to_drag", [10.0, 6.0]),
        ("lift_max", [10.0, 12.0]),
        ("drag_min", [-0.5, -2.0]),
        ("lift_to_drag_std_min", [0.0, -2.0]),
        ("lift_std_min", [0.0, -1.0]),
        ("drag_std_min", [0.0, -0.75]),
        ("drag_min_lift_constrained", [-0.5, -3.4]),
    ],
)
def test_agents_and_objectives_use_only_the_selected_wings(
    tmp_path: Path,
    agent: str,
    elements: list[int] | None,
    objective: str,
    expected: list[float],
) -> None:
    """All agents share reward direction, mN targets and wing aggregation."""
    selection = "null" if elements is None else str(elements)
    run = _run(
        tmp_path,
        f"agent={agent}",
        *(["agent.objective=mean_reward"] if agent == "beacon" else []),
        f"mode={objective}",
        "active_elements=4",
        f"reward.elements={selection}",
        "reward.average_readings=1",
        "reward.window_readings=2",
        *(
            ["reward.lift_constraint.target_mn=10"]
            if objective == "drag_min_lift_constrained"
            else []
        ),
    )
    process = run["process_configs"][Agents.AGENT_0]
    kind = "dreamer" if agent == "dreamer_cpu" else agent
    assert (
        process["launch_fn_name"] == f"launch_{kind}_agent"
    ), "Select agents independently"
    selected = tuple(elements or [1, 2, 3, 4])
    assert run["wandb_extras"]["reward_elements"] == list(
        selected
    ), "Record physical wing IDs"
    config = run["agents_config"].agents[Agents.AGENT_0]
    reward = run["reward_fns"][config.reward_fn]
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    actual = []
    for lift, drag in ((10.0, 0.5), (12.0, 2.0)):
        feedback = _sample(selected, lift, drag)
        state = state.update_latest_measure(Topics.FEEDBACK, feedback)
        actual.append(reward(state))
        state = state.update_agent(Agents.AGENT_0, observation={"ready": True})
        if agent == "beacon":
            assert (
                process["config"]["objective"] == "mean_reward"
            ), "Optimize the configured reward"
            np.testing.assert_allclose(
                config.obs_filters[Topics.FEEDBACK](feedback), [lift, drag, 1.0]
            )
    assert actual == pytest.approx(
        expected
    ), "Unselected wings must not change the objective"
    action = process["config"]["env_wrapper_config"]["action_descriptions"][
        Topics.ACTION
    ]
    assert (
        action["size"] == 12
    ), "Measuring fewer wings must not remove control channels"


@pytest.mark.parametrize(
    "value", ["[]", "[1,1]", "[0]", "[3]", "[true]", "[1.5]", "1", "bad"]
)
def test_invalid_wing_selection_fails_before_launch(
    tmp_path: Path, value: str
) -> None:
    """Reject empty, repeated, noninteger and parked wing IDs."""
    with pytest.raises(ValueError, match=r"reward\.elements"):
        _run(tmp_path, f"reward.elements={value}")


def test_ratio_uses_summed_forces_instead_of_summing_ratios(
    tmp_path: Path,
) -> None:
    """Aggregate lift and drag separately before taking their ratio."""
    run = _run(tmp_path, "active_elements=4", "reward.elements=[1,3]")
    sample = _sample((1, 3), 0.0, 0.0)
    sample[12:14] = [2.0, 1.0]
    sample[16:18] = [12.0, 3.0]
    state = FlowGamesEnvironmentState(
        agents={}, latest_measurements={Topics.FEEDBACK: sample}
    )
    assert (
        run["reward_fns"]["lift_to_drag"](state) == 3.5
    ), "Compute (2+12)/(1+3)"


def test_nonselected_invalid_channel_does_not_poison_selected_forces() -> None:
    """Ignore unselected channel failures but honor the global ADC flag."""
    selection = WingForces.make(4, [2])
    sample = _sample((2,), 4.0, 2.0)
    sample[12] = np.nan
    assert selection.read(sample) == (
        4.0,
        2.0,
    ), "Only selected channels contribute"
    sample[FEEDBACK_NAMES.index("adc_error")] = 1.0
    assert (
        selection.read(sample) is None
    ), "A global ADC failure invalidates every selection"


def test_invalid_readings_and_episode_resets_clear_fluctuation_history(
    tmp_path: Path,
) -> None:
    """Do not mix readings across faults or episode boundaries."""
    run = _run(
        tmp_path,
        "mode=lift_std_min",
        "reward.elements=[2]",
        "reward.average_readings=1",
    )
    reward = run["reward_fns"]["lift_std_min"]
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    for lift in (2.0, 6.0):
        state = state.update_latest_measure(
            Topics.FEEDBACK, _sample((2,), lift, 1.0)
        )
        value = reward(state)
        state = state.update_agent(Agents.AGENT_0, observation={"ready": True})
    assert value == -2.0, "Minimize the population standard deviation"
    invalid = _sample((2,), 100.0, 1.0)
    invalid[FEEDBACK_NAMES.index("adc_error")] = 1.0
    state = state.update_latest_measure(Topics.FEEDBACK, invalid)
    assert reward(state) == 0.0, "Invalid data must not earn a retained reward"
    state = state.update_latest_measure(
        Topics.FEEDBACK, _sample((2,), 50.0, 1.0)
    )
    assert reward(state) == 0.0, "Restart the filter after an invalid reading"
    state = state.update_agent(Agents.AGENT_0, observation={})
    state = state.update_latest_measure(
        Topics.FEEDBACK, _sample((2,), -50.0, 1.0)
    )
    assert (
        reward(state) == 0.0
    ), "Episode resets must not retain force histories"


@pytest.mark.parametrize("format_name", ["dense", "events", "npz"])
def test_replay_formats_settle_at_the_first_recorded_pose(
    tmp_path: Path, format_name: str
) -> None:
    """Each replay format resets to its first normalized control vector."""
    names = ("x1", "y1", "t1", "x2", "y2", "t2")
    first = [0.1] * 6
    second = [0.2] * 6
    if format_name == "npz":
        path = tmp_path / "actions.npz"
        arrays: dict[str, Any] = {name: [0.1, 0.2] for name in names}
        np.savez(path, **arrays)
    else:
        path = tmp_path / "actions.csv"
        if format_name == "dense":
            path.write_text(
                ",".join(names)
                + "\n"
                + ",".join(map(str, first))
                + "\n"
                + ",".join(map(str, second))
                + "\n"
            )
        else:
            path.write_text(
                "t,motor,value\n"
                + "".join(
                    f"{t},{name},{value}\n"
                    for t, value in ((0, 0.1), (1, 0.2))
                    for name in names
                )
            )
    run = _run(
        tmp_path,
        "agent=replay",
        "mode=drag_min",
        f"agent.trajectory_path={path}",
        *([] if format_name == "events" else ["agent.rate_hz=1"]),
    )
    config = run["process_configs"][Agents.AGENT_0]["config"]
    policy = ReplayPolicy(config)
    for step, expected in enumerate((first, second)):
        command = policy(step, step)
        assert command is not None, "Both recorded controls must be playable"
        np.testing.assert_allclose(command[Topics.ACTION], expected)
    ((node, command),) = run["env_config"]["reset_spec"][-2]
    assert node == Nodes.MULTIELEMENTWING, "Address the wing actuator"
    assert command.data["wait"], "Reach the first pose during reset"
    assert (
        command.data["values"] == first
    ), "Reset to the actual first recorded action"
    assert (
        run["env_config"]["reset_spec"][-1][0][1].command == "sleep"
    ), "Settle before measurements begin"


def test_beacon_reset_waits_for_the_agent_candidate(tmp_path: Path) -> None:
    """Settle at the candidate before collecting reward samples."""
    run = _run(tmp_path, "agent=beacon", "mode=lift_max", "reset_settle_s=3")
    stages = run["env_config"]["reset_spec"]
    assert stages[-2] == {
        "from_agent": Agents.AGENT_0
    }, "Apply each proposed pose during reset"
    assert (
        stages[-1][0][1].data["duration"] == 3.0
    ), "Measure only after candidate settling"


@pytest.mark.parametrize("size", [0, 1, 3, 5, 7, 13, 24, 26])
def test_malformed_feedback_is_not_a_valid_zero_force_measurement(
    size: int,
) -> None:
    """Accept only complete firmware feedback or an active simulated pose."""
    assert (
        WingForces.make(2).read(np.zeros(size)) is None
    ), "Reject truncated feedback"


@pytest.mark.parametrize("size", [6, 12])
def test_simulated_pose_requires_finite_coordinates(size: int) -> None:
    """A finite echo pose has zero forces, but a corrupted one is invalid."""
    sample = np.zeros(size)
    selection = WingForces.make(2)
    assert selection.read(sample) == (0.0, 0.0), "Support the echo actuator"
    sample[0] = np.inf
    assert selection.read(sample) is None, "Reject nonfinite echoed coordinates"


@pytest.mark.parametrize(
    "override",
    [
        "agent.init_size=1",
        "agent.grid_step=0",
        "agent.gp_lr=-1",
        "+multielementwing.period_us=1",
        "multielementwing.tare_settle_s=-1",
        "propellers.prop_ids=[true,20]",
        "propellers.prop_ids=[8,8]",
        "propellers.prop_speeds_rpm=[.nan,300]",
    ],
)
def test_bad_search_or_device_settings_fail_before_process_start(
    tmp_path: Path, override: str
) -> None:
    """Reject invalid solver and device settings while constructing the run."""
    with pytest.raises(
        ValueError,
        match=(
            r"init_size|grid_step|gp_lr|period_us|tare_settle_s|prop_ids|"
            r"motor_ids|prop_speeds_rpm"
        ),
    ):
        _run(tmp_path, "agent=beacon", override)


@pytest.mark.parametrize("penalty", ["linear", "huber"])
@pytest.mark.parametrize("target", [-25.0, 0.0, 25.0])
@pytest.mark.parametrize("elements", [[2], [1, 3], [1, 2, 3, 4]])
def test_all_foil_reward_modes_and_constraint_options_are_retained(
    tmp_path: Path, penalty: str, target: float, elements: list[int]
) -> None:
    """Each wing objective equals foil for the same selected force series."""
    config = {
        "average_readings": 2,
        "window_readings": 3,
        "lift_constraint": {
            "target_mn": target,
            "tolerance_pct": 12.0,
            "weight": 2.5,
            "penalty": penalty,
            "huber_delta_mn": 3.0,
        },
    }
    foil = foil_rewards(config)
    run = _run(
        tmp_path,
        "mode=drag_min_lift_constrained",
        "active_elements=4",
        f"reward.elements={elements}",
        "reward.average_readings=2",
        "reward.window_readings=3",
        *[
            f"reward.lift_constraint.{key}={value}"
            for key, value in config["lift_constraint"].items()
        ],
    )
    wing = run["reward_fns"]
    assert set(wing) == set(foil) | {
        "lift_to_drag_windowed"
    }, "Retain every foil mode, including positive L/D fluctuation"
    foil_state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()}
    )
    wing_state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()}
    )
    for lift, drag in [
        (10.0, 2.0),
        (20.0, 0.2),
        (15.0, -3.0),
        (50.0, 4.0),
        (20.0, 2.0),
    ]:
        foil_state = foil_state.update_latest_measure(
            FoilTopics.LOADCELL_FORCES, np.array([lift, drag])
        )
        wing_state = wing_state.update_latest_measure(
            Topics.FEEDBACK, _sample(tuple(elements), lift, drag)
        )
        for mode, reward in foil.items():
            assert wing[mode](wing_state) == pytest.approx(
                reward(foil_state)
            ), f"Preserve foil reward semantics for {mode}"
        foil_state = foil_state.update_agent(
            Agents.AGENT_0, observation={"ready": True}
        )
        wing_state = wing_state.update_agent(
            Agents.AGENT_0, observation={"ready": True}
        )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("lift_to_drag_std", 2.5),
        ("lift_to_drag_std_min", -2.5),
        ("lift_std_min", -5.0),
        ("drag_std_min", -1.5),
        ("lift_to_drag_windowed", 6.0),
    ],
)
def test_sensor_free_wing_policies_keep_reward_windows(
    tmp_path: Path, mode: str, expected: float
) -> None:
    """Removing every sensor input must retain selected-force histories."""
    run = _run(
        tmp_path,
        f"mode={mode}",
        "reward.elements=[2]",
        "reward.average_readings=1",
        "reward.window_readings=2",
        "agent.add_observations=[episode_time]",
        "agent.remove_observations=[pose,forces]",
    )
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    reward = run["reward_fns"][mode]
    actual = []
    for count, (lift, drag) in enumerate(((10.0, 1.0), (20.0, 4.0))):
        state = state.update_agent(Agents.AGENT_0, n_observations=count)
        state = state.update_latest_measure(
            Topics.FEEDBACK, _sample((2,), lift, drag)
        )
        actual.append(reward(state))
    first = 10.0 if mode == "lift_to_drag_windowed" else 0.0
    assert actual == pytest.approx(
        [first, expected]
    ), "Reward windows are independent of policy inputs"
    state = state.update_agent(Agents.AGENT_0, n_observations=0)
    assert reward(state) == (
        5.0 if mode == "lift_to_drag_windowed" else 0.0
    ), "A real episode reset clears the window"
