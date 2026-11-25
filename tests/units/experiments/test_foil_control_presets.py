"""Composable foil objectives, action corrections and open-loop replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.run import build_run
from experiments.shared.agents.replay.launcher import ReplayPolicy
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState


def _config(*overrides: str) -> dict[str, Any]:
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        config = compose(
            config_name="config",
            overrides=[
                "agent=dreamer",
                "mode=lift_to_drag",
                "reward.average_readings=1",
                "reward.window_readings=2",
                "++reward.lift_constraint.target_mn=10",
                "++reward.lift_constraint.tolerance_pct=1",
                "++reward.lift_constraint.weight=1",
                "++reward.lift_constraint.penalty=huber",
                "++reward.lift_constraint.huber_delta_mn=1",
                *overrides,
            ],
        )
    return cast(dict[str, Any], OmegaConf.to_container(config, resolve=True))


@pytest.mark.parametrize(
    "agent", ["beacon", "replay", "dreamer", "dreamer_cpu"]
)
@pytest.mark.parametrize("correction", ["scale", "project", "clip"])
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
def test_agents_deliver_the_selected_reward(
    tmp_path: Path,
    agent: str,
    correction: str,
    objective: str,
    expected: list[float],
) -> None:
    """Every combination keeps reward direction and actuator correction."""
    run = build_run(
        _config(
            f"agent={agent}",
            *(["agent.objective=mean_reward"] if agent == "beacon" else []),
            f"mode={objective}",
            *(
                ["+foil.wall_limit_mm=null"]
                if correction == "clip"
                else [f"+foil.wall_violation={correction}"]
            ),
            "+foil.action_mapping=independent",
            "+foil.max_displacement_deg=1.7",
            "+foil.offset_deg=[2,-1,0,0,0,0,0]",
            "reward.average_readings=1",
            "reward.window_readings=2",
            *(
                ["reward.lift_constraint.target_mn=10"]
                if objective == "drag_min_lift_constrained"
                else []
            ),
        ),
        output_dir=str(tmp_path),
    )
    process = run.process_configs[Agents.AGENT_0]
    agent_type = "dreamer" if agent == "dreamer_cpu" else agent
    assert process["launch_fn_name"] == (
        f"launch_{agent_type}_agent"
    ), "The objective must preserve the selected agent"
    if agent == "beacon":
        assert process["config"]["objective"] == (
            "mean_reward"
        ), "BEACON must optimize the selected environment reward"
    foil = run.process_configs[Nodes.FOIL]["config"]
    assert foil["offset_deg"] == [
        2,
        -1,
        0,
        0,
        0,
        0,
        0,
    ], "Forward the fixed pose"
    if correction == "clip":
        assert (
            foil["wall_limit_mm"] is None
        ), "A disabled wall limit leaves only joint bounds"
        assert (
            foil["max_displacement_deg"] == 1.7
        ), "Forward the explicit displacement cap"
    else:
        assert (
            foil["wall_violation"] == correction
        ), "Apply the selected correction"
    assert (
        foil["action_mapping"] == "independent"
    ), "Correct independent targets"
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    reward = run.reward_fns[run.agents_config.agents[Agents.AGENT_0].reward_fn]
    actual = []
    for forces in ([10.0, 0.5], [12.0, 2.0]):
        state = state.update_latest_measure(Topics.LOADCELL_FORCES, forces)
        actual.append(reward(state))
        state = state.update_agent(
            Agents.AGENT_0, observation=dict(state.latest_measurements)
        )
    assert actual == pytest.approx(
        expected
    ), "Rewards must have the intended sign"


@pytest.mark.parametrize("source", ["action", "csv", "npz", "events"])
@pytest.mark.parametrize("correction", ["scale", "project"])
def test_replay_settles_at_the_first_action_and_plays_the_sequence(
    tmp_path: Path, source: str, correction: str
) -> None:
    """Fixed controls and saved trajectories share normalized reset/actions."""
    initial = [0.1 * i for i in range(1, 8)]
    final = [-value for value in initial]
    names = [f"action_{i}" for i in range(1, 8)]
    overrides = [
        "agent=replay",
        "mode=drag_min",
        *(
            ["+foil.wall_limit_mm=null"]
            if correction == "clip"
            else [f"+foil.wall_violation={correction}"]
        ),
        "+foil.action_mapping=independent",
        "+foil.max_displacement_deg=1.7",
        "reference=null",
    ]
    if source == "action":
        overrides.append(f"agent.action={initial}")
    else:
        path = tmp_path / ("actions.npz" if source == "npz" else "actions.csv")
        if source == "npz":
            np.savez(
                path,
                allow_pickle=False,
                **dict(
                    zip(names, zip(initial, final, strict=True), strict=True)
                ),
            )
        elif source == "csv":
            path.write_text(
                ",".join(names)
                + "\n"
                + ",".join(map(str, initial))
                + "\n"
                + ",".join(map(str, final))
                + "\n"
            )
        else:
            path.write_text(
                "t,motor,value\n"
                + "".join(
                    f"{t},{name},{value}\n"
                    for t, values in [(0, initial), (0.5, final)]
                    for name, value in zip(names, values, strict=True)
                )
            )
        overrides.append(f"agent.trajectory_path={path}")
        if source != "events":
            overrides.append("agent.rate_hz=2")
    run = build_run(_config(*overrides), output_dir=str(tmp_path))
    config = run.process_configs[Agents.AGENT_0]["config"]
    reset_pose = run.env_config["reset_spec"][2][0][1].data["values"]
    np.testing.assert_allclose(reset_pose, initial)
    policy = ReplayPolicy(config)
    for step, elapsed in enumerate([0.0, 0.5, 10.0]):
        actions = policy(step, elapsed)
        assert (
            actions is not None
        ), "Replay holds the last action after exhaustion"
        expected = initial if step == 0 or source == "action" else final
        np.testing.assert_allclose(actions[Topics.FOIL_TARGET_ANGLES], expected)


def test_replay_folder_settles_at_the_first_episode_and_plays_each_file(
    tmp_path: Path,
) -> None:
    """A folder replays a recorded run: one events file per episode."""
    names = [f"action_{i}" for i in range(1, 8)]
    episodes = [
        [0.1 * i for i in range(1, 8)],
        [-0.05 * i for i in range(1, 8)],
    ]
    for index, values in enumerate(episodes):
        (tmp_path / f"ep{index:03d}.csv").write_text(
            "t,motor,value\n"
            + "".join(
                f"0,{name},{value}\n"
                for name, value in zip(names, values, strict=True)
            )
        )
    run = build_run(
        _config(
            "agent=replay",
            "mode=drag_min",
            "+foil.wall_limit_mm=null",
            "+foil.action_mapping=independent",
            "+foil.max_displacement_deg=1.7",
            "reference=null",
            f"agent.trajectory_path={tmp_path}",
        ),
        output_dir=str(tmp_path),
    )
    reset_pose = run.env_config["reset_spec"][2][0][1].data["values"]
    np.testing.assert_allclose(reset_pose, episodes[0])
    policy = ReplayPolicy(run.process_configs[Agents.AGENT_0]["config"])
    for values in episodes:
        actions = policy(0, 0.0)
        assert actions is not None, "Each episode starts its own file"
        np.testing.assert_allclose(actions[Topics.FOIL_TARGET_ANGLES], values)


@pytest.mark.parametrize(
    "objective", ["lift_to_drag_std_min", "lift_std_min", "drag_std_min"]
)
def test_std_minimization_restarts_at_each_episode(
    tmp_path: Path, objective: str
) -> None:
    """Minimizing fluctuations preserves episode-local filter history."""
    run = build_run(
        _config(f"mode={objective}", "reward.average_readings=1"),
        output_dir=str(tmp_path),
    )
    reward = run.reward_fns[objective]
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    for forces in ([0.0, 1.0], [4.0, 2.0]):
        state = state.update_latest_measure(Topics.LOADCELL_FORCES, forces)
        value = reward(state)
        state = state.update_agent(
            Agents.AGENT_0, observation=dict(state.latest_measurements)
        )
    assert value < 0, "Fluctuations must be penalized"
    state = state.update_agent(Agents.AGENT_0, observation={})
    assert reward(state) == 0, "The next episode must start a fresh window"


@pytest.mark.parametrize("penalty", ["linear", "huber"])
@pytest.mark.parametrize("target", [-100.0, 100.0])
@pytest.mark.parametrize(
    ("offset", "linear_cost", "huber_cost"),
    [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (2.0, 1.0, 0.5),
        (3.0, 2.0, 2.0),
        (4.0, 3.0, 4.0),
    ],
)
@pytest.mark.parametrize("side", [-1, 1])
def test_soft_lift_constraint_penalizes_only_outside_the_target_band(
    tmp_path: Path,
    penalty: str,
    target: float,
    offset: float,
    linear_cost: float,
    huber_cost: float,
    side: int,
) -> None:
    """Both penalties are zero in the 1% band and increase on either side."""
    run = build_run(
        _config(
            "mode=drag_min_lift_constrained",
            f"reward.lift_constraint.target_mn={target}",
            f"reward.lift_constraint.penalty={penalty}",
            "reward.lift_constraint.weight=3",
            "reward.lift_constraint.huber_delta_mn=2",
        ),
        output_dir=str(tmp_path),
    )
    state = FlowGamesEnvironmentState(
        agents={},
        latest_measurements={
            Topics.LOADCELL_FORCES: [target + side * offset, 5.0]
        },
    )
    reward = run.reward_fns["drag_min_lift_constrained"]
    cost = linear_cost if penalty == "linear" else huber_cost
    assert reward(state) == pytest.approx(
        -5.0 - 3 * cost
    ), "Minimize drag plus the weighted distance penalty outside the band"


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("target_mn", "null"),
        ("target_mn", ".nan"),
        ("target_mn", "true"),
        ("tolerance_pct", "-1"),
        ("weight", "-1"),
        ("weight", ".inf"),
        ("huber_delta_mn", "0"),
        ("penalty", "quadratic"),
    ],
)
def test_invalid_lift_constraint_fails_before_startup(
    tmp_path: Path, setting: str, value: str
) -> None:
    """Require an explicit finite target and valid penalty settings."""
    overrides = ["mode=drag_min_lift_constrained"]
    if setting != "target_mn":
        overrides.append("reward.lift_constraint.target_mn=100")
    overrides.append(f"reward.lift_constraint.{setting}={value}")
    with pytest.raises(
        ValueError, match=rf"reward\.lift_constraint\.{setting}"
    ):
        build_run(_config(*overrides), output_dir=str(tmp_path))


def test_lift_constraint_band_can_be_overridden(tmp_path: Path) -> None:
    """Tolerance is a percentage of the explicit target's magnitude."""
    run = build_run(
        _config(
            "mode=drag_min_lift_constrained",
            "reward.lift_constraint.target_mn=200",
            "reward.lift_constraint.tolerance_pct=2",
        ),
        output_dir=str(tmp_path),
    )
    state = FlowGamesEnvironmentState(
        agents={}, latest_measurements={Topics.LOADCELL_FORCES: [204.0, 5.0]}
    )
    assert (
        run.reward_fns["drag_min_lift_constrained"](state) == -5.0
    ), "The inclusive 2% band around 200 mN reaches 204 mN"
