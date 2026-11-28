"""Episode force estimates and telescoping returns share one sample history."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.force_mean import force_mean_filter
from experiments.foil_control.setup_v1.reward_fns import build_reward_fns
from experiments.foil_control.setup_v1.run import build_run
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState


def _rewards(
    min_readings: int = 3,
    *,
    min_drag_mn: float = 1.0,
    subtract_initial_potential: bool = False,
) -> Any:
    return build_reward_fns(
        {
            "average_readings": 1,
            "window_readings": 2,
            "mean_lift_to_drag": {
                "min_readings": min_readings,
                "min_drag_mn": min_drag_mn,
                "subtract_initial_potential": subtract_initial_potential,
            },
        }
    )["mean_lift_to_drag"]


def test_filter_preserves_warmup_and_does_not_rewrite_estimates() -> None:
    """Bootstrap retains warmup and each output owns its values."""
    estimate = force_mean_filter()
    np.testing.assert_array_equal(estimate(None), [0, 0, 0])
    first = estimate([10, 4])
    np.testing.assert_allclose(estimate([20, -2]), [15, 1, 2])
    np.testing.assert_array_equal(first, [10, 4, 1])
    np.testing.assert_array_equal(estimate(None), [15, 1, 2])
    estimate = force_mean_filter()
    np.testing.assert_array_equal(estimate([30, 6]), [30, 6, 1])


@pytest.mark.parametrize("subtract_initial", [False, True])
def test_warmed_estimate_credits_the_first_action(
    subtract_initial: bool,
) -> None:
    """Pre-episode samples contribute to the first action's potential."""
    estimate = force_mean_filter()
    for pair in [[12, 2], [18, 3], [24, 4]]:
        estimate(pair)
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()},
        latest_measurements={Topics.FORCE_MEAN: estimate(None)},
        extra={f"{Topics.LOADCELL_FORCES}_reference": [4, 2]},
    )
    reward = _rewards(subtract_initial_potential=subtract_initial)
    assert reward(state) == 0, "The reset observation must not consume credit"
    state.agents[Agents.AGENT_0].n_observations = 1
    state = state.update_latest_measure(Topics.FORCE_MEAN, estimate([10, 5]))
    initial = 2 if subtract_initial else 0
    assert reward(state) == pytest.approx(
        32 / 7 - initial
    ), "The first action earns the potential of warmup plus episode samples"


@pytest.mark.parametrize("sample", [[1], [1, 2, 3], [np.nan, 2], [1, np.inf]])
def test_filter_rejects_invalid_force_pairs(sample: list[float]) -> None:
    """Invalid input cannot contaminate the cumulative force estimates."""
    estimate = force_mean_filter()
    estimate([10, 4])
    with pytest.raises(ValueError, match="finite lift and drag"):
        estimate(sample)
    np.testing.assert_array_equal(estimate([20, 8]), [15, 6, 2])


@pytest.mark.parametrize("stride", [1, 3, 7])
@pytest.mark.parametrize("subtract_initial", [False, True])
@pytest.mark.parametrize(
    "samples",
    [
        [[400, -5], [-20, 80], [150, 20]] * 7,
        [[10, -2], [20, 0], [30, 0.5], [40, 2], [50, 6], [60, 12], [70, -25]]
        * 3,
    ],
)
def test_rewards_telescope_with_skipped_and_repeated_estimates(
    stride: int,
    subtract_initial: bool,
    samples: list[list[float]],
) -> None:
    """Keep the return identity when mean drag crosses its floor."""
    force_pairs = np.array(samples)
    estimate = force_mean_filter()
    reward = _rewards(subtract_initial_potential=subtract_initial)
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()},
        extra={f"{Topics.LOADCELL_FORCES}_reference": [12, 3]},
    )
    state = state.update_latest_measure(Topics.FORCE_MEAN, estimate(None))
    assert reward(state) == 0, "The reset observation must be unrewarded"
    state.agents[Agents.AGENT_0].n_observations = 1
    rewards = []
    for index, pair in enumerate(force_pairs, 1):
        value = estimate(pair)
        if index % stride:
            continue
        state = state.update_latest_measure(Topics.FORCE_MEAN, value)
        current = reward(state)
        rewards.append(current)
        state.agents[Agents.AGENT_0].cumulative_reward += current
        assert reward(state) == pytest.approx(
            0
        ), "A repeated estimate adds nothing"
    expected = force_pairs[:, 0].mean() / max(force_pairs[:, 1].mean(), 1.0)
    if subtract_initial:
        expected -= 4.0
    assert sum(rewards) == pytest.approx(
        expected
    ), "Sum the ratios by cancellation"
    assert state.agents[Agents.AGENT_0].cumulative_reward == pytest.approx(
        expected
    ), "The environment's cumulative reward is the final credited potential"


def test_neutral_offset_is_credited_once_and_refreshed_each_episode() -> None:
    """Credit improvements and penalize deterioration after warmup."""
    reward = _rewards(subtract_initial_potential=True)
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    for neutral_lift in [4, 14]:
        state.agents[Agents.AGENT_0] = AgentState()
        state = state.update_extra(
            **{f"{Topics.LOADCELL_FORCES}_reference": [neutral_lift, 2]}
        )
        state = state.update_latest_measure(Topics.FORCE_MEAN, [10, 2, 50])
        assert reward(state) == 0, "The neutral offset earns no reset reward"
        state.agents[Agents.AGENT_0].n_observations = 1
        for count in [1, 2, 3]:
            state = state.update_latest_measure(
                Topics.FORCE_MEAN, [10, 2, count]
            )
            current = reward(state)
            state.agents[Agents.AGENT_0].cumulative_reward += current
            expected = 0 if count < 3 else 5 - neutral_lift / 2
            assert current == pytest.approx(
                expected
            ), "The first eligible reward credits improvement over neutral"
            assert reward(state) == pytest.approx(
                0
            ), "A repeated estimate must not subtract the baseline again"
        state = state.update_latest_measure(Topics.FORCE_MEAN, [12, 2, 4])
        assert reward(state) == pytest.approx(
            1
        ), "Later rewards credit only changes in the episode ratio"


@pytest.mark.parametrize(
    "reference",
    [
        None,
        [1],
        [1, 2, 3],
        [np.nan, 2],
        [10, np.inf],
    ],
)
def test_neutral_offset_requires_a_valid_reference_at_reset(
    reference: Any,
) -> None:
    """Reject missing or nonfinite neutral means before the first action."""
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()},
        extra={f"{Topics.LOADCELL_FORCES}_reference": reference},
    )
    with pytest.raises(ValueError, match="neutral"):
        _rewards(subtract_initial_potential=True)(state)


def test_warmup_catches_up_and_new_episode_forgets_previous_return() -> None:
    """Warmup delays credit without discarding the early force samples."""
    reward = _rewards(3)
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
    for _ in range(2):
        state.agents[Agents.AGENT_0] = AgentState()
        state = state.update_latest_measure(Topics.FORCE_MEAN, [10, 2, 50])
        assert reward(state) == 0, "Even a late reset poll earns zero"
        state.agents[Agents.AGENT_0].n_observations = 1
        for count, expected in [(1, 0), (2, 0), (3, 5)]:
            state = state.update_latest_measure(
                Topics.FORCE_MEAN, [10, 2, count]
            )
            actual = reward(state)
            state.agents[Agents.AGENT_0].cumulative_reward += actual
            assert (
                actual == expected
            ), "Warmup releases the full accumulated ratio"


@pytest.mark.parametrize(
    ("floor", "drag", "expected"),
    [
        (1.0, -2.0, 10.0),
        (1.0, 0.0, 10.0),
        (1.0, 0.5, 10.0),
        (1.0, 1.0, 10.0),
        (1.0, 2.0, 5.0),
        (2.5, 1.0, 4.0),
        (2.5, 5.0, 2.0),
    ],
)
@pytest.mark.parametrize("subtract_initial", [False, True])
def test_mean_drag_floor_applies_to_episode_and_neutral_potentials(
    floor: float, drag: float, expected: float, subtract_initial: bool
) -> None:
    """Floor both denominators, including at equality."""
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState(n_observations=1)},
        latest_measurements={Topics.FORCE_MEAN: [10, drag, 3]},
        extra={f"{Topics.LOADCELL_FORCES}_reference": [5, drag]},
    )
    reward = _rewards(
        min_drag_mn=floor, subtract_initial_potential=subtract_initial
    )
    assert reward(state) == pytest.approx(
        expected / 2 if subtract_initial else expected
    ), "Floor the denominators of both the episode and neutral force ratios"


@pytest.mark.parametrize("drag", [float("nan"), float("inf"), -float("inf")])
def test_mean_drag_floor_does_not_hide_nonfinite_measurements(
    drag: float,
) -> None:
    """Clamping never turns an invalid force estimate into a valid reward."""
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState(n_observations=1)},
        latest_measurements={Topics.FORCE_MEAN: [10, drag, 3]},
    )
    with pytest.raises(ValueError, match="finite force means"):
        _rewards()(state)


@pytest.mark.parametrize("agent", ["dreamer", "ppo", "replay", "static"])
@pytest.mark.parametrize("subtract_initial", [False, True])
def test_objective_wires_estimates_rewards_and_episode_lifecycle(
    agent: str,
    subtract_initial: bool,
) -> None:
    """The objective starts its producer and requires its estimates."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                f"agent={agent}",
                "objective=mean_lift_to_drag",
                "reward.mean_lift_to_drag.min_readings=7",
                f"reward.mean_lift_to_drag.subtract_initial_potential={str(subtract_initial).lower()}",
            ],
        )
    run = build_run(
        cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        output_dir="out",
    )
    process = run.process_configs[Nodes.FORCE_MEAN]
    assert (
        process["config"]["sampling_hz"] == 0
    ), "Publish each updated estimate"
    assert (
        process["config"]["output_topic"] == Topics.FORCE_MEAN
    ), "Publish the reward input"
    assert (
        run.env_config["command_topics"][Nodes.FORCE_MEAN]
        == Topics.FORCE_MEAN_CMD
    ), "Reset the estimate each episode"
    node, warmup = run.env_config["reset_spec"][-1][0]
    assert node == Nodes.FORCE_MEAN, "Warm the filter after all pose settling"
    assert warmup.command == "reset_filter_bank", "Clear prior force history"
    assert warmup.data == {
        "warmup_samples": 7
    }, "Clear prior history and collect min_readings before every episode"
    assert run.agents_config.agents[Agents.AGENT_0].reward_spec == [
        Topics.FORCE_MEAN
    ], "Readiness requires the reward's producer"
    wrapper = run.process_configs[Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]
    assert (
        wrapper["repeat_terminal_reward"] is False
    ), "Do not reward a terminal repeat"
    if agent in {"dreamer", "ppo"}:
        assert wrapper["obs_shapes"] == {
            Topics.FOIL_JOINT_ANGLES: (7,),
            Topics.LOADCELL_FORCES: (2,),
            Topics.FORCE_MEAN: (3,),
            "episode.time": (1,),
        }, "Expose joint angles, instantaneous forces, means/count and time"


@pytest.mark.parametrize(
    "override",
    [
        "reference=null",
        "reference.topic=foil.joint_angles",
        "agent=ldmax_analysis",
    ],
)
def test_neutral_offset_requires_reference_collection(override: str) -> None:
    """Reject configurations that cannot collect the neutral force means."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "objective=mean_lift_to_drag",
                "reward.mean_lift_to_drag.subtract_initial_potential=true",
                override,
            ],
        )
    with pytest.raises(
        ValueError, match="requires neutral reference collection"
    ):
        build_run(
            cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
            output_dir="out",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_readings", 0),
        ("min_readings", True),
        ("min_readings", 1.5),
        ("min_drag_mn", -1),
        ("min_drag_mn", 0),
        ("min_drag_mn", True),
        ("min_drag_mn", float("nan")),
        ("min_drag_mn", float("inf")),
        ("subtract_initial_potential", 1),
        ("subtract_initial_potential", "true"),
    ],
)
def test_invalid_reward_settings_fail_before_startup(
    field: str, value: Any
) -> None:
    """Reject settings that cannot define a warmup or positive denominator."""
    settings = {"min_readings": 3, "min_drag_mn": 1.0, field: value}
    with pytest.raises(ValueError, match=field):
        build_reward_fns(
            {
                "average_readings": 1,
                "window_readings": 2,
                "mean_lift_to_drag": settings,
            }
        )
