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


def _rewards(min_readings: int = 3) -> Any:
    return build_reward_fns(
        {
            "average_readings": 1,
            "window_readings": 2,
            "mean_lift_to_drag": {
                "min_readings": min_readings,
                "min_drag_mn": 1.0,
            },
        }
    )["mean_lift_to_drag"]


def test_filter_resets_and_does_not_rewrite_published_estimates() -> None:
    """Bootstrap discards reset samples and each output owns its values."""
    estimate = force_mean_filter()
    estimate([900, 100])
    np.testing.assert_array_equal(estimate(None), [0, 0, 0])
    first = estimate([10, 4])
    np.testing.assert_allclose(estimate([20, -2]), [15, 1, 2])
    np.testing.assert_array_equal(first, [10, 4, 1])
    np.testing.assert_array_equal(estimate(None), [0, 0, 0])
    np.testing.assert_array_equal(estimate([30, 6]), [30, 6, 1])


@pytest.mark.parametrize("sample", [[1], [1, 2, 3], [np.nan, 2], [1, np.inf]])
def test_filter_rejects_invalid_force_pairs(sample: list[float]) -> None:
    """Invalid input cannot contaminate the cumulative force estimates."""
    estimate = force_mean_filter()
    estimate([10, 4])
    with pytest.raises(ValueError, match="finite lift and drag"):
        estimate(sample)
    np.testing.assert_array_equal(estimate([20, 8]), [15, 6, 2])


@pytest.mark.parametrize("stride", [1, 3, 7])
def test_rewards_telescope_with_skipped_and_repeated_estimates(
    stride: int,
) -> None:
    """Negative instantaneous drag cannot inflate the sum of ratio changes."""
    force_pairs = np.array([[400, -5], [-20, 80], [150, 20]] * 7)
    estimate = force_mean_filter()
    reward = _rewards()
    state = FlowGamesEnvironmentState(agents={Agents.AGENT_0: AgentState()})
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
    expected = force_pairs[:, 0].mean() / force_pairs[:, 1].mean()
    assert sum(rewards) == pytest.approx(
        expected
    ), "Sum the ratios by cancellation"
    assert state.agents[Agents.AGENT_0].cumulative_reward == pytest.approx(
        expected
    ), "The environment's cumulative reward is the final force ratio"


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


@pytest.mark.parametrize("drag", [-2.0, 0.0, 0.5, 1.0])
def test_insufficient_mean_drag_is_rejected_after_warmup(drag: float) -> None:
    """Reject unreliable mean drag instead of flooring the denominator."""
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState(n_observations=1)},
        latest_measurements={Topics.FORCE_MEAN: [10, drag, 3]},
    )
    with pytest.raises(ValueError, match="mean drag"):
        _rewards()(state)


@pytest.mark.parametrize("agent", ["dreamer", "ppo", "replay", "static"])
def test_objective_wires_estimates_rewards_and_episode_lifecycle(
    agent: str,
) -> None:
    """The objective starts its producer and requires its estimates."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[f"agent={agent}", "objective=mean_lift_to_drag"],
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
        assert wrapper["obs_shapes"][Topics.FORCE_MEAN] == (
            3,
        ), "Expose means and sample count to the learner"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_readings", 0),
        ("min_readings", True),
        ("min_readings", 1.5),
        ("min_drag_mn", -1),
        ("min_drag_mn", True),
        ("min_drag_mn", float("nan")),
    ],
)
def test_invalid_reward_settings_fail_before_startup(
    field: str, value: Any
) -> None:
    """Reject settings that cannot define a warmup or positive-drag domain."""
    settings = {"min_readings": 3, "min_drag_mn": 1.0, field: value}
    with pytest.raises(ValueError, match=field):
        build_reward_fns(
            {
                "average_readings": 1,
                "window_readings": 2,
                "mean_lift_to_drag": settings,
            }
        )
