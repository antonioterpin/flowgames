"""Windowed lift-to-drag reward of multielementwing_control setup_v1.

The reward is the mean lift of elements 1 and 2 over the last steps
divided by their mean drag, read from the multielementwing feedback.
Samples with an ADC error are left out, the drag mean has a lower bound
so the ratio stays finite, and the window empties when a new episode
starts. The experiment binds it to its feedback topic with the window
and bound of its Hydra config.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from experiments.multielementwing_control.setup_v1.configs.network import (
    Topics,
)
from experiments.multielementwing_control.setup_v1.reward_fns import (
    build_reward_fns,
    window_steps,
)
from experiments.shared.rewards import make_lift_to_drag_reward
from flowgames.actuation.hw.multielementwing.actuator import (
    FEEDBACK_NAMES,
    FEEDBACK_SIZE,
)
from flowgames.environment.state import (
    AgentState,
    FlowGamesEnvironmentState,
)

_TOPIC = "multielementwing.feedback"
_AGENT = "agent0"
_LIFT = [FEEDBACK_NAMES.index("L1"), FEEDBACK_NAMES.index("L2")]
_DRAG = [FEEDBACK_NAMES.index("D1"), FEEDBACK_NAMES.index("D2")]
_ERROR = FEEDBACK_NAMES.index("adc_error")

Reward = Callable[[FlowGamesEnvironmentState], float]


def _sample(lift: float, drag: float, *, adc_error: bool = False) -> np.ndarray:
    """Feedback with L1 = L2 = lift / 2 and D1 = D2 = drag / 2."""
    sample = np.zeros(FEEDBACK_SIZE)
    sample[_LIFT] = lift / 2
    sample[_DRAG] = drag / 2
    sample[_ERROR] = float(adc_error)
    return sample


def _state(n_steps: int, feedback: object) -> FlowGamesEnvironmentState:
    """State with the agent's step count and the latest feedback."""
    return FlowGamesEnvironmentState(
        agents={_AGENT: AgentState(n_steps=n_steps)},
        latest_measurements={_TOPIC: feedback},
    )


def _reward(window: int = 3, min_drag: float = 0.01, **signs: float) -> Reward:
    """The reward on the test topic with the given window and bound."""
    return make_lift_to_drag_reward(
        feedback_topic=_TOPIC,
        agent_id=_AGENT,
        lift_indices=_LIFT,
        drag_indices=_DRAG,
        error_index=_ERROR,
        window_steps=window,
        min_drag=min_drag,
        **signs,
    )


def _run(
    reward: Reward, samples: Sequence[object], first_step: int = 0
) -> float:
    """Feed one sample per step and return the last reward."""
    value = math.nan
    for step, sample in enumerate(samples, start=first_step):
        value = reward(_state(step, sample))
    return value


def test_reward_is_the_ratio_of_the_window_means() -> None:
    """mean(L1 + L2) / mean(D1 + D2) over the last window_steps samples."""
    samples = [_sample(100.0, 1.0), _sample(2.0, 1.0)]
    samples += [_sample(lift, drag) for lift, drag in [(3, 2), (6, 4), (9, 3)]]
    value = _run(_reward(window=3), samples)
    assert value == pytest.approx(
        (3 + 6 + 9) / (2 + 4 + 3)
    ), "Only the last three samples may count, as a ratio of means"


def test_samples_with_an_adc_error_are_left_out() -> None:
    """A sample flagged adc_error, or with a NaN force, is skipped."""
    nan_drag = _sample(2.0, 1.0)
    nan_drag[_DRAG[0]] = math.nan
    samples = [
        _sample(4.0, 2.0),
        _sample(100.0, 1.0, adc_error=True),
        nan_drag,
    ]
    value = _run(_reward(window=3), samples)
    assert value == pytest.approx(
        2.0
    ), "Only the valid sample may enter the window"


@pytest.mark.parametrize("drag", [0.001, 0.0, -1.0])
def test_drag_mean_below_the_bound_is_raised_to_it(drag: float) -> None:
    """The ratio divides by min_drag when the drag mean is below it."""
    value = _run(_reward(window=2, min_drag=0.5), [_sample(1.0, drag)] * 2)
    assert value == pytest.approx(
        1.0 / 0.5
    ), "The drag mean must be bounded below so the ratio stays finite"


def test_window_empties_at_a_new_episode() -> None:
    """When the step count drops, samples of the last episode are dropped."""
    reward = _reward(window=3)
    _run(reward, [_sample(100.0, 1.0)] * 3, first_step=0)
    value = _run(reward, [_sample(2.0, 1.0)], first_step=0)
    assert value == pytest.approx(
        2.0
    ), "The first reward of an episode must use only that episode"


def test_empty_window_gives_zero() -> None:
    """Before any valid sample the reward is 0."""
    value = _run(_reward(), [_sample(5.0, 1.0, adc_error=True)])
    assert value == 0.0, "No valid sample yet means no lift-to-drag ratio"


@pytest.mark.parametrize("size", [0, 6, 12])
def test_feedback_without_forces_gives_zero(size: int) -> None:
    """Simulated feedback has no forces: lift 0, drag at its bound."""
    value = _run(_reward(), [np.ones(size)] * 3)
    assert value == 0.0, "Missing forces must count as 0 and stay finite"


def test_signs_flip_lift_and_drag() -> None:
    """lift_sign and drag_sign multiply the measured forces."""
    value = _run(
        _reward(window=1, lift_sign=-1.0, drag_sign=-1.0),
        [_sample(-3.0, -2.0)],
    )
    assert value == pytest.approx(
        1.5
    ), "Flipped signs must turn the measured forces around"


@pytest.mark.parametrize(
    ("window", "min_drag", "match"),
    [(0, 0.01, "window_steps"), (3, 0.0, "min_drag"), (3, -1.0, "min_drag")],
)
def test_invalid_window_or_bound_is_rejected(
    window: int, min_drag: float, match: str
) -> None:
    """The window needs a sample, and the bound must be positive."""
    with pytest.raises(ValueError, match=match):
        _reward(window=window, min_drag=min_drag)


def test_window_of_half_a_second_is_15_steps_at_30_hz() -> None:
    """window_s is converted to steps at the control rate."""
    assert window_steps(0.5, 30.0) == 15, "0.5 s at 30 Hz is 15 steps"
    assert window_steps(0.01, 30.0) == 1, "A window holds at least 1 step"


def test_the_experiment_reward_uses_its_config() -> None:
    """The registry reads the feedback topic with the config's 15 steps."""
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    reward = build_reward_fns(
        agent_id=_AGENT,
        active_elements=int(cfg.active_elements),
        control_hz=float(cfg.control_hz),
        **dict(cfg.reward),
    )["lift_to_drag"]
    samples = [_sample(100.0, 1.0)] + [_sample(2.0, 1.0)] * 15
    value = 0.0
    for step, sample in enumerate(samples):
        value = reward(
            FlowGamesEnvironmentState(
                agents={_AGENT: AgentState(n_steps=step)},
                latest_measurements={Topics.FEEDBACK: sample},
            )
        )
    assert value == pytest.approx(
        2.0
    ), "The 16th sample must push the first one out of a 15-step window"


@pytest.mark.parametrize("active_elements", [2, 3, 4])
def test_the_reward_sums_the_forces_of_the_active_elements(
    active_elements: int,
) -> None:
    """Lift and drag of elements 1..n count; the parked ones do not."""
    reward = build_reward_fns(
        agent_id=_AGENT,
        active_elements=active_elements,
        control_hz=30.0,
        window_s=0.01,
        min_drag=0.01,
    )["lift_to_drag"]
    sample = np.zeros(FEEDBACK_SIZE)
    for element in range(1, 5):
        sample[FEEDBACK_NAMES.index(f"L{element}")] = element
        sample[FEEDBACK_NAMES.index(f"D{element}")] = 1.0
    value = reward(
        FlowGamesEnvironmentState(
            agents={_AGENT: AgentState(n_steps=0)},
            latest_measurements={Topics.FEEDBACK: sample},
        )
    )
    lift = sum(range(1, active_elements + 1))
    assert value == pytest.approx(
        lift / active_elements
    ), "Only the active elements' lift and drag may enter the ratio"
