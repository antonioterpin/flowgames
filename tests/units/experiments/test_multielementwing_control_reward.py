"""Instantaneous lift-to-drag rewards from selected multielement forces."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from experiments.multielementwing_control.setup_v1.configs.network import Topics
from experiments.multielementwing_control.setup_v1.reward_fns import (
    build_reward_fns,
)
from flowgames.actuation.multielementwing.feedback import (
    FEEDBACK_NAMES,
    FEEDBACK_SIZE,
)
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState

_AGENT = "agent0"
_LIFT = [FEEDBACK_NAMES.index("L1"), FEEDBACK_NAMES.index("L2")]
_DRAG = [FEEDBACK_NAMES.index("D1"), FEEDBACK_NAMES.index("D2")]
_ERROR = FEEDBACK_NAMES.index("adc_error")


def _sample(lift: float, drag: float, *, adc_error: bool = False) -> np.ndarray:
    """Split the forces evenly across two wings."""
    sample = np.zeros(FEEDBACK_SIZE)
    sample[_LIFT] = lift / 2
    sample[_DRAG] = drag / 2
    sample[_ERROR] = float(adc_error)
    return sample


def _state(feedback: object) -> FlowGamesEnvironmentState:
    """State with two delivered observations and the latest feedback."""
    return FlowGamesEnvironmentState(
        agents={_AGENT: AgentState(n_observations=2)},
        latest_measurements={Topics.FEEDBACK: feedback},
    )


def _reward(
    min_drag: float = 0.01,
    *,
    lift_sign: float = 1.0,
    drag_sign: float = 1.0,
) -> Callable[[FlowGamesEnvironmentState], float]:
    """Score the test's two wings with an explicit denominator floor."""
    return build_reward_fns(
        agent_id=_AGENT,
        active_elements=2,
        min_drag=min_drag,
        lift_sign=lift_sign,
        drag_sign=drag_sign,
    )["lift_to_drag"]


def test_reward_uses_only_the_current_force_sums() -> None:
    """Each observation scores its ratio independently of previous forces."""
    reward = _reward()
    values = [
        reward(_state(_sample(lift, drag)))
        for lift, drag in [(100, 1), (3, 2), (9, 3)]
    ]
    assert values == pytest.approx(
        [100, 1.5, 3]
    ), "Use each observation's summed lift and drag"


@pytest.mark.parametrize("bad_reading", ["adc_error", "nan", "missing"])
def test_invalid_forces_earn_zero_without_reusing_the_previous_reward(
    bad_reading: str,
) -> None:
    """An invalid reading cannot earn reward from a preceding valid sample."""
    reward = _reward()
    reward(_state(_sample(4.0, 2.0)))
    sample = _sample(100.0, 1.0, adc_error=bad_reading == "adc_error")
    if bad_reading == "nan":
        sample[_DRAG[0]] = math.nan
    elif bad_reading == "missing":
        sample = np.ones(6)
    assert (
        reward(_state(sample)) == 0.0
    ), "Invalid selected forces earn no reward"
    assert (
        reward(_state(_sample(3.0, 1.0))) == 3.0
    ), "Resume scoring when forces are valid"


@pytest.mark.parametrize("drag", [0.001, 0.0, -1.0])
def test_drag_below_the_bound_is_raised_to_it(drag: float) -> None:
    """The ratio divides by min_drag when summed drag is below it."""
    value = _reward(min_drag=0.5)(_state(_sample(1.0, drag)))
    assert value == pytest.approx(
        2.0
    ), "Bound the denominator so the ratio stays finite"


def test_signs_flip_lift_and_drag() -> None:
    """Force signs apply before summing and flooring the denominator."""
    value = _reward(lift_sign=-1.0, drag_sign=-1.0)(_state(_sample(-3.0, -2.0)))
    assert value == pytest.approx(1.5), "Flip both measured force signs"


@pytest.mark.parametrize("active_elements", [2, 3, 4])
def test_the_reward_sums_the_forces_of_the_active_elements(
    active_elements: int,
) -> None:
    """Lift and drag of active elements count; parked ones do not."""
    reward = build_reward_fns(
        agent_id=_AGENT,
        active_elements=active_elements,
        min_drag=0.01,
    )["lift_to_drag"]
    sample = np.zeros(FEEDBACK_SIZE)
    for element in range(1, 5):
        sample[FEEDBACK_NAMES.index(f"L{element}")] = element
        sample[FEEDBACK_NAMES.index(f"D{element}")] = 1.0
    lift = sum(range(1, active_elements + 1))
    assert reward(_state(sample)) == pytest.approx(
        lift / active_elements
    ), "Sum active forces before taking the ratio"


@pytest.mark.parametrize("min_drag", [0.0, -1.0, math.inf, math.nan, True])
def test_invalid_drag_bounds_are_rejected(min_drag: float) -> None:
    """The denominator floor must be a finite positive measurement."""
    with pytest.raises(ValueError, match="min_drag"):
        _reward(min_drag=min_drag)


@pytest.mark.parametrize("sign", [0.0, 2.0, math.inf, math.nan, True])
@pytest.mark.parametrize("field", ["lift_sign", "drag_sign"])
def test_invalid_force_signs_are_rejected(field: str, sign: float) -> None:
    """Force signs can only preserve or flip a measurement."""
    with pytest.raises(ValueError, match=field):
        _reward(**{field: sign})
