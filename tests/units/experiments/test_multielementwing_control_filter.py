"""Observation filter of multielementwing_control setup_v1.

The filter bank turns each multielementwing feedback sample into the
agent's 10-value observation: the applied pose of elements 1 and 2 and
their lift and drag. On the setup the feedback has 25 values; in
simulation the generic actuator echoes only the last command, 6 or 12
values and no forces.
"""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from experiments.multielementwing_control.setup_v1 import launcher_fns
from experiments.multielementwing_control.setup_v1.filters import (
    OBSERVATION_NAMES,
    observation_filter_factory,
)
from flowgames.actuation.hw.multielementwing.actuator import (
    FEEDBACK_NAMES,
    FEEDBACK_SIZE,
)


def _feedback(**values: float) -> np.ndarray:
    """A 25-value feedback sample with some named entries set."""
    sample = np.zeros(FEEDBACK_SIZE)
    for name, value in values.items():
        sample[FEEDBACK_NAMES.index(name)] = value
    return sample


def test_observation_names_are_the_pose_and_forces_of_elements_1_and_2() -> (
    None
):
    """The observation is x1 y1 t1 x2 y2 t2 L1 D1 L2 D2, in that order."""
    assert OBSERVATION_NAMES == (
        "x1",
        "y1",
        "t1",
        "x2",
        "y2",
        "t2",
        "L1",
        "D1",
        "L2",
        "D2",
    ), "The agent observes the pose and load cells of elements 1 and 2"


def test_hardware_feedback_selects_pose_and_forces_in_order() -> None:
    """Indices 0-5 and 12-15 of the feedback, in observation order."""
    sample = np.arange(FEEDBACK_SIZE, dtype=float) / 100.0
    observation = observation_filter_factory()(sample)
    expected = [sample[FEEDBACK_NAMES.index(n)] for n in OBSERVATION_NAMES]
    assert observation.tolist() == pytest.approx(
        expected
    ), "Each observation value must be its named feedback value"
    assert sample[[0, 1, 2, 3, 4, 5, 12, 13, 14, 15]].tolist() == (
        pytest.approx(observation.tolist())
    ), "The observation must be feedback indices 0-5 and 12-15"


def test_elements_3_and_4_and_the_flags_stay_out() -> None:
    """Parked elements, their forces and the flags never reach the agent."""
    sample = _feedback(x3=0.9, t4=0.9, L3=5.0, D4=5.0, adc_error=1.0)
    observation = observation_filter_factory()(sample)
    assert observation.shape == (
        len(OBSERVATION_NAMES),
    ), "The observation always has 10 values"
    assert not observation.any(), "Only elements 1 and 2 may be observed"


def test_bootstrap_gives_zeros() -> None:
    """The episode-start call with None gives a 10-value zero observation."""
    observation = observation_filter_factory()(None)
    assert observation.tolist() == [0.0] * len(
        OBSERVATION_NAMES
    ), "The bootstrap observation must have the observation's shape"


@pytest.mark.parametrize("size", [0, 6, 12])
def test_simulated_feedback_gives_the_pose_and_zero_forces(size: int) -> None:
    """Simulated feedback has no forces: the pose present, zeros elsewhere."""
    sample = np.linspace(-1.0, 1.0, size) if size else np.zeros(0)
    observation = observation_filter_factory()(sample)
    pose = list(sample[:6]) + [0.0] * (6 - min(size, 6))
    assert observation.tolist() == pytest.approx(
        pose + [0.0] * 4
    ), "The observation must hold the commanded pose and zero forces"


def test_nan_forces_hold_the_last_valid_value() -> None:
    """A force flagged by adc_error repeats its last finite value."""
    keep = observation_filter_factory()
    keep(_feedback(L1=1.0, D1=2.0, L2=3.0, D2=4.0))
    observation = keep(
        _feedback(t1=0.4, L1=math.nan, D1=2.5, L2=math.nan, D2=math.nan)
    )
    forces = observation[OBSERVATION_NAMES.index("L1") :].tolist()
    assert forces == [
        1.0,
        2.5,
        3.0,
        4.0,
    ], "Each NaN force must hold its last valid value, the others update"
    assert observation[OBSERVATION_NAMES.index("t1")] == pytest.approx(
        0.4
    ), "The pose is taken from the sample with the ADC error"


def test_nan_force_before_any_valid_one_is_zero() -> None:
    """Without an earlier valid value a NaN force is observed as 0."""
    observation = observation_filter_factory()(_feedback(L1=math.nan))
    assert np.isfinite(observation).all(), "The agent must never see NaN"
    assert (
        observation[OBSERVATION_NAMES.index("L1")] == 0.0
    ), "A force with no valid value yet is 0"


def test_each_factory_call_starts_fresh() -> None:
    """A new filter forgets the forces another filter held."""
    first = observation_filter_factory()
    first(_feedback(L1=1.0))
    observation = observation_filter_factory()(_feedback(L1=math.nan))
    assert (
        observation[OBSERVATION_NAMES.index("L1")] == 0.0
    ), "Filter state must not leak between factory calls"


def test_a_list_input_is_accepted() -> None:
    """Feedback that arrives as a list is filtered like an array."""
    observation = observation_filter_factory()(list(_feedback(x1=0.2)))
    assert observation[0] == pytest.approx(0.2), "Lists must be accepted"


def test_the_filter_bank_launcher_uses_the_observation_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experiment's filter bank runs with the observation filter."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        launcher_fns,
        "_launch_filter_bank_base",
        lambda *args, **kwargs: calls.append(kwargs),
    )
    launcher_fns.launch_filter_bank({}, MagicMock(), MagicMock())
    assert [call["filter_fn_factory"] for call in calls] == [
        observation_filter_factory
    ], "The filter bank must build its filter with the observation factory"
