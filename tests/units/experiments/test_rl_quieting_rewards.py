"""The rl_quieting image-based reward (``rl_quieting/shared/flow_rewards.py``).

A flow field is masked to the configured region, reduced to one number
by the configured quantity and reduction, and turned into a reward by
the configured sense, reference and scale. The tests pin each of those
choices on hand-built fields, plus the reset-time baseline collection.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.rl_quieting.shared.flow_rewards import (
    QUANTITIES,
    REDUCTIONS,
    FlowMetric,
    FlowReward,
    FlowRewardSpec,
    Region,
    collect_flow_reference,
)
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState

_TOPIC = "vision.flow"
_AGENT = "agent0"
_REF_KEY = "flow_reference"


def _uniform(u: float, v: float, shape: tuple[int, int] = (8, 8)) -> np.ndarray:
    """A uniform (H, W, 2) field."""
    flow = np.zeros((*shape, 2), dtype=np.float32)
    flow[..., 0] = u
    flow[..., 1] = v
    return flow


def _state(
    flow: np.ndarray | None,
    *,
    n_steps: int = 1,
    extra: dict | None = None,
) -> FlowGamesEnvironmentState:
    """An env state holding ``flow`` on the reward topic."""
    measurements = {} if flow is None else {_TOPIC: flow}
    return FlowGamesEnvironmentState(
        agents={_AGENT: AgentState(n_steps=n_steps)},
        latest_measurements=measurements,
        extra=dict(extra or {}),
    )


def _spec(**overrides: object) -> FlowRewardSpec:
    """A spec from the config mapping, with ``overrides`` applied."""
    cfg: dict[str, object] = {"quantity": "magnitude", "reduce": "mean"}
    cfg.update(overrides)
    return FlowRewardSpec.from_config(cfg)


def test_full_region_mask_covers_the_whole_field() -> None:
    """No boxes means every grid cell is scored."""
    mask = Region(boxes=()).mask((4, 6))
    assert mask.shape == (4, 6), "The mask must follow the field's grid"
    assert mask.all(), "An empty region must select the whole field"


def test_region_boxes_are_normalized_x_then_y() -> None:
    """A box is (x0, y0, x1, y1) in [0, 1], x along columns, y along rows."""
    mask = Region(boxes=((0.5, 0.0, 1.0, 0.25),)).mask((8, 8))
    expected = np.zeros((8, 8), dtype=bool)
    expected[0:2, 4:8] = True
    np.testing.assert_array_equal(
        mask, expected, err_msg="The box must select its own columns/rows"
    )


def test_region_boxes_are_resolution_independent() -> None:
    """The same box selects the same fraction of any grid."""
    region = Region(boxes=((0.25, 0.25, 0.75, 0.75),))
    for size in (8, 16, 64):
        assert region.mask((size, size)).mean() == pytest.approx(
            0.25
        ), "A normalized box must cover the same area at every resolution"


def test_region_union_of_boxes() -> None:
    """Several boxes select their union."""
    region = Region(boxes=((0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)))
    assert region.mask((8, 8)).sum() == 32, "Boxes must combine as a union"


@pytest.mark.parametrize(
    "box",
    [(0.5, 0.0, 0.4, 1.0), (0.0, 0.0, 1.2, 1.0), (-0.1, 0.0, 1.0, 1.0)],
)
def test_region_rejects_malformed_boxes(
    box: tuple[float, float, float, float],
) -> None:
    """A box must be ordered and inside the unit square."""
    with pytest.raises(ValueError, match="box"):
        Region(boxes=(box,))


def test_region_box_smaller_than_a_cell_still_selects_one() -> None:
    """A tiny box on a coarse grid keeps at least the cell it falls in."""
    mask = Region(boxes=((0.5, 0.5, 0.51, 0.51),)).mask((4, 4))
    assert mask.sum() == 1, "A region must never be empty on a coarse grid"


@pytest.mark.parametrize(
    ("quantity", "expected"),
    [
        ("magnitude", 5.0),
        ("kinetic_energy", 12.5),
        ("u", 3.0),
        ("v", -4.0),
        ("abs_u", 3.0),
        ("abs_v", 4.0),
    ],
)
def test_pointwise_quantities_on_a_uniform_field(
    quantity: str, expected: float
) -> None:
    """Each pointwise quantity has its textbook value on (3, -4)."""
    metric = FlowMetric(_spec(quantity=quantity))
    assert metric(_uniform(3.0, -4.0)) == pytest.approx(
        expected
    ), f"'{quantity}' of a uniform (3, -4) field is wrong"


def test_vorticity_of_solid_body_rotation() -> None:
    """U = -y, v = x rotates at a vorticity of 2 everywhere."""
    size = 16
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    flow = np.stack([-y, x], axis=-1)
    assert FlowMetric(_spec(quantity="vorticity"))(flow) == pytest.approx(
        2.0
    ), "Solid-body rotation has vorticity 2"
    assert FlowMetric(_spec(quantity="enstrophy"))(flow) == pytest.approx(
        2.0
    ), "Enstrophy is half the squared vorticity"


def test_uniform_field_has_no_vorticity() -> None:
    """A uniform stream carries no rotation."""
    metric = FlowMetric(_spec(quantity="vorticity", reduce="rms"))
    assert metric(_uniform(1.0, 2.0)) == pytest.approx(
        0.0
    ), "A uniform field must have zero vorticity"


@pytest.mark.parametrize(
    ("reduce", "expected"),
    [
        ("mean", 2.0),
        ("rms", np.sqrt(14.0 / 3.0)),
        ("max", 3.0),
        ("median", 2.0),
    ],
)
def test_reductions(reduce: str, expected: float) -> None:
    """Each reduction collapses the region's values as named."""
    flow = np.zeros((1, 3, 2), dtype=np.float32)
    flow[0, :, 0] = [1.0, 2.0, 3.0]
    metric = FlowMetric(_spec(quantity="u", reduce=reduce))
    assert metric(flow) == pytest.approx(
        expected
    ), f"The '{reduce}' reduction is wrong"


def test_metric_scores_only_the_region() -> None:
    """Flow outside the region does not change the metric."""
    flow = _uniform(0.0, 0.0)
    flow[:, 4:, 0] = 10.0  # fast right half
    left = FlowMetric(_spec(region={"boxes": [[0.0, 0.0, 0.5, 1.0]]}))
    right = FlowMetric(_spec(region={"boxes": [[0.5, 0.0, 1.0, 1.0]]}))
    assert left(flow) == pytest.approx(0.0), "The left half is still"
    assert right(flow) == pytest.approx(10.0), "The right half moves at 10"


def test_fluctuation_is_zero_for_a_steady_flow() -> None:
    """A steady flow has no fluctuation however fast it is."""
    metric = FlowMetric(_spec(quantity="fluctuation"))
    values = [metric(_uniform(7.0, 1.0)) for _ in range(5)]
    assert values[-1] == pytest.approx(0.0), "A steady field must not fluctuate"


def test_fluctuation_measures_departure_from_the_running_mean() -> None:
    """Fluctuation is the distance from the exponential running mean."""
    metric = FlowMetric(_spec(quantity="fluctuation", fluctuation_alpha=0.5))
    metric(_uniform(0.0, 0.0))  # mean -> 0
    # The mean is updated after scoring, so this sample is 4 from it.
    assert metric(_uniform(4.0, 0.0)) == pytest.approx(
        4.0
    ), "Fluctuation must be scored against the mean before this sample"
    # The mean is now 0.5 * 0 + 0.5 * 4 = 2.
    assert metric(_uniform(4.0, 0.0)) == pytest.approx(
        2.0
    ), "The running mean must follow the configured alpha"


def test_fluctuation_reset_forgets_the_mean() -> None:
    """After a reset the first sample defines the mean again."""
    metric = FlowMetric(_spec(quantity="fluctuation"))
    metric(_uniform(0.0, 0.0))
    metric.reset()
    assert metric(_uniform(9.0, 0.0)) == pytest.approx(
        0.0
    ), "A reset must drop the previous running mean"


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"quantity": "nope"}, "quantity"),
        ({"reduce": "nope"}, "reduce"),
        ({"sense": "sideways"}, "sense"),
        ({"reference": "yesterday"}, "reference"),
        ({"fluctuation_alpha": 0.0}, "fluctuation_alpha"),
        ({"unknown_key": 1}, "unknown_key"),
    ],
)
def test_spec_rejects_unknown_choices(cfg: dict, match: str) -> None:
    """A misspelt config fails at build time, not mid-run."""
    with pytest.raises(ValueError, match=match):
        _spec(**cfg)


def test_registries_are_exposed_for_extension() -> None:
    """Every documented quantity and reduction is registered by name."""
    assert {
        "magnitude",
        "kinetic_energy",
        "u",
        "v",
        "vorticity",
        "enstrophy",
        "fluctuation",
        "turbulent_kinetic_energy",
    } <= set(QUANTITIES), "A documented quantity is missing"
    assert {"mean", "rms", "max", "median"} <= set(
        REDUCTIONS
    ), "A documented reduction is missing"


def test_minimize_rewards_a_quieter_field() -> None:
    """Minimizing gives the negated metric without a reference."""
    reward = FlowReward(_spec(sense="minimize"), flow_topic=_TOPIC)
    assert reward(_state(_uniform(3.0, 4.0))) == pytest.approx(
        -5.0
    ), "Minimize without reference must return -metric"


def test_maximize_rewards_a_faster_field() -> None:
    """Maximizing gives the metric itself without a reference."""
    reward = FlowReward(_spec(sense="maximize"), flow_topic=_TOPIC)
    assert reward(_state(_uniform(3.0, 4.0))) == pytest.approx(
        5.0
    ), "Maximize without reference must return +metric"


def test_scale_multiplies_the_reward() -> None:
    """The configured scale multiplies the final reward."""
    reward = FlowReward(_spec(scale=0.1), flow_topic=_TOPIC)
    assert reward(_state(_uniform(3.0, 4.0))) == pytest.approx(
        -0.5
    ), "Scale must multiply the reward"


def test_baseline_reward_is_reference_minus_metric() -> None:
    """Against a baseline, quieting below it is positive reward."""
    reward = FlowReward(
        _spec(reference="baseline"),
        flow_topic=_TOPIC,
        reference_key=_REF_KEY,
    )
    state = _state(_uniform(3.0, 4.0), extra={_REF_KEY: 8.0})
    assert reward(state) == pytest.approx(
        3.0
    ), "A field 3 below the baseline must score +3 when minimizing"


def test_normalized_baseline_reward_is_relative() -> None:
    """Normalizing divides by the baseline, so the reward is a fraction."""
    reward = FlowReward(
        _spec(reference="baseline", normalize=True),
        flow_topic=_TOPIC,
        reference_key=_REF_KEY,
    )
    state = _state(_uniform(3.0, 4.0), extra={_REF_KEY: 10.0})
    assert reward(state) == pytest.approx(
        0.5
    ), "Half the baseline must score +0.5 when normalized"


def test_baseline_reward_requires_the_reference() -> None:
    """A baseline reward before the reset collected it is an error."""
    reward = FlowReward(
        _spec(reference="baseline"),
        flow_topic=_TOPIC,
        reference_key=_REF_KEY,
    )
    with pytest.raises(KeyError, match=_REF_KEY):
        reward(_state(_uniform(1.0, 0.0)))


def test_baseline_spec_requires_a_reference_key() -> None:
    """A baseline reward must be told where the reference lives."""
    with pytest.raises(ValueError, match="reference_key"):
        FlowReward(_spec(reference="baseline"), flow_topic=_TOPIC)


def test_missing_flow_scores_zero() -> None:
    """Before the first flow arrives the reward is neutral."""
    reward = FlowReward(_spec(), flow_topic=_TOPIC)
    assert reward(_state(None)) == 0.0, "No flow yet must give zero reward"


def test_fluctuation_reward_resets_with_the_episode() -> None:
    """A new episode (step counter going back) restarts the running mean."""
    reward = FlowReward(
        _spec(quantity="fluctuation", sense="maximize"), flow_topic=_TOPIC
    )
    reward(_state(_uniform(0.0, 0.0), n_steps=10))
    # Same episode: 5 away from the mean of 0.
    assert reward(_state(_uniform(5.0, 0.0), n_steps=11)) == pytest.approx(
        5.0
    ), "Within an episode the mean must carry over"
    # New episode: the first sample defines the mean.
    assert reward(_state(_uniform(5.0, 0.0), n_steps=1)) == pytest.approx(
        0.0
    ), "A new episode must restart the running mean"


def test_reference_collection_averages_the_metric() -> None:
    """The baseline is the mean metric over the collected samples."""
    metric = FlowMetric(_spec())
    state = _state(None)
    metrics: dict = {}
    for value in (1.0, 2.0, 3.0):
        state, metrics = collect_flow_reference(
            state,
            _uniform(value, 0.0),
            metric=metric,
            output_key=_REF_KEY,
            n_samples=3,
        )
    assert state.extra[_REF_KEY] == pytest.approx(
        2.0
    ), "The reference must average the samples"
    assert state.extra["ready"] is True, "Collection must mark the reset ready"
    assert metrics == {_REF_KEY: pytest.approx(2.0)}, "The metric is reported"
    assert set(state.extra) == {
        _REF_KEY,
        "ready",
    }, "Collection must clean up its bookkeeping keys"


def test_reference_collection_skips_warmup_samples() -> None:
    """Warm-up samples prime the metric but are not averaged."""
    metric = FlowMetric(_spec())
    state = _state(None)
    for value in (100.0, 1.0, 3.0):
        state, _ = collect_flow_reference(
            state,
            _uniform(value, 0.0),
            metric=metric,
            output_key=_REF_KEY,
            n_samples=2,
            skip_samples=1,
        )
    assert state.extra[_REF_KEY] == pytest.approx(
        2.0
    ), "Skipped samples must not enter the reference"


def test_reference_collection_restarts_the_metric_each_reset() -> None:
    """Each reset's collection starts a fresh running mean."""
    metric = FlowMetric(_spec(quantity="fluctuation"))
    metric(_uniform(50.0, 0.0))  # stale mean from an earlier reset
    state = _state(None)
    state, _ = collect_flow_reference(
        state,
        _uniform(0.0, 0.0),
        metric=metric,
        output_key=_REF_KEY,
        n_samples=1,
    )
    assert state.extra[_REF_KEY] == pytest.approx(
        0.0
    ), "Collection must not inherit a previous running mean"
