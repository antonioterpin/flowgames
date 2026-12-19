"""Shared filter configuration contracts across filtering nodes."""

from typing import Any, cast

import goggles as gg
import numpy as np
import pytest

from flowgames.actuation.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.filters import parse_filter_configs
from flowgames.loadcell.can.config import LoadCellConfig
from flowgames.torque.gsv3.config import TorqueSensorConfig

NodeConfig = (
    ActuatorConfigMultiElementWing | LoadCellConfig | TorqueSensorConfig
)


@pytest.fixture(
    params=[ActuatorConfigMultiElementWing, LoadCellConfig, TorqueSensorConfig],
    ids=["wing", "load-cell", "torque"],
)
def config_class(request: pytest.FixtureRequest) -> type[NodeConfig]:
    """Each node accepts the same declarative filter chain."""
    return request.param


def test_custom_filter_registry_is_used_for_validation() -> None:
    """Caller-provided filter names resolve without changing the defaults."""
    configs = parse_filter_configs(
        [{"type": "SensorScale", "parameters": {"scale": 3}}],
        available_filters={"SensorScale": gg.filters.ScaleFilter},
    )
    chain = gg.filters.create_concat_filter(
        configs, available_filters={"SensorScale": gg.filters.ScaleFilter}
    )
    assert float(chain(np.asarray(2.0))) == 6.0, "Use the caller's registry"
    with pytest.raises(ValueError, match="Unknown filter type: ScaleFilter"):
        parse_filter_configs(
            [{"type": "ScaleFilter", "parameters": {"scale": 3}}],
            available_filters={},
        )


@pytest.mark.parametrize("from_mapping", [False, True])
def test_node_filters_preserve_order_and_accept_typed_entries(
    config_class: type[NodeConfig], from_mapping: bool
) -> None:
    """Mapping and keyword construction produce the same usable chain."""
    entries = [
        {"type": "MinMaxFilter", "parameters": {"min_val": 0, "max_val": 4}},
        gg.filters.FilterConfig("AverageFilter", {"window_size": 2}),
    ]
    values: dict[str, Any] = {"filter_configs": entries}
    config = (
        config_class.from_config(values)
        if from_mapping
        else config_class(**values)
    )
    chain = gg.filters.create_concat_filter(config.filter_configs)
    outputs = [float(chain(np.asarray(v))) for v in (1.0, 3.0, 5.0)]

    assert outputs == [0.25, 0.5, 0.875], "Clip each sample before averaging"
    assert isinstance(entries[0], dict), "Loading must preserve caller inputs"
    assert config.filter_configs is not entries, "Keep the config list private"


@pytest.mark.parametrize("from_mapping", [False, True])
@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (None, "filter_configs must be a list"),
        ({}, "filter_configs must be a list"),
        (["AverageFilter"], r"filter_configs\[0\]"),
        ([{"parameters": {}}], r"filter_configs\[0\].*type"),
        (
            [{"type": "AverageFilter", "parameters": None}],
            r"filter_configs\[0\].*parameters",
        ),
        ([{"type": "UnknownFilter"}], "filter_configs.*Unknown filter"),
        ([{"type": "AverageFilter"}], "filter_configs.*window_size"),
        (
            [{"type": "AverageFilter", "parameters": {"window": 3}}],
            "filter_configs.*window",
        ),
        (
            [{"type": "AverageFilter", "parameters": {"window_size": 0}}],
            "filter_configs.*positive integer",
        ),
        (
            [{"type": "AverageFilter", "parameters": {"window_size": True}}],
            "filter_configs.*window_size",
        ),
        (
            [gg.filters.FilterConfig("AverageFilter", {"window_size": True})],
            "filter_configs.*window_size",
        ),
        (
            [gg.filters.FilterConfig("AverageFilter", cast(Any, None))],
            r"filter_configs\[0\].*parameters",
        ),
    ],
)
def test_invalid_filters_fail_when_any_node_config_is_loaded(
    config_class: type[NodeConfig],
    from_mapping: bool,
    entries: object,
    message: str,
) -> None:
    """Malformed filters fail consistently before devices are opened."""
    values: dict[str, Any] = {"filter_configs": entries}
    if from_mapping:
        with pytest.raises(ValueError, match=message):
            config_class.from_config(values)
    else:
        with pytest.raises(ValueError, match=message):
            config_class(**values)
