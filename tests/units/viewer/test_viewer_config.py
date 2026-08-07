"""Tests for the viewer's config-to-spec builders.

The viewer is configured by YAML: ``streams`` become image streams whose
transform is resolved by name, ``panels`` flatten into the numeric series
the buffer records, and the same panels build the layout the frontend
draws. These are the three pure functions between that YAML and the
running page, so a config typo has to surface here rather than as an
empty panel at the bench.
"""

from __future__ import annotations

from typing import Any

import pytest

from flowgames.rates import DEFAULT_UI_HZ
from flowgames.viewer.app import (
    _SERIES_COLORS,
    TRANSFORMS,
    _build_layout,
    _series_specs,
    build_stream_config,
)


def _panel_config() -> dict[str, Any]:
    """A config with one panel carrying two series."""
    return {
        "panels": [
            {
                "name": "motors",
                "unit": "rpm",
                "series": [
                    {"label": "cmd", "topic": "/cmd", "kind": "scalar"},
                    {
                        "label": "fb",
                        "topic": "/fb",
                        "kind": "feedback",
                        "index": 2,
                        "scale": 0.5,
                    },
                ],
            }
        ]
    }


def test_stream_config_resolves_a_named_transform() -> None:
    """A stream's transform name resolves to the callable it names."""
    config = {
        "streams": [
            {
                "name": "flow",
                "topic": "/flow",
                "kind": "flow",
                "transform": "flow_viz",
            }
        ]
    }

    built = build_stream_config(config)

    (spec,) = built.streams
    assert (
        spec.transform is TRANSFORMS["flow_viz"]
    ), "A named transform must resolve to the registered callable"


def test_stream_config_rejects_an_unknown_transform() -> None:
    """A typo'd transform fails at build time, not as a blank stream."""
    config = {
        "streams": [
            {
                "name": "flow",
                "topic": "/flow",
                "kind": "flow",
                "transform": "flow_vis",  # deliberate typo
            }
        ]
    }

    with pytest.raises(ValueError, match="Unknown transform 'flow_vis'"):
        build_stream_config(config)


def test_stream_config_leaves_an_untransformed_stream_raw() -> None:
    """A stream without a transform is served as received."""
    built = build_stream_config(
        {"streams": [{"name": "cam", "topic": "/img", "kind": "image"}]}
    )

    (spec,) = built.streams
    assert spec.transform is None, "An absent transform must stay None"
    assert (
        spec.shape is None
    ), f"An absent shape must stay None, got {spec.shape}"


def test_stream_config_reads_an_explicit_shape() -> None:
    """A configured shape becomes the tuple the buffer resizes to."""
    built = build_stream_config(
        {
            "streams": [
                {
                    "name": "cam",
                    "topic": "/img",
                    "kind": "image",
                    "shape": [64, 48],
                }
            ]
        }
    )

    (spec,) = built.streams
    assert spec.shape == (
        64,
        48,
    ), f"A configured shape must become a tuple, got {spec.shape}"


def test_stream_config_without_streams_is_empty() -> None:
    """A config with no streams builds without inventing any."""
    built = build_stream_config({})

    assert built.streams == [], f"No streams configured, got {built.streams}"
    assert built.series == [], f"No panels configured, got {built.series}"


def test_series_are_keyed_by_panel_and_label() -> None:
    """A series key is ``<panel>/<label>``, which the frontend indexes by."""
    series = _series_specs(_panel_config())

    assert [s.name for s in series] == [
        "motors/cmd",
        "motors/fb",
    ], f"Series keys must be panel-qualified, got {[s.name for s in series]}"


def test_series_carry_their_extraction_settings() -> None:
    """kind, index and scale reach the spec that extracts the scalar."""
    command, feedback = _series_specs(_panel_config())

    assert command.kind == "scalar", f"kind must survive, got {command.kind}"
    assert feedback.index == 2, f"index must survive, got {feedback.index}"
    assert feedback.scale == pytest.approx(
        0.5
    ), f"scale must survive, got {feedback.scale}"


def test_series_defaults_index_and_scale() -> None:
    """An unconfigured series reads element 0 unscaled."""
    (spec,) = _series_specs(
        {
            "panels": [
                {
                    "name": "p",
                    "series": [{"label": "s", "topic": "/t", "kind": "scalar"}],
                }
            ]
        }
    )

    assert spec.index == 0, f"index must default to 0, got {spec.index}"
    assert spec.scale == pytest.approx(
        1.0
    ), f"scale must default to 1.0, got {spec.scale}"


def test_layout_defaults_match_the_frontend() -> None:
    """An empty config still produces every key the template reads."""
    layout = _build_layout({})

    assert layout["title"] == "FlowGames viewer", "The title must default"
    assert layout["panels_title"] == "Motors", "The panels title must default"
    assert layout["ui_hz"] == pytest.approx(DEFAULT_UI_HZ), (
        "the browser refresh must default to the shared rate, so the\n"
        f" viewer and the dashboard redraw alike, got {layout['ui_hz']}"
    )
    assert layout["window_seconds"] == pytest.approx(
        20
    ), "window_seconds must default to 20"
    assert layout["panels"] == [], "No panels configured means none drawn"


def test_layout_assigns_a_colour_per_series() -> None:
    """Series take successive palette colours so a panel stays readable."""
    layout = _build_layout(_panel_config())

    (panel,) = layout["panels"]
    assert [s["color"] for s in panel["series"]] == [
        _SERIES_COLORS[0],
        _SERIES_COLORS[1],
    ], f"Series must take successive colours, got {panel['series']}"


def test_layout_cycles_the_palette_when_it_runs_out() -> None:
    """A panel with more series than colours wraps rather than failing."""
    count = len(_SERIES_COLORS) + 1
    config = {
        "panels": [
            {
                "name": "p",
                "series": [
                    {"label": f"s{i}", "topic": "/t", "kind": "scalar"}
                    for i in range(count)
                ],
            }
        ]
    }

    (panel,) = _build_layout(config)["panels"]

    assert (
        panel["series"][-1]["color"] == _SERIES_COLORS[0]
    ), "The palette must wrap, not run off its end"


def test_layout_keys_match_the_series_specs() -> None:
    """The layout's keys are the ones the buffer stores series under."""
    config = _panel_config()

    layout_keys = [
        s["key"]
        for panel in _build_layout(config)["panels"]
        for s in panel["series"]
    ]

    assert layout_keys == [
        s.name for s in _series_specs(config)
    ], "A layout key the buffer does not store would draw an empty plot"
