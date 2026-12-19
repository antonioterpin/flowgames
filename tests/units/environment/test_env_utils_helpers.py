"""Tests for the environment helpers around config validation.

``config_validation`` has its own suite; these cover the three helpers
beside it that the environment depends on at episode boundaries: the
reset-spec normalizer, the video-frame conditioner that feeds the episode
video buffers, and the filter compiler that builds each topic's callable.
"""

from __future__ import annotations

from typing import Any

import goggles as gg
import numpy as np
import pytest

from flowgames.environment.filters import FLOWGAMES_FILTERS
from flowgames.environment.types import FlowGamesCmd
from flowgames.environment.utils import (
    compile_environment_filters,
    convert_reset_spec_dicts_to_cmd,
    prepare_video,
    reset_step_agents,
    resolve_reset_steps,
    validate_reset_spec,
)


def test_reset_spec_converts_dict_commands() -> None:
    """A dict step becomes the FlowGamesCmd the environment dispatches."""
    spec: list[list[tuple[str, Any]]] = [
        [("motors", {"command": "stop", "data": {"hard": True}})]
    ]

    converted = convert_reset_spec_dicts_to_cmd(spec)

    (step,) = converted
    node_name, cmd = step[0]
    assert node_name == "motors", f"The node must be preserved, got {node_name}"
    assert isinstance(
        cmd, FlowGamesCmd
    ), f"A dict step must become a FlowGamesCmd, got {type(cmd).__name__}"
    assert (
        cmd.command == "stop"
    ), f"The command must survive conversion, got {cmd.command}"
    assert cmd.data == {
        "hard": True
    }, f"The payload must survive conversion, got {cmd.data}"


def test_reset_spec_defaults_missing_data_to_empty() -> None:
    """A dict step without 'data' converts with an empty payload."""
    converted = convert_reset_spec_dicts_to_cmd(
        [[("motors", {"command": "stop"})]]
    )

    _, cmd = converted[0][0]
    assert (
        cmd.data == {}
    ), f"An absent 'data' key must become an empty dict, got {cmd.data}"


def test_reset_spec_passes_through_existing_commands() -> None:
    """A step already holding a FlowGamesCmd is left as it is."""
    original = FlowGamesCmd(command="reset_state")

    converted = convert_reset_spec_dicts_to_cmd([[("vision", original)]])

    _, cmd = converted[0][0]
    assert cmd is original, "An existing FlowGamesCmd must not be rebuilt"


def test_reset_spec_preserves_step_structure() -> None:
    """Steps stay ordered and grouped, since they are applied in sequence."""
    spec: list[list[tuple[str, Any]]] = [
        [("a", {"command": "one"}), ("b", {"command": "two"})],
        [("c", {"command": "three"})],
    ]

    converted = convert_reset_spec_dicts_to_cmd(spec)

    assert [len(step) for step in converted] == [
        2,
        1,
    ], f"The step grouping must be preserved, got {converted}"
    assert [cmd.command for _, cmd in converted[0]] == [
        "one",
        "two",
    ], "Commands within a step must keep their order"


@pytest.mark.parametrize(
    ("frame_shape", "out_shape"),
    [
        ((4, 4), (4, 4)),
        ((4, 4), (4, 4, 3)),
        ((4, 4, 1), (4, 4)),
        ((4, 4, 1), (4, 4, 3)),
        ((4, 4, 3), (4, 4, 3)),
    ],
)
def test_prepare_video_returns_the_buffer_shape(
    frame_shape: tuple[int, ...], out_shape: tuple[int, ...]
) -> None:
    """Every accepted layout is conditioned to the buffer's frame shape.

    A 2D frame into a 2D buffer is the grayscale case: it carries one
    channel implicitly, and counting channels off ``shape[2]`` used to
    index past the end and raise IndexError.
    """
    frame = np.zeros(frame_shape, dtype=np.uint8)

    prepared = prepare_video(frame, out_shape=out_shape, topic="video")

    assert (
        prepared.shape == out_shape
    ), f"{frame_shape} -> {out_shape} produced {prepared.shape}"
    assert (
        prepared.dtype == np.uint8
    ), f"The buffer stores uint8, got {prepared.dtype}"


def test_prepare_video_resizes_to_the_buffer() -> None:
    """A frame of the wrong spatial size is resized, not rejected."""
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    prepared = prepare_video(frame, out_shape=(4, 6, 3), topic="video")

    assert prepared.shape == (
        4,
        6,
        3,
    ), f"The frame must be resized to the buffer, got {prepared.shape}"


def test_prepare_video_expands_grayscale_to_colour() -> None:
    """A single channel is repeated across the buffer's channels."""
    frame = np.full((2, 2, 1), 7, dtype=np.uint8)

    prepared = prepare_video(frame, out_shape=(2, 2, 3), topic="video")

    assert np.all(
        prepared == 7
    ), f"Grayscale must be repeated across channels, got {prepared}"


def test_prepare_video_scales_unit_floats_to_bytes() -> None:
    """A float frame already in [0,1] is scaled to the 0-255 buffer range."""
    frame = np.array([[0.0, 1.0], [0.5, 1.0]], dtype=np.float32)

    prepared = prepare_video(frame, out_shape=(2, 2), topic="video")

    assert prepared.max() == 255, (
        "A [0,1] float frame must scale to the byte range, got max "
        f"{prepared.max()}"
    )


def test_prepare_video_replaces_non_finite_values() -> None:
    """NaN and infinity become in-range bytes rather than propagating."""
    frame = np.array([[np.nan, np.inf], [-np.inf, 0.0]], dtype=np.float32)

    prepared = prepare_video(frame, out_shape=(2, 2), topic="video")

    assert prepared.dtype == np.uint8, "Non-finite input must still yield bytes"
    assert prepared[0, 0] == 0, f"NaN must become 0, got {prepared[0, 0]}"
    assert prepared[0, 1] == 255, f"+inf must clip, got {prepared[0, 1]}"


def test_prepare_video_rejects_a_colour_frame_for_a_2d_buffer() -> None:
    """A multi-channel frame cannot be stored in a (H,W) buffer."""
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="buffer expects 2D"):
        prepare_video(frame, out_shape=(4, 4), topic="video")


def test_prepare_video_rejects_a_channel_count_mismatch() -> None:
    """Channels that are neither equal nor expandable are an error."""
    frame = np.zeros((4, 4, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="expected 3"):
        prepare_video(frame, out_shape=(4, 4, 3), topic="video")


@pytest.mark.parametrize("shape", [(4,), (2, 2, 2, 2)])
def test_prepare_video_rejects_an_unusable_frame_rank(
    shape: tuple[int, ...],
) -> None:
    """Only 2D and 3D frames describe an image."""
    frame = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(ValueError, match="must be 2D or 3D"):
        prepare_video(frame, out_shape=(2, 2, 3), topic="video")


def test_prepare_video_rejects_an_unusable_buffer_shape() -> None:
    """The buffer's per-frame shape must itself be (H,W) or (H,W,C)."""
    frame = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="must have per-frame shape"):
        prepare_video(frame, out_shape=(4,), topic="video")


def test_compile_filters_without_config_is_empty() -> None:
    """No filter config means no topic is filtered."""
    assert (
        compile_environment_filters(None) == {}
    ), "A None config must compile to no filters"


def test_compile_filters_skips_a_topic_with_no_filters() -> None:
    """An empty list leaves the topic unfiltered, not identity-wrapped."""
    compiled = compile_environment_filters({"torque": []})

    assert (
        "torque" not in compiled
    ), f"A topic with no filters must be absent, got {compiled}"


def test_topic_filters_keep_independent_history_with_custom_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared configuration builds independent filters for each topic."""
    monkeypatch.setitem(
        FLOWGAMES_FILTERS, "SensorAverage", gg.filters.AverageFilter
    )
    configs = [{"type": "SensorAverage", "parameters": {"window_size": 2}}]
    compiled = compile_environment_filters({"lift": configs, "drag": configs})
    assert float(compiled["lift"](np.asarray(2.0))) == 2.0, "Start lift history"
    assert float(compiled["drag"](np.asarray(10.0))) == 10.0, "Isolate drag"
    assert float(compiled["lift"](np.asarray(4.0))) == 3.0, "Average lift only"


def test_topic_filter_validation_names_the_invalid_topic() -> None:
    """Shared validation retains the topic context in configuration errors."""
    with pytest.raises(ValueError, match=r"topic 'lift'.*window_size"):
        compile_environment_filters(
            {
                "lift": [
                    {
                        "type": "AverageFilter",
                        "parameters": {"window_size": True},
                    }
                ]
            }
        )


def test_agent_reset_steps_keep_configured_order() -> None:
    """Multiple agents insert complete phases between fixed reset commands."""
    fixed = [("sensor", FlowGamesCmd(command="reset"))]
    a_steps = [[("foil", FlowGamesCmd(command="move"))]]
    b_steps = [[("propeller", FlowGamesCmd(command="stop"))]]
    spec = [fixed, {"from_agent": "A"}, {"from_agent": "B"}, fixed]
    assert reset_step_agents(spec) == {"A", "B"}, "Wait for both submissions"
    assert resolve_reset_steps(spec, {"B": b_steps, "A": a_steps}) == [
        fixed,
        *a_steps,
        *b_steps,
        fixed,
    ], "Configuration determines execution order"
    assert spec[1] == {"from_agent": "A"}, "Keep the specification reusable"


@pytest.mark.parametrize(
    "placeholder",
    [
        {"from_agent": "unknown"},
        {"from_agent": 1},
        {"from_agent": "A", "key": "pose"},
    ],
)
def test_reset_step_placeholders_are_validated(placeholder: dict) -> None:
    """Only registered agents may supply complete reset steps."""
    with pytest.raises(ValueError, match=r"[Aa]gent"):
        validate_reset_spec([placeholder], command_nodes=set(), agents={"A"})
