"""Check logger scopes, metric keys, episode rotation, and console attachment.

Spies capture calls before the logging transport forwards them to its host.
"""

from __future__ import annotations

import gc
import json
import weakref
from pathlib import Path
from typing import Any, Literal
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

import flowgames.logging as flowgames_logging
from flowgames.vision.utils import log_array_stats
from tests.support.goggles_spy import spy_goggles


@pytest.fixture(autouse=True)
def _isolate_logging_state(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Reset the module-global loggers / state around each test.

    A fresh ``LoggingState()`` is installed both before (so no state left
    over by other test modules leaks in) and after (so nothing this module
    mutates leaks out), covering every field with its dataclass default.
    """
    monkeypatch.setattr(flowgames_logging.gg, "finish_scope", MagicMock())
    flowgames_logging.logging_state.summary_logger = None
    flowgames_logging.logging_state.episodic_logger = None
    flowgames_logging.logging_state = flowgames_logging.LoggingState()
    yield
    flowgames_logging.logging_state.summary_logger = None
    flowgames_logging.logging_state.episodic_logger = None
    flowgames_logging.logging_state = flowgames_logging.LoggingState()


def test_attach_console_uses_the_shared_handler_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The console handler is attached under the one shared dedup key."""
    spy = spy_goggles(monkeypatch, flowgames_logging)

    flowgames_logging.attach_console()

    assert (
        len(spy.console) == 1
    ), f"Expected exactly one attach, got {spy.console}"
    assert spy.console[0]["name"] == flowgames_logging.CONSOLE_HANDLER_NAME, (
        f"Expected {flowgames_logging.CONSOLE_HANDLER_NAME}, got"
        f" {spy.console[0]['name']}"
    )
    assert flowgames_logging.CONSOLE_HANDLER_NAME == "flowgames.console", (
        "The handler name is goggles' global dedup key, shared across every "
        "process on the socket; expected 'flowgames.console', got "
        f"{flowgames_logging.CONSOLE_HANDLER_NAME}"
    )


@pytest.mark.parametrize("debug", [False, True])
def test_attach_console_level_follows_the_debug_setting(
    monkeypatch: pytest.MonkeyPatch, debug: bool
) -> None:
    """The console level is DEBUG under FLOWGAMES_DEBUG, INFO otherwise."""
    spy = spy_goggles(monkeypatch, flowgames_logging)
    monkeypatch.setattr(flowgames_logging, "DEBUG", debug)

    flowgames_logging.attach_console()

    expected = (
        flowgames_logging.gg.DEBUG if debug else flowgames_logging.gg.INFO
    )
    assert spy.console[0]["level"] == expected, (
        f"DEBUG={debug} should give level {expected}, got "
        f"{spy.console[0]['level']}"
    )


@pytest.mark.parametrize(
    ("scopes", "expected"),
    [
        pytest.param(None, ["flowgames"], id="default"),
        pytest.param(
            ["flowgames", "experiments"],
            ["flowgames", "experiments"],
            id="widened",
        ),
    ],
)
def test_attach_console_scopes(
    monkeypatch: pytest.MonkeyPatch,
    scopes: list[str] | None,
    expected: list[str],
) -> None:
    """Default covers the whole ``flowgames`` scope; callers may widen it."""
    spy = spy_goggles(monkeypatch, flowgames_logging)

    if scopes is None:
        flowgames_logging.attach_console()
    else:
        flowgames_logging.attach_console(scopes=scopes)

    assert (
        spy.console[0]["scopes"] == expected
    ), f"Expected {expected}, got {spy.console[0]['scopes']}"


def test_attach_console_twice_is_harmless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeat attaches build an identical handler, so dedup drops nothing."""
    spy = spy_goggles(monkeypatch, flowgames_logging)

    flowgames_logging.attach_console()
    flowgames_logging.attach_console()

    assert spy.console[0] == spy.console[1], (
        f"Attaches must be interchangeable, got {spy.console[0]} then "
        f"{spy.console[1]}"
    )


def test_create_component_loggers_attaches_the_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Creating a node's loggers also wires the shared console handler."""
    spy = spy_goggles(monkeypatch, flowgames_logging)

    flowgames_logging.create_component_loggers(
        name="motors", first_episode_number=0, run_start_time=0.0
    )

    assert len(spy.console) == 1, f"Expected one attach, got {spy.console}"
    assert spy.console[0]["name"] == flowgames_logging.CONSOLE_HANDLER_NAME, (
        f"Expected {flowgames_logging.CONSOLE_HANDLER_NAME}, got"
        f" {spy.console[0]['name']}"
    )


def test_create_component_loggers_scopes_and_wandb_grouping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two loggers per node: summary + episodic, with node_id/type grouping."""
    spy = spy_goggles(monkeypatch, flowgames_logging)

    flowgames_logging.create_component_loggers(
        name="motors", first_episode_number=0, run_start_time=0.0
    )

    calls = spy.get_logger
    assert (
        calls[0]["scope"] == "flowgames.summary.motors"
    ), f"The first logger is the node's summary scope, got {calls[0]['scope']}"
    assert calls[0]["config_wandb"] == {
        "node_id": "motors",
        "type": "summary",
    }, (
        "The summary logger must carry its grouping, got"
        f" {calls[0]['config_wandb']}"
    )
    assert calls[1]["scope"] == "flowgames.episode0.motors", (
        "The second logger is the node's episodic scope, got"
        f" {calls[1]['scope']}"
    )
    assert calls[1]["config_wandb"] == {
        "node_id": "motors",
        "type": "episodes",
    }, (
        "The episodic logger must carry its grouping, got"
        f" {calls[1]['config_wandb']}"
    )


@pytest.mark.parametrize("create_next", [True, False])
def test_stop_episode_logging_finishes_episodic_scope(
    monkeypatch: pytest.MonkeyPatch, create_next: bool
) -> None:
    """Close the episode scope on transition and on the final stop."""
    spy = spy_goggles(monkeypatch, flowgames_logging)
    flowgames_logging.create_component_loggers(
        name="motors", first_episode_number=0, run_start_time=0.0
    )
    spy.get_logger.clear()

    flowgames_logging.stop_episode_logging(create_next_logger=create_next)

    assert isinstance(flowgames_logging.gg.finish_scope, MagicMock)
    flowgames_logging.gg.finish_scope.assert_called_once_with(
        "flowgames.episode0.motors"
    )
    assert [call["scope"] for call in spy.get_logger] == (
        ["flowgames.episode1.motors"] if create_next else []
    )


def test_log_value_episodic_key_layout_and_time_axis() -> None:
    """Episodic value logs under <node>/<topic> with a time custom-step."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episode_start_time = 0.0
    flowgames_logging.logging_state.episodic_enabled = True

    flowgames_logging.log_value(0.5, "motors/speed", "episodic")

    mock_episodic.dictionary.assert_called_once()
    kwargs = mock_episodic.dictionary.call_args.kwargs
    assert (
        kwargs["name"] == "motors"
    ), f"The value must be keyed by node, got {kwargs['name']}"
    assert kwargs["data"] == {
        "speed": 0.5
    }, f"The value must be keyed by topic, got {kwargs['data']}"
    assert "time" in kwargs["custom_step"], (
        "Episodic values need the time custom-step axis, got"
        f" {kwargs['custom_step']}"
    )
    mock_summary.dictionary.assert_not_called()


def test_log_value_summary_routes_to_summary_logger() -> None:
    """Summary value goes to the summary logger, also keyed <node>/<topic>."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.summary_start_time = 0.0

    flowgames_logging.log_value(1.2, "motors/score", "summary")

    mock_summary.dictionary.assert_called_once()
    kwargs = mock_summary.dictionary.call_args.kwargs
    assert (
        kwargs["name"] == "motors"
    ), f"The value must be keyed by node, got {kwargs['name']}"
    assert kwargs["data"] == {
        "score": 1.2
    }, f"The value must be keyed by topic, got {kwargs['data']}"
    assert "time" in kwargs["custom_step"], (
        "Summary values need the time custom-step axis, got"
        f" {kwargs['custom_step']}"
    )
    mock_episodic.dictionary.assert_not_called()


def test_log_value_episodic_gated_when_episode_not_started() -> None:
    """Episodic logging is silently skipped until an episode is active."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episodic_enabled = False

    flowgames_logging.log_value(0.5, "motors/speed", "episodic")

    mock_episodic.dictionary.assert_not_called()


def test_log_values_keeps_sample_steps_and_scalar_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Group metrics across bases and keep independent scalar steps."""
    state = flowgames_logging.logging_state
    logger = MagicMock()
    state.episodic_logger = logger
    state.episode_start_time = 10.0
    monkeypatch.setattr(flowgames_logging.time, "perf_counter", lambda: 12.0)

    flowgames_logging.log_values(
        {"vision/flow_x": 1.0, "vision/flow_y": 2.0, "timing/vision/s": 0.25},
        "episodic",
        sampled_at=11.0,
    )
    flowgames_logging.log_value(3.0, "vision/flow_x", "episodic")

    assert [
        (
            call.kwargs["name"],
            call.kwargs["data"],
            call.kwargs["step"],
            call.kwargs["custom_step"],
        )
        for call in logger.dictionary.call_args_list
    ] == [
        ("vision", {"flow_x": 1.0, "flow_y": 2.0}, 0, {"time": 1.0}),
        ("timing", {"vision/s": 0.25}, 0, {"time": 1.0}),
        ("vision", {"flow_x": 3.0}, 1, {"time": 2.0}),
    ], "Grouping must preserve names, values, sample times and repeat samples."


@pytest.mark.parametrize("channels", [("x", "y"), ("x", "x")])
def test_log_array_stats_keeps_every_channel_value(
    monkeypatch: pytest.MonkeyPatch, channels: tuple[str, str]
) -> None:
    """Array stats retain every channel, even when channel labels repeat."""
    state = flowgames_logging.logging_state
    logger = MagicMock()
    state.episodic_logger = logger
    state.episode_start_time = 10.0
    clock = iter([12.0, 12.5])
    monkeypatch.setattr(
        flowgames_logging.time, "perf_counter", lambda: next(clock)
    )

    log_array_stats(
        array=np.array([[[1, 2], [3, 6]]]),
        prefix="vision/flow",
        timing_prefix="timing/vision/stats_s",
        channel_names=channels,
    )

    calls = [call.kwargs for call in logger.dictionary.call_args_list]
    assert [
        (call["name"], key, value)
        for call in calls
        for key, value in call["data"].items()
    ] == [
        ("vision", f"flow_{channels[0]}_mean", 2.0),
        ("vision", f"flow_{channels[0]}_min", 1.0),
        ("vision", f"flow_{channels[0]}_max", 3.0),
        ("vision", f"flow_{channels[1]}_mean", 4.0),
        ("vision", f"flow_{channels[1]}_min", 2.0),
        ("vision", f"flow_{channels[1]}_max", 6.0),
        ("timing", "vision/stats_s", 0.5),
    ], "The emitted metric names, values and counts must match the array."
    expected_steps = [0, 1, 1] if channels[0] == channels[1] else [0, 0]
    assert [
        call["step"] for call in calls
    ] == expected_steps, "Only distinct keys may share a step."
    assert all(
        call["custom_step"] == {"time": 2.0} for call in calls
    ), "All channel statistics must use the same processing timestamp."


def test_log_payload_episodic_image_event() -> None:
    """An image payload goes out as a typed image event, time-stamped."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episode_start_time = 0.0
    flowgames_logging.logging_state.episodic_enabled = True
    frame = np.zeros((4, 4), dtype=np.uint8)

    flowgames_logging.log_payload(frame, "vision/image1", "image")

    mock_episodic.image.assert_called_once()
    kwargs = mock_episodic.image.call_args.kwargs
    assert (
        kwargs["name"] == "vision/image1/episode0"
    ), f"Expected an episode-qualified name, got {kwargs['name']}"
    assert "time" in kwargs["custom_step"], (
        "Payload events need the time custom-step axis, got"
        f" {kwargs['custom_step']}"
    )
    mock_episodic.vector_field.assert_not_called()
    mock_episodic.dictionary.assert_not_called()


@pytest.mark.parametrize(
    ("given", "sent"),
    [pytest.param(None, "png", id="default"), pytest.param("jpg", "jpg")],
)
def test_log_payload_forwards_the_image_format(
    given: str | None, sent: str
) -> None:
    """An image goes out in the format asked for, PNG unless told."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episode_start_time = 0.0
    flowgames_logging.logging_state.episodic_enabled = True
    frame = np.zeros((2, 2), dtype=np.uint8)

    if given is None:
        flowgames_logging.log_payload(frame, "netcam/image", "image")
    else:
        flowgames_logging.log_payload(
            frame, "netcam/image", "image", format=given
        )

    format_ = mock_episodic.image.call_args.kwargs["format"]
    assert format_ == sent, f"Expected {sent}, got {format_}"


@pytest.mark.parametrize("logger_type", ["episodic", "summary"])
def test_log_payload_without_a_step_is_named_by_its_prefix_alone(
    logger_type: str,
) -> None:
    """No step: a run's storage names the file exactly the prefix.

    A stepped payload's file is ``<prefix>_<step>``; one image an episode
    is named by its episode instead, so it carries no step, and the
    step sequence of the scope's other events is untouched.
    """
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episode_start_time = 0.0
    flowgames_logging.logging_state.summary_start_time = 0.0
    flowgames_logging.logging_state.episodic_enabled = True

    flowgames_logging.log_payload(
        np.zeros((2, 2), dtype=np.uint8),
        "netcam/0007",
        "image",
        logger_type,  # type: ignore[arg-type]
        with_step=False,
    )
    flowgames_logging.log_value(
        0.5, "netcam/metric", logger_type  # type: ignore[arg-type]
    )

    own = mock_summary if logger_type == "summary" else mock_episodic
    assert (
        own.image.call_args.kwargs["name"] == "netcam/0007"
    ), "An explicit episode filename must remain unchanged"
    image_step = own.image.call_args.kwargs["step"]
    metric_step = own.dictionary.call_args.kwargs["step"]
    assert image_step is None, f"No step on the image, got {image_step}"
    assert (
        metric_step == 0
    ), f"The step sequence is untouched, got {metric_step}"


def test_log_payload_vector_field_dispatch() -> None:
    """A flow payload goes out as a vector-field event."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episode_start_time = 0.0
    flowgames_logging.logging_state.episodic_enabled = True
    flow = np.zeros((4, 4, 2), dtype=np.float32)

    flowgames_logging.log_payload(flow, "vision/flow", "vector_field")

    mock_episodic.vector_field.assert_called_once()
    mock_episodic.image.assert_not_called()


def test_log_payload_shares_the_episodic_step_counter() -> None:
    """Payload events and metric dictionaries share one step sequence."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episode_start_time = 0.0
    flowgames_logging.logging_state.episodic_enabled = True

    flowgames_logging.log_payload(
        np.zeros((2, 2), dtype=np.uint8), "vision/image1", "image"
    )
    flowgames_logging.log_value(0.5, "vision/metric", "episodic")

    image_step = mock_episodic.image.call_args.kwargs["step"]
    metric_step = mock_episodic.dictionary.call_args.kwargs["step"]
    assert (image_step, metric_step) == (0, 1), (
        "Both event kinds must draw from one monotone scope step, got"
        f" {(image_step, metric_step)}"
    )


def test_log_payload_episodic_gated_when_episode_not_started() -> None:
    """Payloads are silently skipped until an episode is active."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.episodic_enabled = False

    flowgames_logging.log_payload(
        np.zeros((2, 2), dtype=np.uint8), "vision/image1", "image"
    )

    mock_episodic.image.assert_not_called()


def test_log_payload_summary_routes_to_summary_logger() -> None:
    """A summary payload goes to the summary logger."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    flowgames_logging.logging_state.summary_start_time = 0.0

    flowgames_logging.log_payload(
        np.zeros((2, 2), dtype=np.uint8), "vision/image1", "image", "summary"
    )

    mock_summary.image.assert_called_once()
    assert (
        mock_summary.image.call_args.kwargs["name"] == "vision/image1"
    ), "Summary payload names do not use the episodic namespace."
    mock_episodic.image.assert_not_called()


@pytest.mark.parametrize("wandb", [False, True])
@pytest.mark.parametrize(
    ("prefix", "kind"),
    [
        ("vision/image_pair", "vector_field"),
        ("vision/image1", "image"),
        ("vision/image2", "image"),
        ("vision/flow", "vector_field"),
        ("vision/reference_flow", "vector_field"),
    ],
)
def test_saved_payloads_survive_episode_step_reset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wandb: bool,
    prefix: str,
    kind: Literal["image", "vector_field"],
) -> None:
    """Stored images and fields survive step resets between episodes."""
    storage = flowgames_logging.gg.LocalStorageHandler(path=tmp_path)
    storage.open()

    def get_logger(name: str, *, scope: str, **_: Any) -> MagicMock:
        logger = MagicMock(name=name)

        def emit(value: np.ndarray, *, step: int, **extra: Any) -> None:
            storage.handle(
                flowgames_logging.gg.Event(
                    kind=kind,
                    scope=scope,
                    payload=value,
                    filepath=__file__,
                    lineno=0,
                    step=step,
                    extra=extra,
                )
            )

        logger.image.side_effect = emit
        logger.vector_field.side_effect = emit
        return logger

    monkeypatch.setattr(flowgames_logging.gg, "get_logger", get_logger)
    monkeypatch.setattr(flowgames_logging.gg, "attach", lambda *a, **k: None)
    flowgames_logging.set_loggers(
        *flowgames_logging.create_component_loggers(
            name="vision", first_episode_number=0, run_start_time=0.0
        )
    )
    originals = []
    try:
        for episode in range(2):
            flowgames_logging.start_episode_logging(episode_start_time=0.0)
            shape = (4, 4) if kind == "image" else (4, 4, 2)
            dtype = np.uint8 if "image" in prefix else np.float32
            value = np.full(shape, 25 + episode * 100, dtype=dtype)
            if prefix == "vision/image_pair":
                value[..., 1] += 11
            originals.append(value)
            flowgames_logging.log_payload(value, prefix, kind, wandb=wandb)
            flowgames_logging.stop_episode_logging()
    finally:
        storage.close()

    events = [
        json.loads(line)
        for line in (tmp_path / "log.jsonl").read_text().splitlines()
    ]
    assert [e["step"] for e in events] == [
        0,
        0,
    ], "The regression requires a step reset."
    assert (
        len({e["payload"] for e in events}) == 2
    ), "Episode paths must be distinct."
    for episode, (event, original) in enumerate(
        zip(events, originals, strict=True)
    ):
        assert (
            event["extra.name"] == f"{prefix}/episode{episode}"
        ), "Use exactly one episode suffix."
        path = tmp_path / event["payload"]
        if kind == "image":
            with Image.open(path) as image:
                saved = np.asarray(image.convert("L"))
        else:
            saved = np.load(path, allow_pickle=False)
            assert (
                saved.dtype == original.dtype
            ), "Raw pairs and fields retain their dtype."
        np.testing.assert_array_equal(saved, original)


@pytest.mark.parametrize("logger_type", ["episodic", "summary"])
def test_log_payload_off_wandb_goes_to_the_payload_scope(
    monkeypatch: pytest.MonkeyPatch, logger_type: str
) -> None:
    """``wandb=False`` emits on the PAYLOAD_SCOPE twin of the scope.

    The twin keeps the step sequence and is created once per scope; the
    component's own logger (which W&B receives) gets nothing.
    """
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    flowgames_logging.set_loggers(mock_summary, mock_episodic)
    state = flowgames_logging.logging_state
    state.name = "vision"
    state.episode_number = 3
    state.episode_start_time = 0.0
    state.summary_start_time = 0.0
    state.episodic_enabled = True
    created: dict[str, MagicMock] = {}

    def get_logger(name: str, *, scope: str, **_: Any) -> MagicMock:
        created[scope] = MagicMock(name=name)
        return created[scope]

    monkeypatch.setattr(flowgames_logging.gg, "get_logger", get_logger)
    frame = np.zeros((2, 2), dtype=np.uint8)

    for _ in range(2):
        flowgames_logging.log_payload(
            frame,
            "vision/image1",
            "image",
            logger_type,  # type: ignore[arg-type]
            wandb=False,
        )

    period = "summary" if logger_type == "summary" else "episode3"
    scope = f"{flowgames_logging.PAYLOAD_SCOPE}.{period}.vision"
    assert list(created) == [
        scope
    ], f"One payload logger on {scope} expected, got {list(created)}"
    steps = [c.kwargs["step"] for c in created[scope].image.call_args_list]
    assert steps == [0, 1], f"The payloads keep the step sequence, got {steps}"
    own = mock_summary if logger_type == "summary" else mock_episodic
    own.image.assert_not_called()


@pytest.mark.parametrize("create_next", [False, True])
def test_episode_payload_loggers_are_released(
    monkeypatch: pytest.MonkeyPatch, create_next: bool
) -> None:
    """Ending an episode releases its payload logger, keeping the summary."""
    monkeypatch.setattr(flowgames_logging.gg, "attach", lambda *a, **k: None)
    general, episodic = flowgames_logging.create_component_loggers(
        name="vision", first_episode_number=0, run_start_time=0.0
    )
    flowgames_logging.set_loggers(general, episodic)
    state = flowgames_logging.logging_state
    with state.lock:
        summary = flowgames_logging._payload_logger("summary")
    for _ in range(5):
        flowgames_logging.start_episode_logging(episode_start_time=0.0)
        with state.lock:
            payload = flowgames_logging._payload_logger("episodic")
        ref = weakref.ref(payload)
        del payload
        flowgames_logging.stop_episode_logging(create_next_logger=create_next)
        gc.collect()
        assert ref() is None, "The completed episode's logger must be released"
        with state.lock:
            assert (
                flowgames_logging._payload_logger("summary") is summary
            ), "Episode rotation must preserve the run's summary logger"


def test_new_component_releases_previous_payload_loggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reinitializing logging releases the preceding component's cache."""
    monkeypatch.setattr(flowgames_logging.gg, "attach", lambda *a, **k: None)
    flowgames_logging.create_component_loggers(
        name="old", first_episode_number=0, run_start_time=0.0
    )
    with flowgames_logging.logging_state.lock:
        payload = flowgames_logging._payload_logger("summary")
    ref = weakref.ref(payload)
    del payload
    flowgames_logging.create_component_loggers(
        name="new", first_episode_number=0, run_start_time=0.0
    )
    gc.collect()
    assert ref() is None, "A new component must release old payload loggers"
