"""Focused tests for actuator-launcher configuration contracts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation import actuator_launcher
from flowgames.actuation.kstx06plus.hw import ActuatorKstx06Plus
from flowgames.actuation.multielementwing.hw import ActuatorMultiElementWing


def test_port_detection_rejects_non_string_actuator_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an invalid model before using it as a hardware-class key."""
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    config = {"detect_port": True, "actuator_model": None}

    with pytest.raises(ValueError, match="actuator_model must be a string"):
        actuator_launcher._resolve_actuator_port(config)


def test_detection_rejects_unknown_model_before_importing_a_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unregistered model cannot silently skip requested discovery."""
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    with pytest.raises(ValueError, match="Unsupported actuator model"):
        actuator_launcher._resolve_actuator_port(
            {"detect_channel": True, "actuator_model": "unknown"}
        )


def test_channel_detection_resolves_a_kstx06plus_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_channel finds the Kvaser channel for the KSTX06plus joints.

    A model missing from the launcher's table is skipped silently, which
    would leave the joints on the default channel 0.
    """
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        ActuatorKstx06Plus, "detect_channel", classmethod(lambda cls: ["2"])
    )
    config: dict[str, Any] = {
        "detect_channel": True,
        "actuator_model": "KSTX06plus",
    }

    actuator_launcher._resolve_actuator_port(config)

    assert (
        config.get("channel") == 2
    ), f"The detected channel must be used, got {config.get('channel')}"


@pytest.mark.parametrize("model", ["KSTX06plus", "MyActuator"])
@pytest.mark.parametrize("channel", [0, 1])
def test_launcher_keeps_explicit_component_channel(
    monkeypatch: pytest.MonkeyPatch, model: str, channel: int
) -> None:
    """Hardware launch must keep the selected bus when detection is disabled."""
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    config = {
        "actuator_model": model,
        "channel": channel,
        "detect_channel": False,
    }

    actuator_launcher._resolve_actuator_port(config)

    assert config["channel"] == channel, "The launcher must preserve the bus"


def test_port_detection_resolves_the_multielementwing_data_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_port fills ``port`` with the data port of the Teensy.

    A model missing from the launcher's table is skipped silently, which
    would leave the driver on its default port.
    """
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        ActuatorMultiElementWing,
        "detect_port",
        classmethod(lambda cls: ["/dev/cu.usbmodem199914503"]),
    )
    config: dict[str, Any] = {
        "detect_port": True,
        "actuator_model": "MultiElementWing",
        "port": "/dev/ttyACM1",
    }

    actuator_launcher._resolve_actuator_port(config)

    assert (
        config.get("port") == "/dev/cu.usbmodem199914503"
    ), f"The detected data port must be used, got {config.get('port')}"


def test_port_detection_fails_when_no_multielementwing_is_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no Teensy connected, the launch stops with a clear error."""
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        ActuatorMultiElementWing, "detect_port", classmethod(lambda cls: [])
    )
    config: dict[str, Any] = {
        "detect_port": True,
        "actuator_model": "MultiElementWing",
    }

    with pytest.raises(RuntimeError, match="no MultiElementWing controller"):
        actuator_launcher._resolve_actuator_port(config)


def _settings(**overrides: Any) -> actuator_launcher._FeedbackSettings:
    """Build valid feedback settings with concise per-test overrides."""
    values = {
        "name": "motor",
        "mode": "speed",
        "info_topic": "/info",
        "run_start_time": 0.0,
        "hardware": False,
        "publish": True,
        "log": True,
        "topic": "/feedback",
        "sampling_hz": 50.0,
        "period": 0.02,
        "delay_min_s": 0.01,
        "delay_max_s": 0.03,
    }
    values.update(overrides)
    return actuator_launcher._FeedbackSettings(**values)


def _controller(*, hardware: bool | None = False) -> Any:
    """Build the launcher-facing controller and actuator surface."""
    actuator = SimpleNamespace(
        config=SimpleNamespace(
            name="motor",
            info_topic="/info",
            actuation_mode="speed",
        ),
        hw=hardware,
        mode="speed",
        wait_for_next_feedback=MagicMock(),
        get_feedback=MagicMock(return_value=[1.0, 2.0]),
    )
    return SimpleNamespace(
        actuator=actuator,
        publish=MagicMock(),
        stop=MagicMock(),
        terminated=MagicMock(),
        is_stopping=False,
        name="motor",
    )


@pytest.mark.parametrize(
    ("topics", "match"),
    [
        ({"/info": object()}, "no publisher topic"),
        (
            {"/info": object(), "/one": object(), "/two": object()},
            "exactly one topic",
        ),
    ],
)
def test_feedback_topic_rejects_missing_or_ambiguous_data_topics(
    topics: dict[str, object], match: str
) -> None:
    """Publishing requires exactly one non-lifecycle topic."""
    network: Any = MagicMock()
    network.get_publishers_for_node.return_value = topics

    with pytest.raises(ValueError, match=match):
        actuator_launcher._feedback_topic(
            network, node_name="motor", info_topic="/info"
        )


def test_feedback_topic_returns_the_only_data_topic() -> None:
    """The lifecycle topic is excluded from feedback topic selection."""
    network: Any = MagicMock()
    network.get_publishers_for_node.return_value = {
        "/info": object(),
        "/feedback": object(),
    }

    assert (
        actuator_launcher._feedback_topic(
            network, node_name="motor", info_topic="/info"
        )
        == "/feedback"
    ), "The sole non-lifecycle publisher must carry feedback."


def test_feedback_settings_normalizes_published_simulation() -> None:
    """Published simulation validates delay bounds and selects its topic."""
    controller = _controller()
    network: Any = MagicMock()
    network.get_publishers_for_node.return_value = {
        "/info": object(),
        "/feedback": object(),
    }
    logger = MagicMock()

    settings = actuator_launcher._feedback_settings(
        {
            "publish_feedback": True,
            "log_feedback": True,
            "sampling_hz": 50,
            "sim_publish_delay_min_s": 0.001,
            "sim_publish_delay_max_s": 0.002,
            "run_start_time": 0.0,
        },
        controller,
        network,
        logger,
    )

    assert settings.topic == "/feedback", "The configured data topic was lost."
    assert settings.period == pytest.approx(0.02), "Sampling period is wrong."
    assert settings.run_start_time == 0.0, "A zero clock anchor is valid."
    logger.info.assert_called_once()


@pytest.mark.parametrize(
    ("hardware", "config", "match"),
    [
        (None, {}, "must have 'hw'"),
        (False, {"log_feedback": True, "sampling_hz": 0}, "sampling_hz"),
        (
            False,
            {
                "log_feedback": True,
                "sampling_hz": 1,
                "sim_publish_delay_min_s": -0.1,
            },
            "must be >= 0.0",
        ),
        (
            False,
            {
                "log_feedback": True,
                "sampling_hz": 1,
                "sim_publish_delay_min_s": 0.2,
                "sim_publish_delay_max_s": 0.1,
            },
            "must be >= sim_publish_delay_min_s",
        ),
    ],
)
def test_feedback_settings_rejects_invalid_runtime_contracts(
    hardware: bool | None,
    config: dict[str, Any],
    match: str,
) -> None:
    """Invalid feedback pacing fails before the launch loop starts."""
    with pytest.raises(ValueError, match=match):
        actuator_launcher._feedback_settings(
            config,
            _controller(hardware=hardware),
            MagicMock(),
            MagicMock(),
        )


@pytest.mark.parametrize(
    ("config", "expected_period"),
    [
        ({"log_feedback": True, "sampling_hz": 10}, 0.1),
        ({"log_feedback": False, "publish_feedback": False}, 0.0),
    ],
)
def test_feedback_settings_supports_log_only_and_disabled_modes(
    config: dict[str, Any], expected_period: float
) -> None:
    """Logging-only and fully disabled modes do not require a data topic."""
    settings = actuator_launcher._feedback_settings(
        config,
        _controller(),
        MagicMock(),
        MagicMock(),
    )

    assert settings.publish is False, "The mode unexpectedly publishes."
    assert settings.period == pytest.approx(expected_period), "Wrong period."


def test_new_feedback_runtime_preserves_zero_clock_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run starting at monotonic zero remains grid-aligned to zero."""
    align = MagicMock(return_value=1.02)
    monkeypatch.setattr(actuator_launcher.time, "perf_counter", lambda: 1.01)
    monkeypatch.setattr(actuator_launcher, "align_to_period_grid", align)

    runtime = actuator_launcher._new_feedback_runtime(_settings())

    align.assert_called_once_with(0.0, 1.01, 0.02)
    assert runtime.publish_counter == {"speed": 0}, "Counter was not seeded."


def test_process_feedback_sample_logs_and_publishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A due sample records acquisition/work intervals and publication."""
    controller = _controller()
    runtime = actuator_launcher._FeedbackRuntime(
        start_time=0.0,
        last_publish_time=0.5,
        publish_counter={"speed": 0},
    )
    clock = iter([1.0, 1.1, 1.2, 1.3])
    monkeypatch.setattr(
        actuator_launcher.time, "perf_counter", lambda: next(clock)
    )
    logged = MagicMock()
    monkeypatch.setattr(actuator_launcher, "log_values", logged)

    mode = actuator_launcher._process_feedback_sample(
        controller, _settings(), runtime
    )

    assert mode == "speed", "The actuator's current mode was not returned."
    controller.actuator.wait_for_next_feedback.assert_called_once_with()
    controller.publish.assert_called_once()
    assert runtime.publish_counter == {"speed": 1}, "Publish was not counted."
    assert logged.call_count == 2, "Acquisition and publish need separate rows."
    acquisition, publication = logged.call_args_list
    assert acquisition.kwargs == {
        "sampled_at": 1.2
    }, "Feedback must use the read completion time."
    assert publication.kwargs == {
        "sampled_at": 1.3
    }, "Publish timing must use the publish completion time."
    measured = acquisition.args[0]
    assert list(measured) == [
        "timing/motor/get_feedback_s",
        "motor/measured_speed",
    ], "The acquisition must retain both metric names."
    assert measured["timing/motor/get_feedback_s"] == pytest.approx(
        0.1
    ), "Read duration must remain unchanged."
    assert np.array_equal(
        measured["motor/measured_speed"],
        controller.actuator.get_feedback.return_value,
    ), "The recorded feedback must match the sampled values."
    assert publication.args[0] == pytest.approx(
        {
            "timing/motor/loop_work_s": 0.3,
            "timing/motor/dt_pub_feedback_s": 0.8,
        }
    ), "Both publication durations must remain unchanged."


def test_process_feedback_sample_can_read_without_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A logging-only sample never emits network feedback."""
    controller = _controller()
    monkeypatch.setattr(actuator_launcher.time, "perf_counter", lambda: 1.0)

    actuator_launcher._process_feedback_sample(
        controller,
        _settings(publish=False, log=False),
        actuator_launcher._FeedbackRuntime(0.0, 0.0),
    )

    controller.publish.assert_not_called()


def test_simulated_delay_is_drawn_and_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published simulation draws one bounded delay and records it."""
    logger = MagicMock()
    log = MagicMock()
    monkeypatch.setattr(actuator_launcher.np.random, "uniform", lambda *_: 0.02)
    monkeypatch.setattr(actuator_launcher, "log_value", log)

    delay = actuator_launcher._next_simulated_delay(
        _settings(), "speed", logger
    )

    assert delay == pytest.approx(0.02), "The sampled delay was changed."
    logger.info.assert_called_once()
    log.assert_called_once()


@pytest.mark.parametrize(
    "settings",
    [
        _settings(hardware=True),
        _settings(publish=False),
        _settings(delay_max_s=0.0),
    ],
)
def test_simulated_delay_is_disabled_when_not_applicable(
    settings: actuator_launcher._FeedbackSettings,
) -> None:
    """Hardware, non-published, and zero-delay modes add no jitter."""
    assert (
        actuator_launcher._next_simulated_delay(settings, "speed", MagicMock())
        == 0.0
    ), "A disabled delay path must return exactly zero."


class _Shutdown:
    """Non-signalling GracefulShutdown replacement for loop tests."""

    stop = False

    def __enter__(self) -> _Shutdown:
        return self

    def __exit__(self, *_: object) -> None:
        return None


@pytest.mark.parametrize("scenario", ["disabled", "early", "due"])
def test_feedback_loop_handles_idle_early_and_due_iterations(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """The scheduler yields while idle/early and processes one due sample."""
    controller = _controller()
    monkeypatch.setattr(actuator_launcher.gg, "GracefulShutdown", _Shutdown)
    process = MagicMock(return_value="speed")
    delay = MagicMock(return_value=0.01)
    monkeypatch.setattr(actuator_launcher, "_process_feedback_sample", process)
    monkeypatch.setattr(actuator_launcher, "_next_simulated_delay", delay)
    settings = _settings()
    runtime = actuator_launcher._FeedbackRuntime(0.0, 0.0)

    if scenario == "disabled":
        settings = _settings(publish=False, log=False)
    elif scenario == "early":
        runtime.sample_counter = 1
        monkeypatch.setattr(actuator_launcher.time, "perf_counter", lambda: 0.0)

    def _stop_after_yield(_: float) -> None:
        controller.is_stopping = True

    monkeypatch.setattr(actuator_launcher.time, "sleep", _stop_after_yield)
    if scenario == "due":
        process.side_effect = (
            lambda *_: setattr(controller, "is_stopping", True) or "speed"
        )

    actuator_launcher._run_feedback_loop(
        controller, settings, runtime, MagicMock()
    )

    if scenario == "due":
        process.assert_called_once()
        delay.assert_called_once()
        assert runtime.sample_counter == 1, "Due sample was not counted."
    else:
        process.assert_not_called()


def test_stop_actuator_launcher_reports_counts_and_termination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown stops once, terminates, and records each mode's attempts."""
    controller = _controller()
    logged: list[tuple[int, str]] = []
    monkeypatch.setattr(
        actuator_launcher,
        "log_value",
        lambda *, value, prefix, **_: logged.append((value, prefix)),
    )
    runtime = actuator_launcher._FeedbackRuntime(
        0.0, 0.0, publish_counter={"speed": 3, "position": 2}
    )

    actuator_launcher._stop_actuator_launcher(
        controller, _settings(), runtime, MagicMock()
    )

    controller.stop.assert_called_once_with()
    controller.terminated.assert_called_once_with()
    assert len(logged) == 2, "Every mode counter must reach summary logging."


def test_stop_actuator_launcher_logs_stop_failure() -> None:
    """A stop exception is logged without suppressing termination."""
    controller = _controller()
    controller.stop.side_effect = RuntimeError("stop failed")
    logger = MagicMock()

    actuator_launcher._stop_actuator_launcher(
        controller,
        _settings(),
        actuator_launcher._FeedbackRuntime(0.0, 0.0),
        logger,
    )

    logger.error.assert_called_once()
    controller.terminated.assert_called_once_with()
