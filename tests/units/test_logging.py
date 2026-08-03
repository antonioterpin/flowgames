"""Unit tests for the FlowGames logging conventions (``flowgames.logging``).

These assert the observability contract WITHOUT going through goggles'
transport. goggles runs handlers in a separate bus process, so a value logged
in a test cannot be captured in-process; instead we spy on the calls FlowGames
makes TO goggles -- the logger scopes and ``config_wandb`` grouping, the
``<node>/<topic>`` key layout, the ``time`` custom-step axis, and episodic
gating / rotation. This pins exactly what docs/guides/observability.md promises
(and would have caught a botched ``general -> summary`` rename).

The console-handler tests pin the other half of that contract: goggles
deduplicates handlers by name alone, first writer wins, so every attach in the
repo must build the *same* handler under ``CONSOLE_HANDLER_NAME``. Divergent
names duplicated console output; a divergent level silently decided the
verbosity of every process sharing the socket.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

import flowgames.logging as L


@pytest.fixture(autouse=True)
def _isolate_logging_state() -> Any:
    """Reset the module-global loggers / state around each test.

    A fresh ``LoggingState()`` is installed both before (so no state left
    over by other test modules leaks in) and after (so nothing this module
    mutates leaks out), covering every field with its dataclass default.
    """
    L.summary_logger = None
    L.episodic_logger = None
    L.logging_state = L.LoggingState()
    yield
    L.summary_logger = None
    L.episodic_logger = None
    L.logging_state = L.LoggingState()


def _spy_get_logger(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch goggles so logger creation is recorded, not really performed.

    Only ``get_logger`` is patched; pair it with ``_spy_console`` whenever the
    code under test also attaches the console handler.
    """
    calls: list[dict[str, Any]] = []

    def fake_get_logger(
        _name: str,
        *,
        scope: str,
        with_metrics: bool,
        config_wandb: dict[str, Any],
    ) -> MagicMock:
        calls.append({"scope": scope, "config_wandb": config_wandb})
        return MagicMock()

    monkeypatch.setattr(L.gg, "get_logger", fake_get_logger)
    return calls


def _spy_console(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch goggles so console attaches are recorded, not really performed.

    Each recorded entry is the handler's construction kwargs, annotated with
    the ``scopes`` it was attached under -- i.e. the full configuration that
    goggles would key by handler name.
    """
    calls: list[dict[str, Any]] = []

    def fake_console_handler(**kwargs: Any) -> dict[str, Any]:
        # The stand-in handler *is* its own config record, so the attach spy
        # can annotate the very entry the construction produced.
        record: dict[str, Any] = dict(kwargs)
        calls.append(record)
        return record

    def fake_attach(handler: dict[str, Any], *, scopes: list[str]) -> None:
        handler["scopes"] = scopes

    monkeypatch.setattr(L.gg, "ConsoleHandler", fake_console_handler)
    monkeypatch.setattr(L.gg, "attach", fake_attach)
    return calls


def test_attach_console_uses_the_shared_handler_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The console handler is attached under the one shared dedup key."""
    calls = _spy_console(monkeypatch)

    L.attach_console()

    assert len(calls) == 1, f"Expected exactly one attach, got {calls}"
    assert (
        calls[0]["name"] == L.CONSOLE_HANDLER_NAME
    ), f"Expected {L.CONSOLE_HANDLER_NAME}, got {calls[0]['name']}"
    assert L.CONSOLE_HANDLER_NAME == "flowgames.console", (
        "The handler name is goggles' global dedup key, shared across every "
        f"process on the socket; expected 'flowgames.console', got "
        f"{L.CONSOLE_HANDLER_NAME}"
    )


@pytest.mark.parametrize("debug", [False, True])
def test_attach_console_level_follows_the_debug_setting(
    monkeypatch: pytest.MonkeyPatch, debug: bool
) -> None:
    """The console level is DEBUG under FLOWGAMES_DEBUG, INFO otherwise."""
    calls = _spy_console(monkeypatch)
    monkeypatch.setattr(L, "DEBUG", debug)

    L.attach_console()

    expected = L.gg.DEBUG if debug else L.gg.INFO
    assert (
        calls[0]["level"] == expected
    ), f"DEBUG={debug} should give level {expected}, got {calls[0]['level']}"


def test_attach_console_defaults_to_the_flowgames_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without arguments the handler covers the whole ``flowgames`` scope."""
    calls = _spy_console(monkeypatch)

    L.attach_console()

    assert calls[0]["scopes"] == [
        "flowgames"
    ], f"Expected ['flowgames'], got {calls[0]['scopes']}"


def test_attach_console_accepts_wider_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller that also owns another scope tree can widen the attach."""
    calls = _spy_console(monkeypatch)

    L.attach_console(scopes=["flowgames", "experiments"])

    assert calls[0]["scopes"] == [
        "flowgames",
        "experiments",
    ], f"Expected the widened scopes, got {calls[0]['scopes']}"


def test_attach_console_twice_is_harmless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeat attaches build an identical handler, so dedup drops nothing."""
    calls = _spy_console(monkeypatch)

    L.attach_console()
    L.attach_console()

    assert (
        calls[0] == calls[1]
    ), f"Attaches must be interchangeable, got {calls[0]} then {calls[1]}"


def test_create_component_loggers_attaches_the_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Creating a node's loggers also wires the shared console handler."""
    console_calls = _spy_console(monkeypatch)
    _spy_get_logger(monkeypatch)

    L.create_component_loggers(
        name="motors", first_episode_number=0, run_start_time=0.0
    )

    assert len(console_calls) == 1, f"Expected one attach, got {console_calls}"
    assert (
        console_calls[0]["name"] == L.CONSOLE_HANDLER_NAME
    ), f"Expected {L.CONSOLE_HANDLER_NAME}, got {console_calls[0]['name']}"


def test_create_component_loggers_scopes_and_wandb_grouping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two loggers per node: summary + episodic, with node_id/type grouping."""
    calls = _spy_get_logger(monkeypatch)
    _spy_console(monkeypatch)

    L.create_component_loggers(
        name="motors", first_episode_number=0, run_start_time=0.0
    )

    assert calls[0]["scope"] == "flowgames.summary.motors"
    assert calls[0]["config_wandb"] == {"node_id": "motors", "type": "summary"}
    assert calls[1]["scope"] == "flowgames.episode0.motors"
    assert calls[1]["config_wandb"] == {"node_id": "motors", "type": "episodes"}


def test_stop_episode_logging_rotates_episodic_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ending an episode creates the next episode{N+1} logger for the node."""
    calls = _spy_get_logger(monkeypatch)
    _spy_console(monkeypatch)
    L.create_component_loggers(
        name="motors", first_episode_number=0, run_start_time=0.0
    )
    calls.clear()

    L.stop_episode_logging()

    assert [c["scope"] for c in calls] == ["flowgames.episode1.motors"]


def test_log_value_episodic_key_layout_and_time_axis() -> None:
    """Episodic value logs under <node>/<topic> with a time custom-step."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    L.set_loggers(mock_summary, mock_episodic)
    L.logging_state.episode_start_time = 0.0
    L.logging_state.episodic_enabled = True

    L.log_value(0.5, "motors/speed", "episodic")

    mock_episodic.dictionary.assert_called_once()
    kwargs = mock_episodic.dictionary.call_args.kwargs
    assert kwargs["name"] == "motors"
    assert kwargs["data"] == {"speed": 0.5}
    assert "time" in kwargs["custom_step"]
    mock_summary.dictionary.assert_not_called()


def test_log_value_summary_routes_to_summary_logger() -> None:
    """Summary value goes to the summary logger, also keyed <node>/<topic>."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    L.set_loggers(mock_summary, mock_episodic)
    L.logging_state.summary_start_time = 0.0

    L.log_value(1.2, "motors/score", "summary")

    mock_summary.dictionary.assert_called_once()
    kwargs = mock_summary.dictionary.call_args.kwargs
    assert kwargs["name"] == "motors"
    assert kwargs["data"] == {"score": 1.2}
    assert "time" in kwargs["custom_step"]
    mock_episodic.dictionary.assert_not_called()


def test_log_value_episodic_gated_when_episode_not_started() -> None:
    """Episodic logging is silently skipped until an episode is active."""
    mock_summary, mock_episodic = MagicMock(), MagicMock()
    L.set_loggers(mock_summary, mock_episodic)
    L.logging_state.episodic_enabled = False

    L.log_value(0.5, "motors/speed", "episodic")

    mock_episodic.dictionary.assert_not_called()
