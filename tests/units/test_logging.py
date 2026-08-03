"""Unit tests for the FlowGames logging conventions (``flowgames.logging``).

These assert the observability contract WITHOUT going through goggles'
transport. goggles runs handlers in a separate bus process, so a value logged
in a test cannot be captured in-process; instead we spy on the calls FlowGames
makes TO goggles -- the logger scopes and ``config_wandb`` grouping, the
``<node>/<topic>`` key layout, the ``time`` custom-step axis, and episodic
gating / rotation. This pins exactly what docs/guides/observability.md promises
(and would have caught a botched ``general -> summary`` rename).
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
    """Patch goggles so logger creation is recorded, not really performed."""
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
    monkeypatch.setattr(L.gg, "attach", lambda *a, **k: None)
    monkeypatch.setattr(L.gg, "ConsoleHandler", lambda **k: object())
    return calls


def test_create_component_loggers_scopes_and_wandb_grouping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two loggers per node: summary + episodic, with node_id/type grouping."""
    calls = _spy_get_logger(monkeypatch)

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
