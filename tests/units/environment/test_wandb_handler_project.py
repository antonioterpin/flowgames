"""Tests that the environment's W&B handler honors the configured project.

The project name must come from ``flowgames.settings.WANDB_PROJECT`` (which
reads ``FLOWGAMES_WANDB_PROJECT``), not a hardcoded literal -- otherwise the
documented override is a no-op for experiment runs.

Rather than stand up the whole environment process machinery, we drive the
``_init_loggers`` seam directly with a lightweight stub ``self`` and spy on the
goggles calls it makes, mirroring the approach in ``tests/units/test_logging``.
"""

from __future__ import annotations

import types
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment


def _stub_env(*, use_wandb: bool) -> FlowGamesEnvironment:
    """A minimal stand-in for a FlowGamesEnvironment ``_init_loggers`` call.

    Uses an empty agent set so only the env-level loggers (and, when enabled,
    the single W&B handler) are created. Only the attributes ``_init_loggers``
    reads are populated; the result is cast to the real type so the unbound
    method can be driven without standing up the whole node.
    """
    stub = types.SimpleNamespace(
        name="env",
        first_episode_number=0,
        agents_config=types.SimpleNamespace(agents={}),
        use_wandb=use_wandb,
        experiment="exp",
        training_run_name="run",
    )
    return cast(FlowGamesEnvironment, stub)


@pytest.fixture
def _spy_goggles(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch goggles so ``_init_loggers`` records instead of really logging."""
    captured: dict[str, Any] = {"wandb_calls": []}

    def fake_wandb_handler(
        *, project: str, config: dict[str, Any]
    ) -> MagicMock:
        captured["wandb_calls"].append({"project": project, "config": config})
        return MagicMock()

    monkeypatch.setattr(
        env_module.gg, "get_logger", lambda *a, **k: MagicMock()
    )
    monkeypatch.setattr(env_module.gg, "WandBHandler", fake_wandb_handler)
    monkeypatch.setattr(env_module.gg, "attach", lambda *a, **k: None)
    # The console attach is covered by test_console_attach; stub it out so
    # this test never reaches goggles' transport.
    monkeypatch.setattr(env_module, "attach_console", lambda **k: None)
    # Isolate the module-global loggers registry from other tests.
    monkeypatch.setattr(env_module, "loggers", {})
    return captured


def test_init_loggers_uses_wandb_project_from_settings(
    monkeypatch: pytest.MonkeyPatch, _spy_goggles: dict[str, Any]
) -> None:
    """The W&B handler's project comes from ``settings.WANDB_PROJECT``."""
    monkeypatch.setattr(env_module, "WANDB_PROJECT", "custom-proj")

    env_module.FlowGamesEnvironment._init_loggers(_stub_env(use_wandb=True))

    assert len(_spy_goggles["wandb_calls"]) == 1
    assert _spy_goggles["wandb_calls"][0]["project"] == "custom-proj"


def test_init_loggers_skips_wandb_handler_when_disabled(
    _spy_goggles: dict[str, Any],
) -> None:
    """No W&B handler is constructed when ``use_wandb`` is False."""
    env_module.FlowGamesEnvironment._init_loggers(_stub_env(use_wandb=False))

    assert _spy_goggles["wandb_calls"] == []
