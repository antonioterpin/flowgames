"""Unit tests for ``flowgames.settings``.

Settings are read from the environment at import time, so exercising an
override means reimporting the module with a patched environment. We also
patch ``dotenv.load_dotenv`` to a no-op so an ambient ``.env`` cannot inject
values and make these assertions non-deterministic.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest

import flowgames.settings as settings_module


@pytest.fixture(autouse=True)
def _restore_settings_module() -> Any:
    """Reload ``flowgames.settings`` against the ambient env after each test."""
    yield
    importlib.reload(settings_module)


def test_wandb_project_default_is_lowercase_flowgames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the override, the project defaults to ``flowgames``.

    This matches the project the environment's W&B handler actually logs to,
    so the default is unified across code paths.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("FLOWGAMES_WANDB_PROJECT", raising=False)

    reloaded = importlib.reload(settings_module)

    assert reloaded.WANDB_PROJECT == "flowgames"


def test_wandb_project_honors_override_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``FLOWGAMES_WANDB_PROJECT`` overrides the default project name."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("FLOWGAMES_WANDB_PROJECT", "my-custom-project")

    reloaded = importlib.reload(settings_module)

    assert reloaded.WANDB_PROJECT == "my-custom-project"
