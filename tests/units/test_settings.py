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


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        pytest.param(None, "flowgames", id="default"),
        pytest.param("my-custom-project", "my-custom-project", id="override"),
    ],
)
def test_wandb_project_follows_override_env_var(
    monkeypatch: pytest.MonkeyPatch,
    override: str | None,
    expected: str,
) -> None:
    """``FLOWGAMES_WANDB_PROJECT`` overrides the ``flowgames`` default.

    The default matches the project the environment's W&B handler actually
    logs to, so the default is unified across code paths.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if override is None:
        monkeypatch.delenv("FLOWGAMES_WANDB_PROJECT", raising=False)
    else:
        monkeypatch.setenv("FLOWGAMES_WANDB_PROJECT", override)

    reloaded = importlib.reload(settings_module)

    assert reloaded.WANDB_PROJECT == expected, (
        f"With FLOWGAMES_WANDB_PROJECT={override!r} the project must be "
        f"{expected!r}, got {reloaded.WANDB_PROJECT!r}"
    )
