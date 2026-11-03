"""Check shared console attachment with W&B enabled and disabled.

A stub environment and logger spies exercise _init_loggers directly.
"""

from __future__ import annotations

import types
from typing import cast

import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.logging import CONSOLE_HANDLER_NAME
from tests.support.goggles_spy import GogglesSpy, spy_goggles


def _stub_env(*, use_wandb: bool) -> FlowGamesEnvironment:
    """A minimal stand-in for a FlowGamesEnvironment ``_init_loggers`` call."""
    stub = types.SimpleNamespace(
        name="env",
        first_episode_number=0,
        agents_config=types.SimpleNamespace(agents={}),
        use_wandb=use_wandb,
        experiment="exp",
        training_run_name="run",
        wandb_extras={},
    )
    return cast(FlowGamesEnvironment, stub)


@pytest.fixture
def console_spy(monkeypatch: pytest.MonkeyPatch) -> GogglesSpy:
    """Record the console handlers ``_init_loggers`` attaches, and their scopes.

    The console handler is built inside ``flowgames.logging``, so the spy is
    installed on the goggles module itself rather than on a name imported into
    ``env``: that keeps the whole real attach path under test.
    """
    spy = spy_goggles(monkeypatch, env_module)
    # Isolate the module-global loggers registry from other tests.
    monkeypatch.setattr(env_module, "loggers", {})
    return spy


@pytest.mark.parametrize("use_wandb", [False, True])
def test_init_loggers_attaches_console_regardless_of_wandb(
    console_spy: GogglesSpy, use_wandb: bool
) -> None:
    """The console handler is attached whether or not W&B is enabled."""
    env_module.FlowGamesEnvironment._init_loggers(
        _stub_env(use_wandb=use_wandb)
    )

    assert len(console_spy.console) == 1, (
        f"Expected one console attach with use_wandb={use_wandb}, got "
        f"{console_spy.console}"
    )
    attached = console_spy.console[0]
    assert (
        attached["name"] == CONSOLE_HANDLER_NAME
    ), f"Expected {CONSOLE_HANDLER_NAME}, got {attached['name']}"
    assert attached["scopes"] == [
        "flowgames"
    ], f"Expected ['flowgames'], got {attached['scopes']}"
