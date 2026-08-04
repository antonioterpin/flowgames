"""Tests that the environment always wires the shared console handler.

Console output must not depend on Weights & Biases: the attach used to sit
inside ``if self.use_wandb:``, so a run with W&B disabled printed nothing. The
handler must also be the shared ``flowgames.logging.attach_console`` one --
goggles deduplicates handlers by name alone (first writer wins), so an attach
that spelled the name or the level differently would either duplicate console
output or silently fix the verbosity for every process on the socket.

Like ``test_wandb_handler_project``, this drives the ``_init_loggers`` seam
with a lightweight stub ``self`` and spies on the goggles calls it makes.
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
def _console_spy(monkeypatch: pytest.MonkeyPatch) -> GogglesSpy:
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
    _console_spy: GogglesSpy, use_wandb: bool
) -> None:
    """The console handler is attached whether or not W&B is enabled."""
    env_module.FlowGamesEnvironment._init_loggers(
        _stub_env(use_wandb=use_wandb)
    )

    assert len(_console_spy.console) == 1, (
        f"Expected one console attach with use_wandb={use_wandb}, got "
        f"{_console_spy.console}"
    )
    attached = _console_spy.console[0]
    assert (
        attached["name"] == CONSOLE_HANDLER_NAME
    ), f"Expected {CONSOLE_HANDLER_NAME}, got {attached['name']}"
    assert attached["scopes"] == [
        "flowgames"
    ], f"Expected ['flowgames'], got {attached['scopes']}"
