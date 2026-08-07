"""Tests that the environment owns exactly one W&B handler, fully configured.

The environment is the single attach point for the ``flowgames`` scope's W&B
handler: experiment entry points hand it their run-identifying fields through
``env_config["wandb_extras"]`` instead of attaching a second handler of their
own. Two handlers on one scope means two W&B runs, each receiving every metric.

The handler must also carry, at construction:

- the project from ``flowgames.settings.WANDB_PROJECT`` (the
  ``FLOWGAMES_WANDB_PROJECT`` override), not a hardcoded literal;
- its name, so the bus rebuilds the single registration under a stable key.
  goggles keys handlers by name and serializes only what the constructor
  takes -- a name assigned after construction is dropped in transit.

Rather than stand up the whole environment process machinery, we drive the
``_init_loggers`` seam directly with a lightweight stub ``self`` and spy on
the goggles calls it makes via the shared ``tests/support/goggles_spy``
helper. The serialization round-trip runs against the real goggles.
"""

from __future__ import annotations

import ast
import inspect
import types
from pathlib import Path
from typing import Any, cast

import goggles as gg
import pytest

import flowgames.environment.env as env_module
from flowgames.environment.env import FlowGamesEnvironment
from tests.support.goggles_spy import GogglesSpy, spy_goggles


def _stub_env(
    *, use_wandb: bool, wandb_extras: dict[str, Any] | None = None
) -> FlowGamesEnvironment:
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
        wandb_extras=dict(wandb_extras or {}),
    )
    return cast(FlowGamesEnvironment, stub)


@pytest.fixture
def goggles_spy(monkeypatch: pytest.MonkeyPatch) -> GogglesSpy:
    """Patch goggles so ``_init_loggers`` records instead of really logging."""
    spy = spy_goggles(monkeypatch, env_module)
    # Isolate the module-global loggers registry from other tests.
    monkeypatch.setattr(env_module, "loggers", {})
    return spy


def test_init_loggers_uses_wandb_project_from_settings(
    monkeypatch: pytest.MonkeyPatch, goggles_spy: GogglesSpy
) -> None:
    """The W&B handler's project comes from ``settings.WANDB_PROJECT``."""
    monkeypatch.setattr(env_module, "WANDB_PROJECT", "custom-proj")

    env_module.FlowGamesEnvironment._init_loggers(_stub_env(use_wandb=True))

    assert (
        len(goggles_spy.wandb) == 1
    ), f"Exactly one W&B handler is expected, got {goggles_spy.wandb}"
    assert (
        goggles_spy.wandb[0]["project"] == "custom-proj"
    ), f"The project must come from settings, got {goggles_spy.wandb[0]}"


def test_init_loggers_skips_wandb_handler_when_disabled(
    goggles_spy: GogglesSpy,
) -> None:
    """No W&B handler is constructed when ``use_wandb`` is False."""
    env_module.FlowGamesEnvironment._init_loggers(_stub_env(use_wandb=False))

    assert (
        goggles_spy.wandb == []
    ), f"use_wandb=False must build no handler, got {goggles_spy.wandb}"


def test_init_loggers_attaches_one_stably_named_handler(
    goggles_spy: GogglesSpy,
) -> None:
    """One stably named handler reaches the ``flowgames`` scope."""
    stub = _stub_env(use_wandb=True)

    env_module.FlowGamesEnvironment._init_loggers(stub)

    assert len(goggles_spy.wandb) == 1, (
        "Expected exactly one W&B handler on the flowgames scope, got "
        f"{goggles_spy.wandb}"
    )
    attached = goggles_spy.wandb[0]
    assert attached.get("scopes") == [
        "flowgames"
    ], f"Expected ['flowgames'], got {attached.get('scopes')}"
    handler_name = cast(Any, stub)._wandb_handler_name
    assert attached.get("name") == handler_name, (
        "The handler must be constructed under its stable registry name "
        f"({handler_name!r}), got {attached.get('name')!r}"
    )


def test_init_loggers_merges_wandb_extras_into_the_run_config(
    goggles_spy: GogglesSpy,
) -> None:
    """``wandb_extras`` reach the run config alongside the run identity."""
    env_module.FlowGamesEnvironment._init_loggers(
        _stub_env(
            use_wandb=True, wandb_extras={"trial_id": 3, "solver": "grid"}
        )
    )

    assert goggles_spy.wandb[0]["config"] == {
        "experiment": "exp",
        "training_run": "run",
        "trial_id": 3,
        "solver": "grid",
    }, (
        "wandb_extras must join the run identity in the config, got"
        f" {goggles_spy.wandb[0]['config']}"
    )


def test_the_handler_name_has_a_single_writer() -> None:
    """Only ``_init_loggers`` writes ``_wandb_handler_name``.

    ``__init__`` used to re-initialize it to ``None`` further down, after its
    own call to ``_init_loggers`` had set it. Pin the single-writer shape so
    the stable handler name cannot silently be lost again.
    """
    tree = ast.parse(Path(inspect.getfile(env_module)).read_text())
    writers = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        and any(
            isinstance(node, ast.Attribute)
            and node.attr == "_wandb_handler_name"
            and isinstance(node.ctx, ast.Store)
            for node in ast.walk(function)
        )
    }

    assert writers == {
        "_init_loggers"
    }, f"Expected only _init_loggers to assign the handler name, got {writers}"


def test_shutdown_worker_leaves_handler_finalization_to_goggles() -> None:
    """FlowGames must not race goggles finalization with a stale DETACH."""
    source = inspect.getsource(FlowGamesEnvironment._shutdown_worker)

    assert (
        "gg.detach" not in source
    ), "the shutdown worker must not race goggles with a stale DETACH"
    assert (
        "gg.finish() owns" in source
    ), "the note pinning goggles as the finalization owner must stay"


def test_wandb_handler_name_survives_a_goggles_round_trip() -> None:
    """Goggles rebuilds the handler under the name it was given.

    ``gg.attach`` serializes the handler to the bus process, which rebuilds it
    from the payload. A goggles that drops ``name`` there re-registers the
    env's handler as ``"wandb"``, and any second handler on the scope silently
    wins or loses the name-keyed dedup.
    """
    handler = gg.WandBHandler(
        name="flowgames_wandb_env", project="proj", config={}
    )

    rebuilt = gg.WandBHandler.from_dict(handler.to_dict())

    assert (
        rebuilt.name == "flowgames_wandb_env"
    ), f"goggles dropped the handler name in transit, got {rebuilt.name!r}"
