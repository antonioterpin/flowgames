"""Tests that the environment owns exactly one W&B handler, fully configured.

The environment is the single attach point for the ``flowgames`` scope's W&B
handler: experiment entry points hand it their run-identifying fields through
``env_config["wandb_extras"]`` instead of attaching a second handler of their
own. Two handlers on one scope means two W&B runs, each receiving every metric.

The handler must also carry, at construction:

- the project from ``flowgames.settings.WANDB_PROJECT`` (the
  ``FLOWGAMES_WANDB_PROJECT`` override), not a hardcoded literal;
- its name, so the bus rebuilds it under the name a successor environment's
  ``_init_loggers`` detaches. goggles keys handlers by name and serializes
  only what the constructor takes -- a name assigned after construction is
  dropped in transit.

Nothing detaches the handler at shutdown: the logging host applies a detach
ahead of the events it still has queued, so a shutdown-time detach discards
every not-yet-dispatched event of the run being shut down (issue #153). The
stale handler is instead detached by the next environment that wants the
name, and the host's own wind-down closes it otherwise.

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
    # Isolate the module-global registries from other tests.
    monkeypatch.setattr(env_module, "loggers", {})
    monkeypatch.setattr(env_module, "_ATTACHED_WANDB_HANDLER_NAMES", set())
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


def test_init_loggers_attaches_one_handler_under_its_detach_name(
    goggles_spy: GogglesSpy,
) -> None:
    """One handler reaches the ``flowgames`` scope, named at construction."""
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
    detach_name = cast(Any, stub)._wandb_handler_name
    assert attached.get("name") == detach_name, (
        f"The handler must be constructed under the name a successor env "
        f"detaches ({detach_name!r}), got {attached.get('name')!r}"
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


def test_the_detach_name_has_a_single_writer() -> None:
    """Only ``_init_loggers`` writes ``_wandb_handler_name``.

    ``__init__`` used to re-initialize it to ``None`` further down, after its
    own call to ``_init_loggers`` had set it -- so the detach gated on that
    attribute never ran and the stale handler was never replaced. Nothing at
    run time distinguishes that from a run with W&B disabled, so pin the
    single-writer shape instead.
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
    }, f"Expected only _init_loggers to assign the detach name, got {writers}"


def test_init_loggers_detaches_only_a_stale_same_name_handler(
    goggles_spy: GogglesSpy,
) -> None:
    """A fresh process never detaches; a successor env detaches, then attaches.

    The first environment in a process must not send a detach for a name the
    logging host has never seen (the host would log an error for it). A
    second environment reusing the name must detach the stale handler before
    attaching its own, or goggles' first-registration-wins dedup routes its
    events into the previous run.
    """
    env_module.FlowGamesEnvironment._init_loggers(_stub_env(use_wandb=True))

    assert goggles_spy.detach == [], (
        f"The first attach in a process must not be preceded by a detach, "
        f"got {goggles_spy.detach}"
    )

    env_module.FlowGamesEnvironment._init_loggers(_stub_env(use_wandb=True))

    assert goggles_spy.detach == [
        {"name": "flowgames_wandb_env", "scope": "flowgames"}
    ], (
        f"A successor env must detach exactly the stale handler, got "
        f"{goggles_spy.detach}"
    )
    wandb_ops = [op for op in goggles_spy.ops if "wandb" in op[1]]
    assert wandb_ops == [
        ("attach", "flowgames_wandb_env"),
        ("detach", "flowgames_wandb_env"),
        ("attach", "flowgames_wandb_env"),
    ], f"The stale detach must precede the re-attach, got {wandb_ops}"


def test_nothing_detaches_the_wandb_handler_outside_init_loggers() -> None:
    """``_init_loggers`` is the only ``gg.detach`` call site in the module.

    The shutdown path used to detach the handler; the logging host applies a
    detach ahead of the events it still has queued, so that discarded every
    not-yet-dispatched event of the run being shut down -- all of the final
    episode's W&B data in an online run (issue #153).
    """
    tree = ast.parse(Path(inspect.getfile(env_module)).read_text())
    callers = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        and any(
            isinstance(node, ast.Attribute)
            and node.attr == "detach"
            and isinstance(node.value, ast.Name)
            and node.value.id == "gg"
            for node in ast.walk(function)
        )
    }

    assert callers == {"_init_loggers"}, (
        f"gg.detach must only be called by _init_loggers (a shutdown-time "
        f"detach loses queued W&B events), got {callers}"
    )


def test_wandb_handler_name_survives_a_goggles_round_trip() -> None:
    """Goggles rebuilds the handler under the name it was given.

    ``gg.attach`` serializes the handler to the bus process, which rebuilds it
    from the payload. A goggles that drops ``name`` there re-registers the
    env's handler as ``"wandb"``: the shutdown detach then fails, and any
    second handler on the scope silently wins or loses the name-keyed dedup.
    """
    handler = gg.WandBHandler(
        name="flowgames_wandb_env", project="proj", config={}
    )

    rebuilt = gg.WandBHandler.from_dict(handler.to_dict())

    assert (
        rebuilt.name == "flowgames_wandb_env"
    ), f"goggles dropped the handler name in transit, got {rebuilt.name!r}"
