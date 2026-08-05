"""Spy on the goggles calls FlowGames makes, without goggles' transport.

goggles runs handlers in a separate bus process, so a value logged in a
test cannot be captured in-process; tests instead record the calls the
code under test makes TO goggles (logger scopes, handler construction and
attachment) and assert on those.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest


@dataclass
class GogglesSpy:
    """Recorded goggles calls, keyed by API.

    Attributes:
        get_logger: One entry per ``gg.get_logger`` call, recording its
            ``scope`` and ``config_wandb``.
        console: One entry per ``gg.ConsoleHandler`` construction, holding
            the construction kwargs; ``gg.attach`` annotates the entry with
            the ``scopes`` it was attached under -- together the full
            configuration goggles would key by handler name.
        wandb: One entry per ``gg.WandBHandler`` construction, holding the
            construction kwargs (``name``, ``project``, ``config``) and,
            once attached, the ``scopes`` annotated by ``gg.attach``. An
            entry without ``scopes`` was built but never attached.
        detach: One entry per ``gg.detach`` call, recording ``name`` and
            ``scope``.
        ops: Interleaved ``("attach" | "detach", handler_name)`` pairs in
            call order, for asserting attach/detach ordering.
    """

    get_logger: list[dict[str, Any]] = field(default_factory=list)
    console: list[dict[str, Any]] = field(default_factory=list)
    wandb: list[dict[str, Any]] = field(default_factory=list)
    detach: list[dict[str, Any]] = field(default_factory=list)
    ops: list[tuple[str, str]] = field(default_factory=list)


def spy_goggles(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType
) -> GogglesSpy:
    """Patch ``module.gg`` so goggles calls are recorded, not performed.

    ``get_logger`` returns a fresh ``MagicMock`` so the code under test can
    keep using it; console and W&B handlers are their own config records, so
    the attach spy can annotate the very entry the construction produced.
    """
    spy = GogglesSpy()

    def fake_get_logger(
        _name: str,
        *,
        scope: str,
        with_metrics: bool,
        config_wandb: dict[str, Any],
    ) -> MagicMock:
        spy.get_logger.append({"scope": scope, "config_wandb": config_wandb})
        return MagicMock()

    def fake_console_handler(**kwargs: Any) -> dict[str, Any]:
        record: dict[str, Any] = dict(kwargs)
        spy.console.append(record)
        return record

    def fake_wandb_handler(**kwargs: Any) -> dict[str, Any]:
        record: dict[str, Any] = dict(kwargs)
        spy.wandb.append(record)
        return record

    def fake_attach(handler: Any, *, scopes: list[str]) -> None:
        if isinstance(handler, dict):
            handler["scopes"] = scopes
            spy.ops.append(("attach", str(handler.get("name"))))

    def fake_detach(name: str, scope: str) -> None:
        spy.detach.append({"name": name, "scope": scope})
        spy.ops.append(("detach", name))

    monkeypatch.setattr(module.gg, "get_logger", fake_get_logger)
    monkeypatch.setattr(module.gg, "ConsoleHandler", fake_console_handler)
    monkeypatch.setattr(module.gg, "WandBHandler", fake_wandb_handler)
    monkeypatch.setattr(module.gg, "attach", fake_attach)
    monkeypatch.setattr(module.gg, "detach", fake_detach)
    return spy
