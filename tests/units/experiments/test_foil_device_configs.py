"""Shared foil and load-cell configuration tests.

Validate shared device settings through the runtime parsers without fixing
their values; unknown keys must not be silently dropped.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import MagicMock

import goggles as gg
import pytest

from experiments.shared.composition import load_shared_config
from flowgames.actuation.actuator import get_actuator_config_from_dict
from flowgames.actuation.kstx06plus.config import (
    ActuatorConfigKstx06Plus,
)
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.load_cell_launcher import parse_load_cell_config


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Catches what the parsers log, the dropped-key warning included."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    return log


def _foil() -> ActuatorConfigKstx06Plus:
    """The joints' config, parsed as a run parses it."""
    config = get_actuator_config_from_dict(load_shared_config("kstx06plus"))
    assert isinstance(
        config, ActuatorConfigKstx06Plus
    ), f"kstx06plus.yaml must build a KSTX06plus config, got {config!r}"
    return config


def _load_cell() -> LoadCellConfig:
    """The load cell's config, parsed as a run parses it."""
    return parse_load_cell_config(load_shared_config("load_cell"))


@pytest.mark.parametrize("parse", [_foil, _load_cell], ids=["foil", "cell"])
def test_neither_file_has_a_key_its_parser_would_drop(
    parse: Callable[[], object], logger: MagicMock
) -> None:
    """A dropped key loads its default without a trace, but for a warning."""
    parse()

    assert not logger.warning.called, (
        "A key would be dropped: "
        f"{[c.args[0] for c in logger.warning.call_args_list]}"
    )
