"""Shared setup for the experiments tests.

The DreamerV3 fork is a git submodule whose packages (``dreamerv3``,
``embodied``) are imported from its root; the Dreamer launcher puts it on
``sys.path`` at import time. Doing the same here, before any test module is
imported, lets the Dreamer tests import those packages at module level like
any other dependency and keeps the import block isort-clean.
"""

from collections.abc import Iterator
from pathlib import Path

import goggles as gg
import pytest

from experiments.open_loop_optimization.shared.solvers import _io
from experiments.shared.agents.dreamer.paths import (
    ensure_importable,
)

ensure_importable()


@pytest.fixture
def trial_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Store real trial artifacts synchronously within one unit test."""
    scope = "flowgames.experiments.open_loop_optimization"
    name = f"test-trials:{tmp_path}"
    bus = gg.EventBus()
    bus.attach(
        [gg.LocalStorageHandler(tmp_path, name=name).to_dict()], scopes=[scope]
    )
    monkeypatch.setattr(
        type(_io.logger),
        "_dispatch",
        lambda self, event, **kwargs: bus.emit(event),
    )
    try:
        yield
    finally:
        bus.shutdown()
