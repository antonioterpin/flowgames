"""Shared setup for the experiments tests.

The DreamerV3 fork is a git submodule whose packages (``dreamerv3``,
``embodied``) are imported from its root; the Dreamer launcher puts it on
``sys.path`` at import time. Doing the same here, before any test module is
imported, lets the Dreamer tests import those packages at module level like
any other dependency and keeps the import block isort-clean.
"""

from experiments.drag_control.shared.agents.dreamer.paths import (
    ensure_importable,
)

ensure_importable()
