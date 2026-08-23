"""Dreamer agent launcher for FlowGames experiments.

Importing this package makes the DreamerV3 fork (a git submodule under
``third_party/dreamerv3``) importable as ``dreamerv3`` / ``embodied``; see
the ``README.md`` next to this file.
"""

from experiments.drag_control.common.agents.dreamer.paths import (
    ensure_importable,
)

ensure_importable()

# The launcher imports the fork, so the path above must be installed first
# (E402 is off for this file in pyproject.toml).
from experiments.drag_control.common.agents.dreamer.launch import (
    launch_dreamer_agent,
)

__all__ = ["launch_dreamer_agent"]
