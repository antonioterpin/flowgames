"""Launcher function registry for drag_control (setup_v0).

Re-exports the setup's shared registry from
:mod:`experiments.shared.launcher_fns` (devices, RL agents, oracle).
"""

from experiments.shared.launcher_fns import (
    launch_filter_bank,
    launcher_fns,
)

__all__ = ["launch_filter_bank", "launcher_fns"]
