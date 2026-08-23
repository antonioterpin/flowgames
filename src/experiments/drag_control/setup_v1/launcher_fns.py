"""Launcher function registry for drag_control (setup_v1).

Re-exports the shared registry from
:mod:`experiments.drag_control.common.launcher_fns`.
"""

from experiments.drag_control.common.launcher_fns import (
    launch_filter_bank,
    launcher_fns,
)

__all__ = ["launch_filter_bank", "launcher_fns"]
