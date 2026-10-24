"""Launcher function registry shared by drag_control setups.

The rig's shared registry (:mod:`experiments.shared.launcher_fns`) plus
drag_control's scripted-sine oracle.
"""

from collections.abc import Callable

from experiments.drag_control.shared.agents.oracle import launch_oracle_agent
from experiments.shared.launcher_fns import launch_filter_bank
from experiments.shared.launcher_fns import launcher_fns as _rig_launcher_fns

__all__ = ["launch_filter_bank", "launcher_fns"]

launcher_fns: dict[str, Callable[..., None]] = {
    **_rig_launcher_fns,
    "launch_oracle_agent": launch_oracle_agent,
}
