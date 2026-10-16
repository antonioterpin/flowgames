"""Factory for constructing the active load cell implementation."""

from flowgames.loadcell.hw.can_load_cell import CanLoadCell
from flowgames.loadcell.load_cell import (
    LoadCell,
    LoadCellConfig,
    ReadingCallback,
)
from flowgames.settings import RUN_ON_HARDWARE


def get_load_cell(
    config: LoadCellConfig, on_reading: ReadingCallback | None = None
) -> LoadCell:
    """Construct the load cell for the current environment.

    Returns the CAN driver on hardware. There is no simulated load cell
    until ``feat/sim-loadcell``, so a simulated run is refused rather than
    given a placeholder that would hide a missing force law. A fresh
    instance is created on every call.

    Args:
        config: The configuration for the load cell.
        on_reading: Called with each new ``[lift, drag]`` reading.

    Returns:
        The load cell.

    Raises:
        RuntimeError: In a simulated run.
    """
    if RUN_ON_HARDWARE:
        return CanLoadCell(
            channel=config.channel,
            bitrate=config.bitrate,
            node=config.node,
            startup_timeout_s=config.startup_timeout_s,
            stale_after_s=config.stale_after_s,
            reply_timeout_s=config.reply_timeout_s,
            tare_settle_s=config.tare_settle_s,
            on_reading=on_reading,
        )
    raise RuntimeError(
        "There is no simulated load cell yet: it comes with feat/sim-loadcell. "
        "Leave the load cell node out of simulated runs until then."
    )
