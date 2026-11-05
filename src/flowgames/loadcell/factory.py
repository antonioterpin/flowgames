"""Factory for constructing the active load cell implementation."""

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

    Returns the CAN driver on hardware, and in simulation the simulated
    load cell, which reads the forces the simulated channel's law gives. A
    fresh instance is created on every call.

    Args:
        config: The configuration for the load cell.
        on_reading: Called with each new ``[lift, drag]`` reading.

    Returns:
        The load cell.
    """
    if RUN_ON_HARDWARE:
        from flowgames.loadcell.can.hw.load_cell import (  # noqa: PLC0415 - selected backend
            CanLoadCell,
        )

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
    from flowgames.loadcell.can.sim.load_cell import (  # noqa: PLC0415 - selected backend
        SimLoadCell,
    )

    return SimLoadCell(config, on_reading=on_reading)
