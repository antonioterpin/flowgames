"""Recording backend operations and hardware selection."""

from typing import Protocol

import numpy as np

from flowgames import settings
from flowgames.recording.network.config import NetworkRecordingConfig


class Recorder(Protocol):
    """Acquire snapshots or record encoded video for episode boundaries."""

    def start(self) -> None:
        """Open the source."""

    def grab_image(self) -> np.ndarray:
        """Return one grayscale frame for a snapshot."""
        ...

    def poll(self) -> bool:
        """Check whether video recording is making progress."""
        ...

    def start_episode(self, episode: int) -> None:
        """Begin an episode's video span."""

    def stop_episode(self) -> None:
        """Finish an episode's video span."""

    def close(self) -> None:
        """Release the source and finish pending artifacts."""


def get_recorder(config: NetworkRecordingConfig) -> Recorder:
    """Construct an independent recorder for hardware or simulation."""
    if settings.RUN_ON_HARDWARE:
        from flowgames.recording.network.hw.recorder import (  # noqa: PLC0415 - load only the selected recording backend
            NetworkRecorder,
        )

        return NetworkRecorder(config)
    from flowgames.recording.simulation import (  # noqa: PLC0415 - selected simulation backend
        SimulatedRecorder,
    )

    return SimulatedRecorder(config)
