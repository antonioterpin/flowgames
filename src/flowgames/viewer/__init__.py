"""FlowGames viewer: an MJPEG + plots view of the live environment.

The viewer runs as an async, non-acting agent (``launch_viewer_agent`` in
:mod:`flowgames.viewer.app`) that pulls observations from the env and re-serves
them; ``TopicStreamBuffer`` holds the latest frame / value window it renders.
"""

from flowgames.viewer.streams import (
    StreamConfig,
    StreamSpec,
    TopicStreamBuffer,
)

__all__ = [
    "StreamConfig",
    "StreamSpec",
    "TopicStreamBuffer",
]
