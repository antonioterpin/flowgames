"""A no-op logger satisfying the full goggles ``GogglesLogger`` Protocol.

Pass it anywhere a ``gg.GogglesLogger`` is expected (e.g. the env's ``Loggers``)
to silence logging in tests without a per-call type-ignore. Every method is a
no-op; broad ``*args``/``**kwargs`` signatures conform to the Protocol without
importing goggles' internal payload types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self


class NullLogger:
    """No-op ``GogglesLogger``: swallows every text and data logging call."""

    def bind(self, *args: Any, **kwargs: Any) -> Self:
        """No-op; returns self so chained ``bind(...)`` keeps working."""
        return self

    def set_level(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def log(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def debug(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def info(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def warning(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def error(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def critical(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def push(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def scalar(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def image(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def video(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def artifact(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def vector_field(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def trajectories(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def histogram(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""

    def dictionary(self, *args: Any, **kwargs: Any) -> None:
        """No-op."""


if TYPE_CHECKING:
    import goggles as gg

    # Conformance guard: must satisfy the full GogglesLogger Protocol.
    _: gg.GogglesLogger = NullLogger()
