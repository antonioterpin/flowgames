"""Scriptable stand-ins for ``portal.Client`` and its futures.

Tests that drive RPC consumers (the Gym wrapper, the replay agent) script
the feedbacks a fake client serves instead of standing up a real portal
server. ``FakePortalClient`` pops one feedback dict per ``get_obs`` call
and records every ``perform_action`` payload.
"""

from __future__ import annotations

from typing import Any


class FakeFuture:
    """Stand-in for a portal RPC future: resolves to a stored value."""

    def __init__(self, value: Any) -> None:
        """Store the value ``result()`` returns."""
        self._value = value

    def result(self, timeout: float | None = None) -> Any:
        """Return the stored value immediately."""
        return self._value


class FakePortalClient:
    """Scriptable ``portal.Client`` replacement.

    ``get_obs`` pops feedback dicts from ``feedbacks`` in order. A
    ``"_advance_to"`` key (consumed, not forwarded) sets ``clock["value"]``
    before the feedback is returned, so a test can drive a fake monotonic
    clock in lockstep with the script. Once the script is exhausted,
    ``exhausted_feedback`` is returned when given (a safety net so no test
    can spin forever); otherwise exhaustion raises ``RuntimeError``.

    ``perform_action`` appends the raw action dict to ``actions`` and
    resolves to ``True``. ``connect`` always succeeds; ``close`` sets
    ``closed``.
    """

    def __init__(
        self,
        feedbacks: list[dict[str, Any]],
        *,
        clock: dict[str, float] | None = None,
        exhausted_feedback: dict[str, Any] | None = None,
    ) -> None:
        """Script the feedbacks and optional clock/exhaustion behavior."""
        # Copied because "_advance_to" is popped from the served dicts.
        self._feedbacks = [dict(fb) for fb in feedbacks]
        self._clock = clock
        self._exhausted_feedback = exhausted_feedback
        self.actions: list[dict[str, Any]] = []
        self.calls: list[str] = []
        self.reset_inputs: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def connect(self, timeout: float | None = None) -> bool:
        """Pretend connection always succeeds."""
        return True

    def get_obs(self, _agent_id: str) -> FakeFuture:
        """Serve the next scripted feedback (advancing the clock if asked)."""
        self.calls.append("get_obs")
        if self._feedbacks:
            feedback = self._feedbacks.pop(0)
        elif self._exhausted_feedback is not None:
            feedback = dict(self._exhausted_feedback)
        else:
            raise RuntimeError("No more observations available")
        advance = feedback.pop("_advance_to", None)
        if advance is not None and self._clock is not None:
            self._clock["value"] = float(advance)
        return FakeFuture(feedback)

    def prepare_episode(
        self, agent_id: str, options: dict[str, Any]
    ) -> FakeFuture:
        """Record the reset inputs before initial observation polling."""
        self.calls.append("prepare_episode")
        self.reset_inputs.append((agent_id, options))
        return FakeFuture(True)

    def perform_action(self, action: dict[str, Any]) -> FakeFuture:
        """Record the raw action dict and resolve to success."""
        self.actions.append(action)
        return FakeFuture(True)

    def close(self, timeout: float | None = None) -> None:
        """Mark the client as closed."""
        self.closed = True
