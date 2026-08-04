"""Finite State Machine types for the FlowGames environment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class AgentPhase(Enum):
    """Phase of an individual agent in the FSM."""

    COMPUTING_ACTION = auto()
    ACTION_SUBMITTED = auto()
    WAITING_FOR_OBS = auto()
    OBS_AVAILABLE = auto()


class ObsFreshness(str, Enum):
    """Per-topic freshness of a delivered observation.

    Relative to the agent's last *complete* delivery (the full obs spec). A
    fresh value un-marks "shown", so a re-arriving topic is fresh again:

    - FRESH: has a value (arrived since the last complete delivery) that
      has not yet been shown to the agent — count this toward per-topic rates.
    - PENDING: shown in a prior incomplete poll and unchanged since, but
      never yet delivered as part of a complete package.
    - STALE: a stale carry-over from the last complete delivery (already
      consumed as part of a full package; no fresh value since).
    """

    FRESH = "fresh"
    PENDING = "pending"
    STALE = "stale"


class FSMOutcomeType(Enum):
    """Semantic outcomes emitted by the FSM."""

    NO_OP = auto()
    APPLY_ACTION = auto()
    RETURN_OBS = auto()
    DENY = auto()


@dataclass(frozen=True)
class FSMOutcome:
    """Outcome returned by an FSM event handler."""

    type: FSMOutcomeType
    agent_id: str | None = None
    reason: str | None = None
    # On RETURN_OBS: whether the full obs spec is present (a complete step),
    # and the fresh topics split into never-shown (fresh) vs already shown in a
    # prior incomplete poll (pending). Topics that are present but in neither
    # set are stale (env fills those in from presence).
    complete: bool = False
    fresh: tuple[str, ...] | None = None
    pending: tuple[str, ...] | None = None
    # On RETURN_OBS for async-obs agents: cumulative per-topic arrival counts
    # at the env. Freshness delivers at most one sample per poll, so bursty
    # arrivals coalesce; the counts let a consumer measure the true topic
    # rate from deltas instead of counting polls.
    obs_counts: tuple[tuple[str, int], ...] | None = None
