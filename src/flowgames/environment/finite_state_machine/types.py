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
