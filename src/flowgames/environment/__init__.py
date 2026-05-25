"""Environment package.

The shared types, the environment state, and the finite-state machine are
ported; the orchestrating ``FlowGamesEnvironment`` (env.py) and its wrappers
are not yet.
"""

from flowgames.environment.finite_state_machine import (
    AgentPhase,
    FlowGamesFSM,
    FSMOutcome,
    FSMOutcomeType,
)
from flowgames.environment.state import (
    AgentState,
    ComponentStatus,
    FlowGamesEnvironmentState,
)
from flowgames.environment.types import FlowGamesAction

__all__ = [
    "AgentPhase",
    "AgentState",
    "ComponentStatus",
    "FSMOutcome",
    "FSMOutcomeType",
    "FlowGamesAction",
    "FlowGamesEnvironmentState",
    "FlowGamesFSM",
]
