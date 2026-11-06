"""State definitions for the FlowGames environment.

This module contains dataclasses that hold:
- agent modes/state
- per-agent state
- global environment state
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import portal

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesAction


@dataclass(frozen=True)
class ComponentStatus:
    """Status information for a subprocess in the environment.

    Attributes:
        state: Current state of the process ("ready", "terminated",
            "error", "fatal", "processing", "starting").
        error_message: Optional error message if the process crashed.
    """

    state: Literal[
        "ready", "terminated", "error", "fatal", "processing", "starting"
    ] = "starting"
    error_message: str | None = None


@dataclass
class AgentState:
    """State associated with a single agent.

    Attributes:
        action: latest applied action (if any).
        pending_action: the next action to be applied (if any).
        observation: The latest observation received by the agent.
        reward: The latest reward received by the agent.
        n_steps: Number of times an action has been applied.
        n_observations: Complete observation deliveries, including empty inputs.
        cumulative_reward: Total reward accumulated in the episode.
        cycle_start_time: Timestamp when the current cycle started.
    """

    action: FlowGamesAction | None = None
    pending_action: FlowGamesAction | None = None
    observation: dict = field(default_factory=dict)
    reward: float = 0.0
    cumulative_reward: float = 0.0
    n_steps: int = 0  # of times an action has been applied
    cycle_start_time: float | None = (
        None  # timestamp of when current cycle started
    )
    n_observations: int = 0


@dataclass
class FlowGamesEnvironmentState:
    """Full environment state for FlowGames.

    Attributes:
        agents: Dictionary mapping agent IDs to their states.
        processes: Dictionary of subprocess handles for environment components.
        latest_measurements: Latest hardware/simulated measurements.
        measurement_times: Matching monotonic receipt times in seconds.
        component_status:
            Dictionary mapping component process names to their current
            status (ready, terminated, error, fatal, processing, starting).
    """

    # --- Per agent state ---
    agents: dict[str, AgentState]

    # --- Subprocess handles ---
    processes: dict[str, portal.Process] = field(default_factory=dict)

    # --- Subprocess types ---
    processes_types: dict[str, str] = field(
        default_factory=dict
    )  # e.g., "agent", "torque", "camera", etc.

    # --- Process status ---
    component_status: dict[str, ComponentStatus] = field(default_factory=dict)

    # --- Hardware / simulated measurements ---
    latest_measurements: dict[str, Any] = field(default_factory=dict)

    measurement_times: dict[str, float] = field(default_factory=dict)

    # --- Extra data for custom operations during reset---
    extra: dict[str, Any] = field(default_factory=dict)

    def add_process(
        self,
        process_name: str,
        process: portal.Process,
        process_type: str,
        *,
        track_status: bool = True,
    ) -> FlowGamesEnvironmentState:
        """Add a process handle to the environment state.

        Args:
            process_name: Name of the process.
            process: The portal.Process object.
            process_type: Type of the process (e.g., "agent", "torque",
                "camera").
            track_status: If True, add to component_status for orchestration
                tracking. Set to False for passive components like remote
                streamers that don't receive orchestra commands.
        """
        # Check for existing process with the same name
        if process_name in self.processes:
            raise ValueError(
                f"Process with name '{process_name}' already exists in "
                "the environment state."
            )
        new = dict(self.processes)
        new[process_name] = process
        new_types = dict(self.processes_types)
        new_types[process_name] = process_type

        if track_status:
            # Add a component status entry for tracked processes
            new_status = dict(self.component_status)
            new_status[process_name] = ComponentStatus(state="ready")
            return replace(
                self,
                processes=new,
                processes_types=new_types,
                component_status=new_status,
            )
        return replace(self, processes=new, processes_types=new_types)

    def set_component_status(
        self, process_name: str, status: ComponentStatus
    ) -> FlowGamesEnvironmentState:
        """Update the status of a process in the environment state."""
        new = dict(self.component_status)
        new[process_name] = status
        return replace(self, component_status=new)

    def kill_process(self, process_name: str) -> FlowGamesEnvironmentState:
        """Add a process handle to the environment state."""
        # Check for existing process with the same name
        if process_name not in self.processes:
            raise ValueError(
                f"Process with name '{process_name}' does not exist in "
                "the environment state."
            )
        new_p = dict(self.processes)
        new_ps = dict(self.component_status)
        new_types = dict(self.processes_types)
        process = new_p[process_name]
        process.kill()
        del new_p[process_name]
        del new_types[process_name]
        new_ps.pop(process_name, None)  # Remove process status if it exists
        return replace(
            self,
            processes=new_p,
            component_status=new_ps,
            processes_types=new_types,
        )

    def update_agent(
        self, agent_id: str, **kwargs: Any
    ) -> FlowGamesEnvironmentState:
        """Update fields of a specific agent's state."""
        new_agents = dict(self.agents)
        new_agents[agent_id] = replace(new_agents[agent_id], **kwargs)
        return replace(self, agents=new_agents)

    def update_latest_measure(
        self, measure_name: str, value: Any, *, received_at: float | None = None
    ) -> FlowGamesEnvironmentState:
        """Store a value and its receipt time together in a new snapshot.

        Args:
            measure_name: Topic name.
            value: Latest topic value.
            received_at: Monotonic receipt time; defaults to perf_counter now.
        """
        new_measures = dict(self.latest_measurements)
        new_measures[measure_name] = value
        new_times = dict(self.measurement_times)
        new_times[measure_name] = (
            time.perf_counter() if received_at is None else received_at
        )
        return replace(
            self, latest_measurements=new_measures, measurement_times=new_times
        )

    def update_extra(self, **kwargs: Any) -> FlowGamesEnvironmentState:
        """Update extra data in the environment state."""
        new_extra = dict(self.extra)
        new_extra.update(kwargs)
        return replace(self, extra=new_extra)

    def clear_extra(self) -> FlowGamesEnvironmentState:
        """Clear the extra data dictionary."""
        return replace(self, extra={})

    def remove_extra_keys(self, keys: list[str]) -> FlowGamesEnvironmentState:
        """Remove specific keys from the extra data dictionary."""
        new_extra = dict(self.extra)
        for key in keys:
            new_extra.pop(
                key, None
            )  # Remove key if it exists, ignore otherwise
        return replace(self, extra=new_extra)

    def update(self, **kwargs: Any) -> FlowGamesEnvironmentState:
        """Update any top-level fields of the environment state."""
        return replace(self, **kwargs)

    @staticmethod
    def initialize(agents_config: AgentsConfig) -> FlowGamesEnvironmentState:
        """Factory function to build an initial environment state."""
        agents = {}
        for agent_id, _cfg in agents_config.agents.items():
            agents[agent_id] = AgentState()
        return FlowGamesEnvironmentState(agents=agents)

    def crashed_processes(self) -> dict[str, str]:
        """Verify which processes have crashed.

        Returns:
            A dictionary mapping process names to crash reasons for any
            processes that have crashed.
        """
        crashed: dict[str, str] = {}
        for name, proc in self.processes.items():
            if proc.running:
                continue

            code = proc.exitcode
            if code is None:
                # Process is not running, but parent hasn't observed/reaped
                # the exit status yet
                reason = "stopped (exitcode not observed yet)"
            elif code == 1:
                reason = "crashed with exception"
            elif code == 2:
                reason = "SystemExit / KeyboardInterrupt"
            elif code == -9:
                reason = "killed (SIGKILL)"
            elif code == -15:
                reason = "terminated (SIGTERM)"
            elif code == 0:
                reason = "exited cleanly"
            else:
                reason = f"exitcode={code}"

            crashed[name] = reason
        return crashed
