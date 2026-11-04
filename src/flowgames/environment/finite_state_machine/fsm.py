"""Finite State Machine for FlowGames environment."""

from flowgames.agents.types import AgentsConfig
from flowgames.environment.finite_state_machine.lock_manager import (
    FlowGamesLockManager,
    LockStrategies,
)

from .types import AgentPhase, FSMOutcome, FSMOutcomeType


class FlowGamesFSM:
    """Finite State Machine for the FlowGames environment.

    Supports:
    - async / sync actions
    - async / sync observations
    """

    def __init__(
        self,
        agents_config: AgentsConfig,
        *,
        lock_strategy: LockStrategies = "per_agent",
    ) -> None:
        """Initialize the FSM.

        Args:
            agents_config: Configuration of the agents in the environment.
            lock_strategy: Locking strategy used for thread safety.
                - "global": one read-write lock shared by all agents.
                - "per_agent": one read-write lock per agent.
        """
        self._obs_barrier = agents_config.obs_barrier
        self._agent_ids = tuple(sorted(agents_config.agents.keys()))
        # Async agents skip their respective sync barrier.
        self._async_obs_ids = frozenset(
            a for a in self._agent_ids if agents_config.agents[a].async_obs
        )
        self._async_action_ids = frozenset(
            a for a in self._agent_ids if agents_config.agents[a].async_actions
        )
        self._reuse_obs_ids = frozenset(
            a
            for a in self._agent_ids
            if agents_config.agents[a].reuse_observations
        )
        self._obs_sync_agent_ids = tuple(
            a for a in self._agent_ids if a not in self._async_obs_ids
        )
        self._action_sync_agent_ids = tuple(
            a for a in self._agent_ids if a not in self._async_action_ids
        )

        # For each agent, which obs topics are required
        self._obs_required: dict[str, set[str]] = {
            agent_id: set(cfg.obs_topics)
            for agent_id, cfg in agents_config.agents.items()
        }

        # For each agent, which reward topics are required
        self._reward_required = {
            agent_id: set(cfg.reward_spec)
            for agent_id, cfg in agents_config.agents.items()
        }

        # Thread safety
        self._lock = FlowGamesLockManager(
            agent_ids=self._agent_ids,
            strategy=lock_strategy,
        )

        # Async-obs only: cumulative per-topic arrival counts. Freshness
        # delivers at most one sample per poll, so bursty arrivals coalesce;
        # the counts let a consumer measure the true topic rate from deltas.
        # Allocated here, NOT in reset(): an episode reset must not rewind a
        # cumulative counter (a rewind reads as a negative rate downstream).
        self._obs_counts: dict[str, dict[str, int]] = {
            agent_id: {} for agent_id in self._agent_ids
        }

        self.reset()

    def reset(self) -> None:
        """Reset FSM to initial state."""
        # Acquire a global write lock to ensure no other operations
        # are in progress while resetting the FSM.
        with self._lock.lock_all(mode="write"):
            # Start-of-episode: agents must first receive an observation
            # (reset semantics).
            # Agents with empty obs_spec and reward_spec are immediately ready.
            self._phase: dict[str, AgentPhase] = {}
            self._obs_ready_agents: dict[str, bool] = {}
            self._reward_received: dict[str, set[str]] = {
                agent_id: set() for agent_id in self._agent_ids
            }

            for agent_id in self._agent_ids:
                self._phase[agent_id] = AgentPhase.WAITING_FOR_OBS
                self._obs_ready_agents[agent_id] = False
                if agent_id in self._async_obs_ids:
                    # Async-obs agents never enter the obs phase cycle.
                    continue
                if not (
                    self._obs_required[agent_id]
                    or self._reward_required[agent_id]
                ):
                    if self._obs_barrier:
                        # ready, but wait for barrier
                        self._obs_ready_agents[agent_id] = True
                    else:
                        # ready immediately
                        self._phase[agent_id] = AgentPhase.OBS_AVAILABLE

            if self._obs_barrier:
                # check if all agents have no obs requirements
                self._try_release_obs_barrier()

            # Agents that have submitted their actions and are waiting
            # for the application of the actions
            self._pending_actions: dict[str, bool] = {
                agent_id: False for agent_id in self._agent_ids
            }

            # For each agent, which obs topics have been received so far
            # (since its last complete delivery).
            self._obs_received: dict[str, set[str]] = {
                agent_id: set() for agent_id in self._agent_ids
            }

            # Async-obs only: topics already shown to the agent in an incomplete
            # poll since its last complete delivery (drives pending).
            # (_obs_counts deliberately does NOT reset here: it is cumulative
            # for the FSM's lifetime.)
            self._obs_available: dict[str, set[str]] = {
                agent_id: set() for agent_id in self._reuse_obs_ids
            }
            self._shown: dict[str, set[str]] = {
                agent_id: set() for agent_id in self._agent_ids
            }

    def phase_of_agent(self, agent_id: str) -> AgentPhase:
        """Get the current phase of an agent.

        Args:
            agent_id: ID of the agent.

        Returns:
            Current phase of the agent.
        """
        with self._lock.lock_agent(agent_id, mode="read"):
            return self._phase[agent_id]

    def on_action_received(self, agent_id: str) -> list[FSMOutcome]:
        """Handle action received from an agent.

        This event is triggered when an agent finishes computing an action
        and attempts to submit it to the environment.

        Args:
            agent_id: ID of the agent submitting the action.

        Returns:
            A list of FSMOutcome describing how the environment should react:

            - DENY (one):
                The agent attempted to submit an action in an invalid phase.
                The action must be rejected.

            - APPLY_ACTION (one per agent):
                The action should be applied immediately. This happens for an
                async-action agent on submission, or for the sync-action agents
                together once all of them have submitted.

            - NO_OP (one):
                A sync-action agent's action has been recorded, but not all
                sync-action agents have submitted yet. No further action is
                taken at this time.
        """
        # async-actions path: this agent applies immediately (sync-action
        # agents instead block on the barrier below).
        if agent_id in self._async_action_ids:
            with self._lock.lock_agent(agent_id, mode="write"):
                denied = self._mark_action_submitted(agent_id)
                if denied is not None:
                    return [denied]
                return [
                    FSMOutcome(FSMOutcomeType.APPLY_ACTION, agent_id=agent_id)
                ]

        # sync-actions path
        # Without a single lock over "mark pending + check all()", two
        # agents could both
        # observe "all pending" and each emit APPLY_ACTION for all agents
        # (duplicate release).
        with self._lock.lock_all(mode="write"):
            denied = self._mark_action_submitted(agent_id)
            if denied is not None:
                return [denied]
            sync_ids = self._action_sync_agent_ids
            if all(self._pending_actions[a] for a in sync_ids):
                # Only the sync subset: async-action agents were already
                # applied on their immediate path.
                return [
                    FSMOutcome(FSMOutcomeType.APPLY_ACTION, agent_id=a)
                    for a in self._action_sync_agent_ids
                    if self._pending_actions[a]
                ]

            return [FSMOutcome(FSMOutcomeType.NO_OP)]

    def _mark_action_submitted(self, agent_id: str) -> FSMOutcome | None:
        """Record an action submission; a DENY outcome if not allowed.

        Async-obs agents skip the obs phase cycle, so their submissions are
        gated on no-pending-action instead of the COMPUTING_ACTION phase.
        Caller must hold the agent's write lock.
        """
        if agent_id in self._async_obs_ids:
            if self._pending_actions[agent_id]:
                return FSMOutcome(
                    FSMOutcomeType.DENY,
                    agent_id=agent_id,
                    reason="action already pending",
                )
        elif self._phase[agent_id] != AgentPhase.COMPUTING_ACTION:
            return FSMOutcome(
                FSMOutcomeType.DENY,
                agent_id=agent_id,
                reason="action not allowed in current phase",
            )
        else:
            self._phase[agent_id] = AgentPhase.ACTION_SUBMITTED
        self._pending_actions[agent_id] = True
        return None

    def on_action_applied(self, agent_id: str) -> FSMOutcome:
        """Handle action applied event.

        This event is triggered by the environment after executing the
        previously submitted action. It advances the agent into the
        observation-collection phase.

        Args:
            agent_id: ID of the agent whose action was applied.

        Returns:
            FSMOutcome describing the validity of the transition:

            - DENY:
                No action was pending from the agent when this event was
                triggered.
                Indicates an invalid or out-of-order call.

            - NO_OP:
                The agent was pending and has been processed.
                The agent has been advanced to the observation-collection phase.
        """
        with self._lock.lock_agent(agent_id, mode="write"):
            if not self._pending_actions[agent_id]:
                return FSMOutcome(
                    FSMOutcomeType.DENY,
                    agent_id=agent_id,
                    reason="no pending action to apply",
                )

            self._pending_actions[agent_id] = False
            if agent_id in self._async_obs_ids:
                # Outside the obs phase cycle; freshness is consumed by
                # on_obs_requested, so nothing else to reset.
                return FSMOutcome(FSMOutcomeType.NO_OP)
            self._phase[agent_id] = AgentPhase.WAITING_FOR_OBS
            self._obs_received[agent_id].clear()

            # agents with no obs requirements
            if (
                not self._obs_required[agent_id]
                and self._reward_required[agent_id]
                == self._reward_received[agent_id]
            ):
                if self._obs_barrier:
                    self._obs_ready_agents[agent_id] = True
                else:
                    self._phase[agent_id] = AgentPhase.OBS_AVAILABLE

        # if an agent with no obs requirements is the last to apply action
        # and all the other agents have already received their obs,
        # we need to release the obs barrier
        with self._lock.lock_all(mode="write"):
            if (
                not self._obs_required[agent_id]
                and self._reward_required[agent_id]
                == self._reward_received[agent_id]
                and self._obs_barrier
            ):
                self._try_release_obs_barrier()

        return FSMOutcome(FSMOutcomeType.NO_OP)

    def _record_async_observation(self, agent_id: str, topic: str) -> None:
        """Record freshness and availability while holding the FSM lock."""
        self._obs_received[agent_id].add(topic)
        if agent_id in self._reuse_obs_ids:
            self._obs_available[agent_id].add(topic)
        self._shown[agent_id].discard(topic)
        counts = self._obs_counts[agent_id]
        counts[topic] = counts.get(topic, 0) + 1

    def on_observation_received(self, topic: str) -> list[FSMOutcome]:
        """Handle observation received event.

        This event is triggered whenever the environment receives a new
        observation. The FSM tracks which agents have now received all
        required observation topics.

        Args:
            topic: Observation topic that has just arrived.

        Returns:
            A list of FSMOutcome objects describing which agents are now
            ready to consume their observations:

            This is useful for debugging and logging purposes.

            - RETURN_OBS:
                The agent has received all required observation topics and
                is now allowed to consume its observation.

            The list may be empty if no agent becomes ready as a result
            of this observation.
        """
        with self._lock.lock_all(mode="write"):
            for agent_id, required in self._reward_required.items():
                if topic in required:
                    self._reward_received[agent_id].add(topic)

            # Async-obs agents: record freshness only (no phase transitions);
            # consumed and cleared by on_obs_requested. A fresh value un-marks
            # "shown", so the topic counts as fresh again on the next poll.
            for agent_id in self._async_obs_ids:
                if topic in self._obs_required[agent_id]:
                    self._record_async_observation(agent_id, topic)

            for agent_id, phase in self._phase.items():
                if agent_id in self._async_obs_ids:
                    continue
                if phase != AgentPhase.WAITING_FOR_OBS:
                    continue
                if topic in self._obs_required[agent_id]:
                    self._obs_received[agent_id].add(topic)

                if (
                    self._obs_received[agent_id] == self._obs_required[agent_id]
                    and self._reward_required[agent_id]
                    == self._reward_received[agent_id]
                ):
                    self._obs_ready_agents[agent_id] = True

            # -------- sync vs async obs --------
            if not self._obs_barrier:
                ready_agents = [
                    agent_id
                    for agent_id, ready in self._obs_ready_agents.items()
                    if ready
                ]
                for agent_id in ready_agents:
                    self._phase[agent_id] = AgentPhase.OBS_AVAILABLE
                    self._obs_ready_agents[agent_id] = False
                return [
                    FSMOutcome(FSMOutcomeType.RETURN_OBS, agent_id=agent_id)
                    for agent_id in ready_agents
                ]

            if self._try_release_obs_barrier():
                return [
                    FSMOutcome(FSMOutcomeType.RETURN_OBS, agent_id=agent_id)
                    for agent_id in self._obs_sync_agent_ids
                ]

            return []

    def on_obs_requested(self, agent_id: str) -> FSMOutcome:
        """Handle an explicit observation request from an agent.

        This event is triggered when an agent requests to consume its
        observation.

        Args:
            agent_id: ID of the requesting agent.

        Returns:
            FSMOutcome describing whether the observation can be returned:

            - RETURN_OBS:
                The observation is available and should be returned to the
                agent.

            - DENY:
                The agent is not yet in a phase where an observation may be
                consumed.

            On RETURN_OBS the outcome carries ``complete`` (whether the full
            obs spec is present) and the fresh topics split into
            ``fresh`` / ``pending``.
        """
        # Async observations track freshness under the agent's lock. A pending
        # synchronous action must finish dispatching before its step completes.
        if agent_id in self._async_obs_ids:
            with self._lock.lock_agent(agent_id, mode="write"):
                if (
                    agent_id not in self._async_action_ids
                    and self._pending_actions[agent_id]
                ):
                    return FSMOutcome(
                        FSMOutcomeType.DENY,
                        agent_id=agent_id,
                        reason="synchronous action pending",
                    )
                obs_received = self._obs_received[agent_id]
                reward_received = self._reward_received[agent_id]
                seen = self._shown[agent_id]
                available = (
                    self._obs_available[agent_id]
                    if agent_id in self._reuse_obs_ids
                    else obs_received
                )
                complete = (
                    available == self._obs_required[agent_id]
                    and self._reward_required[agent_id] == reward_received
                )
                fresh = tuple(sorted(obs_received - seen))
                pending = tuple(sorted(obs_received & seen))
                if complete:
                    # The full package: consume it and reset the baseline so the
                    # next cycle's arrivals start fresh.
                    obs_received.clear()
                    seen.clear()
                else:
                    # Glimpsed in an incomplete poll; remember for pending
                    # until the package completes.
                    seen |= obs_received
                return FSMOutcome(
                    FSMOutcomeType.RETURN_OBS,
                    agent_id=agent_id,
                    complete=complete,
                    fresh=fresh,
                    pending=pending,
                    obs_counts=tuple(
                        sorted(self._obs_counts[agent_id].items())
                    ),
                )

        # An extra _try_release_obs_barrier is needed here in case
        # all agents have no obs requirements.
        if not any(self._obs_required.values()) and self._obs_barrier:
            with self._lock.lock_all(mode="write"):
                self._try_release_obs_barrier()

        with self._lock.lock_agent(agent_id, mode="write"):
            if self._phase[agent_id] != AgentPhase.OBS_AVAILABLE:
                return FSMOutcome(
                    FSMOutcomeType.DENY,
                    agent_id=agent_id,
                    reason="observation not available",
                )

            # Sync agents only reach here with their full spec fresh, so the
            # delivery is always complete and every topic is fresh.
            return FSMOutcome(
                FSMOutcomeType.RETURN_OBS,
                agent_id=agent_id,
                complete=True,
                fresh=tuple(sorted(self._obs_received[agent_id])),
                pending=(),
            )

    def on_obs_consumed(self, agent_id: str) -> FSMOutcome:
        """Handle observation consumed by an agent.

        This event is triggered when an agent has finished processing
        its observation and is ready to start computing its next action.

        Args:
            agent_id: ID of the agent consuming the observation.

        Returns:
            FSMOutcome describing the result of the transition:

            - NO_OP:
                The observation was successfully consumed and the agent
                may start computing its next action.

            - DENY:
                The agent attempted to consume an observation in an
                invalid phase.
        """
        with self._lock.lock_agent(agent_id, mode="write"):
            if self._phase[agent_id] != AgentPhase.OBS_AVAILABLE:
                return FSMOutcome(
                    FSMOutcomeType.DENY,
                    agent_id=agent_id,
                    reason="cannot consume observation",
                )

            self._phase[agent_id] = AgentPhase.COMPUTING_ACTION
            self._obs_received[agent_id].clear()

            return FSMOutcome(FSMOutcomeType.NO_OP)

    def _try_release_obs_barrier(self) -> bool:
        """Try to release the observation barrier if in sync-obs mode.

        Returns:
            True if the barrier was released, False otherwise.
        """
        if all(self._obs_ready_agents[a] for a in self._obs_sync_agent_ids):
            for agent_id in self._obs_sync_agent_ids:
                self._phase[agent_id] = AgentPhase.OBS_AVAILABLE
            self._obs_ready_agents = {
                agent_id: False for agent_id in self._agent_ids
            }
            return True
        return False
