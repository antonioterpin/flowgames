"""Lock manager for FlowGames finite state machine."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import Literal

import fasteners

LockMode = Literal["read", "write"]
LockStrategies = Literal["global", "per_agent"]

LOCK_STRATEGY: LockStrategies = "per_agent"


class FlowGamesLockManager:
    """Lock manager for FlowGames finite state machine."""

    def __init__(
        self,
        agent_ids: tuple[str, ...],
        *,
        strategy: LockStrategies = LOCK_STRATEGY,
    ) -> None:
        """Initialize the lock manager.

        Args:
            agent_ids: the IDs of the agents to manage locks for.
            strategy: Locking strategy, either "global" for a global lock or
                "per_agent" for per-agent read-write locks.
        """
        if strategy not in ("global", "per_agent"):
            raise ValueError(f"Invalid lock strategy: {strategy}")
        self._agent_ids = agent_ids
        self._global = (
            fasteners.ReaderWriterLock() if strategy == "global" else None
        )
        self._locks = (
            {aid: fasteners.ReaderWriterLock() for aid in self._agent_ids}
            if strategy == "per_agent"
            else None
        )

    def _get_lock(self, agent_id: str) -> fasteners.ReaderWriterLock:
        """Get the right lock for the given agent ID.

        Args:
            agent_id: The agent ID to get the lock for.

        Returns:
            The read-write lock for the given agent ID.
        """
        if agent_id not in self._agent_ids:
            raise ValueError(f"Unknown agent ID: {agent_id}")
        if self._global is not None:
            return self._global
        return self._locks[agent_id]  # type: ignore[index]

    @contextmanager
    def lock_agent(self, agent_id: str, mode: LockMode) -> Iterator[None]:
        """Context manager to lock a single agent.

        Args:
            agent_id: The agent ID to lock.
            mode: Lock mode, either "read" or "write".

        Yields:
            None
        """
        rw = self._get_lock(agent_id)
        cm = rw.read_lock() if mode == "read" else rw.write_lock()
        with cm:
            yield

    @contextmanager
    def lock_agents(
        self, agent_ids: tuple[str, ...], mode: LockMode
    ) -> Iterator[None]:
        """Context manager to lock multiple agents.

        Args:
            agent_ids: The agent IDs to lock.
            mode: Lock mode, either "read" or "write".

        Yields:
            None
        """
        if self._global is not None:
            with (
                self._global.read_lock()
                if mode == "read"
                else self._global.write_lock()
            ):
                yield
            return
        with ExitStack() as stack:
            for agent_id in self._agent_ids:
                if agent_id not in agent_ids:
                    continue
                rw = self._get_lock(agent_id)
                stack.enter_context(
                    rw.read_lock() if mode == "read" else rw.write_lock()
                )
            yield

    def lock_all(self, mode: LockMode) -> AbstractContextManager[None]:
        """Context manager to lock all agents.

        Args:
            mode: Lock mode, either "read" or "write".

        Returns:
            A context manager that locks all agents. The context manager yields
            None.
        """
        return self.lock_agents(self._agent_ids, mode)
