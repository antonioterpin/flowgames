"""Adapt replay's direct RPC transport to the shared episode runner."""

from __future__ import annotations

import time
from typing import Any

from flowgames.environment.types import FlowGamesAction
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.utils import POLLING_TIME_S, flag_to_bool


class ReplayEnvironment:
    """Replay without requiring a Gym action space or observation schema."""

    def __init__(self, client: Any, agent_id: str) -> None:
        """Use the supplied RPC client for this agent."""
        self.client = client
        self.agent_id = agent_id
        self._run_done = False
        self._pending: dict[str, Any] | None = None

    def _poll(self, *, resetting: bool) -> dict[str, Any]:
        while True:
            feedback = self.client.get_obs(self.agent_id).result()
            if feedback is None:
                raise RuntimeError(
                    f"Agent '{self.agent_id}' received None feedback"
                )
            self._run_done = flag_to_bool(feedback.get("run_done", False))
            if self._run_done:
                if resetting:
                    raise FlowGamesRunDoneError("Replay run completed.")
                return feedback
            if not resetting and flag_to_bool(
                feedback.get("episode_done", False)
            ):
                return feedback
            if flag_to_bool(feedback.get("ready", False)):
                return feedback
            time.sleep(POLLING_TIME_S)

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Wait for the first ready observation of the next episode."""
        if self._run_done:
            raise FlowGamesRunDoneError("Replay run completed.")
        if self._pending is not None:
            feedback, self._pending = self._pending, None
        else:
            feedback = self._poll(resetting=True)
        return feedback.get("observation") or {}, {}

    def step(
        self, actions: dict[str, Any] | None
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Send an action, or idle, then wait for feedback or termination."""
        if actions is None:
            time.sleep(POLLING_TIME_S)
        else:
            action = FlowGamesAction(agent_id=self.agent_id, actions=actions)
            self.client.perform_action(action.to_dict()).result()
        feedback = self._poll(resetting=False)
        done = self._run_done or flag_to_bool(
            feedback.get("episode_done", False)
        )
        if (
            done
            and not self._run_done
            and flag_to_bool(feedback.get("ready", False))
        ):
            self._pending = feedback
        return feedback.get("observation") or {}, 0.0, done, False, {}

    def finish_run(self) -> None:
        """Request shutdown when an explicit playback budget is exhausted."""
        if not self._run_done:
            self.client.finish_run().result()
            while not self._run_done:
                self._poll(resetting=False)

    def close(self) -> None:
        """Release this agent's connection without stopping other agents."""
        self.client.close()
