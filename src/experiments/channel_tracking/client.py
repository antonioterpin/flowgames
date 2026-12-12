"""Exchange indexed observations and commands with the environment."""

import time
from typing import Any

from flowgames.environment.types import FlowGamesAction
from flowgames.utils import flag_to_bool

from .components import OBSERVATIONS


class ChannelTrackingClient:
    """Exchange indexed image observations and actions with the environment."""

    def __init__(self, client: Any, agent_id: str) -> None:
        """Bind the environment client and agent identifier."""
        self.client, self.agent_id = client, agent_id

    def observation(self, step: int) -> dict[str, Any]:
        """Wait for a complete, correctly sequenced environment observation."""
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            feedback = self.client.get_obs(self.agent_id).result(timeout=30)
            if flag_to_bool(feedback.get("run_done", False)):
                raise RuntimeError(
                    "Environment stopped before the channel_tracking horizon"
                )
            if flag_to_bool(feedback.get("ready", False)):
                obs = {
                    name: feedback["observation"][topic]
                    for name, topic in OBSERVATIONS.items()
                }
                if int(obs["step"]) != step:
                    raise RuntimeError(
                        f"Expected pair {step}, received {obs['step']}"
                    )
                return obs
            time.sleep(0.005)
        raise TimeoutError(
            f"Timed out waiting for channel_tracking pair {step}"
        )

    def act(self, actions: dict[str, Any]) -> None:
        """Submit a FlowGamesAction and require environment acceptance."""
        action = FlowGamesAction(agent_id=self.agent_id, actions=actions)
        if not self.client.perform_action(action.to_dict()).result(timeout=30):
            raise RuntimeError("Environment rejected channel_tracking action")
