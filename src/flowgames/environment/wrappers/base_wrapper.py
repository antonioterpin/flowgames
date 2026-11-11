"""Library-agnostic FlowGames base wrapper with core RPC and logic."""

import functools
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
import portal
from portal.client import Future

from flowgames.environment.types import (
    FlowGamesAction,
    FlowGamesCmd,
    FlowGamesFeedback,
)
from flowgames.environment.wrappers.utils import input_checks_env, require_array
from flowgames.types import ActionValue, ObservationValue


class FlowGamesRunDoneError(Exception):
    """The environment reported the run over while an obs was awaited.

    Raised from a reset-time poll when the run's episode budget is
    exhausted: there is no next episode, so no complete observation will
    ever arrive. An RL driver that overruns the budget (e.g. a rollout
    buffer larger than the remaining steps) catches this to stop
    collecting and keep what it has learned.
    """


class FlowGamesWrapperBase(ABC):
    """Base FlowGames wrapper with core RPC and logic.

    Does not inherit from gym/gymnasium. Subclasses must inherit from
    gym.Env or gymnasium.Env and implement _create_action_space() and
    _create_observation_space() to use the appropriate spaces library.
    """

    def __init__(
        self,
        *,
        agent_id: str,
        rpc_host: str,
        rpc_port: int,
        action_descriptions: dict[str, dict[str, Any]],
        obs_shapes: dict[str, tuple[int, ...]],
        obs_polling_freq: float,
        observation_transform: Callable[[dict, int, dict], dict] | None = None,
        action_timeout: float = 5.0,
        obs_timeout: float = 5.0,
        close_timeout: float = 5.0,
        repeat_terminal_reward: bool = True,
    ) -> None:
        """Initialize the base environment.

        Args:
            agent_id: The ID of the agent.
            rpc_host: The RPC host address.
            rpc_port: The RPC port number.
            action_descriptions: A dictionary mapping action topics to their
            descriptions.
            obs_shapes: A dictionary mapping observation topics to their
            shapes.
            obs_polling_freq: Frequency (in Hz) to poll for new observations.
            observation_transform: Optional transform of sensor observations,
                completed episode steps, and the previous accepted raw action.
            action_timeout: Timeout (in seconds) for sending actions.
            obs_timeout: Timeout (in seconds) for receiving observations.
            close_timeout: Timeout (in seconds) for closing the RPC connection.
            repeat_terminal_reward: Repeat the last reward on a terminal
                notification, or return zero when no new sample was delivered.
        """
        # checks input arguments
        input_checks_env(
            agent_id=agent_id,
            rpc_host=rpc_host,
            rpc_port=rpc_port,
            action_descriptions=action_descriptions,
            obs_shapes=obs_shapes,
            obs_polling_freq=obs_polling_freq,
            action_timeout=action_timeout,
            obs_timeout=obs_timeout,
            close_timeout=close_timeout,
        )

        if not isinstance(repeat_terminal_reward, bool):
            raise ValueError("repeat_terminal_reward must be a bool")
        self._repeat_terminal_reward = repeat_terminal_reward

        # RPC connection parameters
        self.agent_id = agent_id
        self.rpc_host = rpc_host
        self.rpc_port = rpc_port

        # Connect RPC client to the environment's portal.Server
        self._client = portal.Client(
            f"{self.rpc_host}:{self.rpc_port}", name=f"agent-{self.agent_id}"
        )

        # Try to connect to the server
        if not self._client.connect(timeout=10.0):
            raise RuntimeError(
                "FlowGames RPC call failed. Verify that the environment "
                "process is running "
                "and reachable. "
                f"(agent_id={self.agent_id}, host={self.rpc_host}, "
                f"port={self.rpc_port}). "
            )

        # Define the two RPC methods
        self._perform_action = self._client.perform_action
        self._get_obs = functools.partial(self._client.get_obs, self.agent_id)

        # Observation shapes
        self._obs_shapes = obs_shapes
        self._observation_transform = observation_transform
        self._observation_step = 0
        self._previous_action: dict[str, Any] = {}

        # Timeouts
        self.action_timeout = action_timeout
        self.obs_timeout = obs_timeout
        self.close_timeout = close_timeout

        # State tracking for final step when episode/run ends
        self._last_observation: dict[str, ObservationValue] | None = None
        self._last_reward: float | None = None
        self._last_info: dict[str, Any] = {}
        self._run_done = False

        # Create spaces (subclass-specific)
        self.action_space, self._action_encoders = self._create_action_space(
            action_descriptions
        )
        self.observation_space = self._create_observation_space()

        # Validate action space
        if not self.action_space.contains(self.action_space.sample()):
            raise RuntimeError(
                "action_space.sample() produced a value outside action_space; "
                "check the action space configuration."
            )

        # Polling frequency
        self.obs_polling_freq = obs_polling_freq

    @abstractmethod
    def _create_action_space(
        self, action_descs: dict[str, dict[str, Any]]
    ) -> tuple[Any, dict[str, Callable[[Any], dict[str, ActionValue]]]]:
        """Create the action space and encoders.

        Must be implemented by subclasses to use either gym.spaces or
        gymnasium.spaces.

        Returns:
            Tuple of (action_space, action_encoders_dict)
        """
        pass

    @abstractmethod
    def _create_observation_space(self) -> Any:
        """Create the observation space.

        Must be implemented by subclasses to use either gym.spaces or
        gymnasium.spaces.
        """
        pass

    def _define_action_space_and_encoder(
        self, desc: dict[str, Any], space_module: Any
    ) -> tuple[Any, Callable[[Any], dict[str, ActionValue]]]:
        """Define action space and encoder for a single action topic.

        Args:
            desc: The action description dictionary.
            space_module: Either gym.spaces or gymnasium.spaces module.

        Returns:
            A tuple containing the action space and encoder function.
        """
        if desc["type"] == "continuous":
            space = space_module.Box(
                low=-1, high=1, shape=(desc["size"],), dtype=np.float32
            )

            def encode_continuous(action: Any) -> dict[str, ActionValue]:
                return {desc["topic"]: action}

            encode = encode_continuous

        elif desc["type"] == "discrete":
            # Quantized continuous actions in [-1, 1]
            values = np.linspace(
                -1.0,
                1.0,
                2 * desc["n_actions"] + 1,
                dtype=np.float32,
            )

            space = space_module.MultiDiscrete(
                np.full(desc["size"], len(values), dtype=np.int64)
            )

            def encode_discrete(action: Any) -> dict[str, ActionValue]:
                idx = require_array(action).astype(np.int64)
                return {desc["topic"]: values[idx]}

            encode = encode_discrete

        elif desc["type"] == "moe":
            space = space_module.Discrete(desc["n_agents"] + 1)

            def encode_moe(action: Any) -> dict[str, ActionValue]:
                return {desc["topic"]: int(action)}

            encode = encode_moe

        else:
            raise ValueError("Unknown action type")

        if "action_keys" in desc:
            encode_values = encode

            def encode_keyed(action: Any) -> dict[str, ActionValue]:
                values = encode_values(action)[desc["topic"]]
                return {
                    desc["topic"]: {
                        key: float(value)
                        for key, value in zip(
                            desc["action_keys"],
                            require_array(values),
                            strict=True,
                        )
                    }
                }

            encode = encode_keyed

        return space, encode

    def _process_observation(
        self, new_observation: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate and process observation from the environment.

        Args:
            new_observation: Raw observation dict from RPC.

        Returns:
            Processed observation dict.
        """
        if new_observation is None:
            raise RuntimeError("Received None observation from environment.")

        if self._observation_transform is not None:
            new_observation = self._observation_transform(
                new_observation, self._observation_step, self._previous_action
            )

        # Check observation contains all required topics
        for topic, shape in self._obs_shapes.items():
            if topic not in new_observation:
                raise RuntimeError(
                    f"Missing observation topic '{topic}' from environment."
                )

            if not isinstance(
                new_observation[topic], (float, int, np.number, np.ndarray)
            ):
                raise RuntimeError(
                    f"Obs '{topic}' has invalid type "
                    f"{type(new_observation[topic])}"
                )

            if isinstance(new_observation[topic], (float, int, np.number)):
                if shape not in [(), (1,)]:
                    raise RuntimeError(
                        f"Obs '{topic}' is scalar but expected shape {shape}"
                    )
                if shape == (1,):
                    new_observation[topic] = np.array(
                        [new_observation[topic]], dtype=np.float32
                    )
                continue

            v = require_array(new_observation[topic])
            if v.shape == () and shape == (1,):
                new_observation[topic] = v.reshape((1,))
                continue
            if v.shape != shape:
                raise RuntimeError(
                    f"Obs '{topic}' shape {v.shape} != expected {shape}"
                )

        return new_observation

    def _perform_step(
        self, raw_action: dict[str, Any]
    ) -> tuple[dict[str, ObservationValue], float, bool]:
        """Perform action and retrieve observation (Core step logic.).

        Args:
            raw_action: The action from the agent.

        Returns:
            Tuple of (observation, reward, done).
        """
        # Check action is valid
        if not self.action_space.contains(raw_action):
            raise ValueError(
                f"Action {raw_action} is invalid for action_space "
                f"{self.action_space}"
            )

        # Encode per-topic actions
        action_dict: dict[str, ActionValue] = {}
        for topic, value in raw_action.items():
            encoded = self._action_encoders[topic](value)
            action_dict.update(encoded)

        action = FlowGamesAction(agent_id=self.agent_id, actions=action_dict)

        # Send action to environment
        accepted = self._rpc_result(
            self._perform_action(action.to_dict()),
            timeout=self.action_timeout,
        )

        if accepted:
            env_obs = self.poll_observations(only_wait_for_ready=False)
        else:
            # A lifecycle transition can reject an action and end the episode.
            env_obs = FlowGamesFeedback.from_dict(
                self._rpc_result(self._get_obs(), timeout=self.obs_timeout)
            )
            self._run_done = self._run_done or bool(env_obs.run_done)
            if not (env_obs.episode_done or env_obs.run_done):
                raise RuntimeError(
                    f"Action rejected by the environment "
                    f"(agent_id={self.agent_id})."
                )

        # Check if episode/run is ending (done flags set with ready=False means
        # obs/reward are None)
        done = bool(env_obs.episode_done) or bool(env_obs.run_done)

        if done:
            # A terminal notification carries no new measurement.
            assert (
                self._last_observation is not None
                and self._last_reward is not None
            ), "Episode ended but no prior observation/reward available"
            reward = self._last_reward if self._repeat_terminal_reward else 0.0
            return self._last_observation, reward, done

        # Normal case: ready=True with valid obs/reward
        if env_obs.observation is None or env_obs.reward is None:
            raise RuntimeError(
                "Received None observation or reward from environment after "
                "action."
            )

        self._last_info = {
            key: value
            for key, value in {
                "episode_started_s": env_obs.episode_started_s,
                "episode_elapsed_s": env_obs.episode_elapsed_s,
            }.items()
            if value is not None
        }
        if self._observation_transform is not None:
            self._observation_step += 1
            self._previous_action = deepcopy(raw_action)
        new_observation = self._process_observation(env_obs.observation)
        new_reward = env_obs.reward

        # Update last observation and reward for next episode-end case
        self._last_observation = new_observation
        self._last_reward = new_reward

        return new_observation, new_reward, done

    def _perform_reset(
        self, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, ObservationValue], dict[str, Any]]:
        """Perform reset and retrieve initial observation (Core reset logic.).

        Returns:
            Initial observation dict.
        """
        if options is not None and "reset_steps" in options:
            steps = [
                [
                    (
                        node,
                        cmd.to_dict() if isinstance(cmd, FlowGamesCmd) else cmd,
                    )
                    for node, cmd in step
                ]
                for step in options["reset_steps"]
            ]
            self._rpc_result(
                self._client.prepare_episode(self.agent_id, steps),
                timeout=self.action_timeout,
            )
        # Wait for reset completion and the first episode observation.
        env_obs = self.poll_observations(only_wait_for_ready=True)
        assert (
            env_obs.observation is not None
        ), "Received None observation from environment on reset."

        self._observation_step = 0
        self._previous_action = {}

        self._last_info = {
            key: value
            for key, value in {
                "episode_started_s": env_obs.episode_started_s,
                "episode_elapsed_s": env_obs.episode_elapsed_s,
            }.items()
            if value is not None
        }
        new_observation = self._process_observation(env_obs.observation)
        self._last_observation = new_observation
        self._last_reward = env_obs.reward

        return new_observation, {
            "reward": env_obs.reward,
            "episode_started_s": env_obs.episode_started_s,
            "episode_elapsed_s": env_obs.episode_elapsed_s,
        }

    def finish_run(self) -> None:
        """End the whole experiment run and acknowledge its shutdown.

        A finite search can finish before the configured episode budget is
        exhausted. Multi-agent experiments should call this
        when the coordinated run is complete.
        """
        if self._run_done:
            return
        self._rpc_result(self._client.finish_run(), timeout=self.action_timeout)
        while not self.poll_observations(only_wait_for_ready=False).run_done:
            pass

    def close(self) -> None:
        """Close the RPC client connection."""
        self._client.close(timeout=self.close_timeout)

    def poll_observations(
        self, only_wait_for_ready: bool = False
    ) -> FlowGamesFeedback:
        """Poll observations at the specified frequency.

        The wrapper requires the full obs spec, but an async-obs agent can
        be handed a partial delivery (``ready`` with ``complete`` False) --
        routinely in the first polls after an episode transition, before
        every publisher has produced a sample. Only a complete delivery
        exits the loop; for sync agents ``complete`` equals ``ready``.

        A blocked poll (``ready`` False -- the environment is resetting,
        settling, or in an episode transition) waits indefinitely: the
        settle alone can legitimately last minutes. Once the environment
        starts delivering, consecutive *partial* deliveries are bounded
        by the observation timeout -- the publishers are live at that
        point, so a spec that stays incomplete means a topic is missing,
        not late.

        Args:
            only_wait_for_ready: If True, exit only on a complete
                delivery (for reset). If False, also exit on
                episode_done/run_done (for step).

        Returns:
            A FlowGamesFeedback object.

        Raises:
            FlowGamesRunDoneError: If the run ends while a reset-time poll is
                waiting: no further episode will ever deliver.
            RuntimeError: If the environment keeps delivering partial
                observations for longer than the observation timeout.
        """
        partial_deadline: float | None = None
        delivered_topics: list[str] = []
        while True:
            obs = self._rpc_result(self._get_obs(), timeout=self.obs_timeout)
            observation = FlowGamesFeedback.from_dict(obs)
            self._run_done = self._run_done or bool(observation.run_done)

            complete = bool(observation.ready) and bool(observation.complete)
            if only_wait_for_ready:
                if complete:
                    return observation
                if bool(observation.run_done):
                    raise FlowGamesRunDoneError(
                        f"Run over while awaiting a reset observation "
                        f"(agent_id={self.agent_id})."
                    )
            elif (
                complete
                or bool(observation.episode_done)
                or bool(observation.run_done)
            ):
                return observation

            if bool(observation.ready):
                delivered_topics = sorted(observation.observation or {})
                if partial_deadline is None:
                    partial_deadline = time.monotonic() + self.obs_timeout
                elif time.monotonic() > partial_deadline:
                    raise RuntimeError(
                        f"Only partial observations for "
                        f"{self.obs_timeout}s "
                        f"(agent_id={self.agent_id}, "
                        f"need={sorted(self._obs_shapes)}, "
                        f"last delivery={delivered_topics})."
                    )
            else:
                partial_deadline = None
            time.sleep(1.0 / self.obs_polling_freq)

    def _rpc_result(self, future: Future, *, timeout: float) -> Any:
        """Extract the result from a Portal Future.

        Raises:
            RuntimeError: If the RPC fails.
        """
        try:
            return future.result(timeout=timeout)  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "FlowGames RPC call failed. Verify that the environment "
                "process is running "
                "and reachable. "
                f"(agent_id={self.agent_id}, host={self.rpc_host}, "
                f"port={self.rpc_port}). "
                f"Original error: {type(e).__name__}: {e}"
            ) from e
