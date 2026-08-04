"""TinyROS wrapper for the actuator logic that executes commands."""

import time

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.actuation.actuator import (
    ActuationCommand,
    ActuatorConfig,
    get_actuator,
)
from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import (
    get_loggers,
    log_value,
)

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None

VALID_CMDS = [
    "set_actuators",  # Set the actuators values
]


class ActuationController(ComponentNode):
    """TinyROS node to execute actuation commands."""

    def __init__(
        self,
        actuator_config: ActuatorConfig,
        network_config: TinyNetworkConfig,
    ) -> None:
        """Initializes the ActuationController node.

        Args:
            actuator_config: The actuator configuration.
            network_config: The network configuration.
        """
        self.set_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuationController __init__"
        summary_logger.info(f"Initializing for node {actuator_config.name}.")
        self.actuator = get_actuator(actuator_config=actuator_config)
        self.actuator.register_callbacks(self)
        self.is_stopping = False
        self.config = actuator_config
        self.episode_number = actuator_config.first_episode_number
        super().__init__(
            name=actuator_config.name,
            network_config=network_config,
            info_topic=self.config.info_topic,
        )

    def stop(self) -> None:
        """Stop the ActuationController."""
        if self.is_stopping:
            return
        assert (
            summary_logger is not None
        ), "summary_logger is None in ActuationController stop"
        summary_logger.info(f"Stopping ActuationController node {self.name}...")
        self.is_stopping = True
        try:
            self.actuator.stop()
            summary_logger.info(
                f"Actuation stopped successfully for node {self.name}."
            )
        except Exception as e:
            summary_logger.error(
                f"Failed to stop actuation for node {self.name}: {e}"
            )
        # stop() is terminal (guarded by is_stopping). Release any
        # hardware resource the actuator holds here so backends like
        # MyActuator don't rely on __del__ to close the CAN channel.
        close = getattr(self.actuator, "close", None)
        if callable(close):
            try:
                close()
            except Exception as e:
                summary_logger.error(
                    f"Failed to close actuator for node {self.name}: {e}"
                )

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle actuation-controller specific commands."""
        assert (
            summary_logger is not None
        ), "summary_logger is None in on_cmd actuation controller"
        t = time.perf_counter()
        summary_logger.debug(
            f"Node '{self.name}' received command: {cmd.command}"
        )

        if self.is_stopping:
            summary_logger.warning(
                f"Node '{self.name}' received command '{cmd.command}' while"
                " stopping. Ignoring."
            )
            return

        if cmd.command == "set_actuators":
            if (
                "values" not in cmd.data
                or "actuation_mode" not in cmd.data
                or "wait" not in cmd.data
            ):
                raise ValueError(
                    "Command 'set_actuators' requires 'values',"
                    " 'actuation_mode', and 'wait' in data. Received data:"
                    f" {cmd.data} in node '{self.name}'"
                )
            value = self._to_actuation_command(cmd.data["values"])
            actuation_mode = cmd.data["actuation_mode"]
            wait = cmd.data["wait"]
            if actuation_mode == self.actuator.config.actuation_mode:
                self.on_actuation_command(value, wait=wait)
            else:
                self.actuator.set_mode(actuation_mode)
                try:
                    self.on_actuation_command(value, wait=wait)
                finally:
                    # Always restore the default mode, even if the command
                    # path raised, so the motor is never left stuck in the
                    # temporary actuation mode.
                    self.actuator.set_mode(self.config.actuation_mode)

            self.ready()
        else:
            raise ValueError(
                f"Received invalid command: {cmd.command}. "
                f"Valid commands are: {BASE_VALID_CMDS + VALID_CMDS}"
            )

        time_elapsed = time.perf_counter() - t
        log_value(
            value=time_elapsed,
            prefix=f"timing/{self.config.name}/on_cmd_s",
            logger_type="summary",
        )

    @staticmethod
    def _to_actuation_command(
        raw: ActuationCommand | np.ndarray | dict,
    ) -> ActuationCommand:
        """Normalize any incoming command representation to ActuationCommand.

        Accepts:
            - dict[int, float]  (already correct)
            - dict[str, float]  (decimal-string-keyed, e.g. from agents)
            - np.ndarray / list (positional -> {0: v0, 1: v1, ...})

        Raises:
            ValueError: if a dict key is not an integer or decimal string.
        """
        if isinstance(raw, dict):
            command: ActuationCommand = {}
            for k, v in raw.items():
                try:
                    motor_id = int(k)
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        "motor id must be an integer or decimal string, "
                        f"got {k!r}"
                    ) from e
                command[motor_id] = float(v)
            return command
        arr = np.asarray(raw).ravel()
        return {i: float(v) for i, v in enumerate(arr)}

    def on_actuation_command(
        self, command: ActuationCommand | np.ndarray | dict, wait: bool = False
    ) -> np.ndarray:
        """Callback to set the actuator command and return feedback.

        Args:
            command: Motor ID -> normalized value in [-1, 1].
                Accepts dict (int or str keys) or numpy array.
            wait: Whether to wait for the actuator to reach the commanded state
            before returning.

        Returns:
            np.ndarray: The current feedback of the actuators after applying the
            command.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in on_actuation_command"
        command = self._to_actuation_command(command)
        episodic_logger.debug(f"Actuation command received: {command}.")
        if self.is_stopping:
            episodic_logger.warning(
                f"Node '{self.name}' received actuation command while stopping."
                " Ignoring."
            )
            return np.zeros(len(command))
        episodic_logger.debug(f"Received actuation command: {command}.")
        start_command = time.perf_counter()
        success = False
        n_attempts = 0
        while not success and n_attempts < self.actuator.config.max_attempts:
            try:
                # Apply the command and get feedback
                self.actuator.apply(command, wait=wait)
                success = True
                episodic_logger.debug(f"Set actuation to {command}.")
            except Exception as e:
                episodic_logger.warning(f"Failed to set actuation: {e}.")
                n_attempts += 1
        if not success:
            episodic_logger.error(
                "Too many attempts to set actuation... Skipping."
            )
            self.fatal(
                "Failed to apply actuation command after multiple attempts."
            )

        feedback = self.actuator.get_feedback()
        episodic_logger.debug(
            f"Set actuation {command} with feedback {feedback}"
        )
        time_elapsed = time.perf_counter() - start_command
        log_value(
            value=time_elapsed,
            prefix=f"timing/{self.config.name}/on_actuation_command_s",
            logger_type="episodic",
        )
        log_value(
            value=(
                np.array(list(command.values()))
                if isinstance(command, dict)
                else command
            ),
            prefix=f"{self.config.name}/command_{self.actuator.mode}",
            logger_type="episodic",
        )
        return feedback

    def set_loggers(
        self,
    ) -> None:
        """Set the loggers for the ActuationController and its actuator."""
        global summary_logger, episodic_logger  # noqa: PLW0603
        _summary_logger, _episodic_logger = get_loggers()
        if _summary_logger is not None and _episodic_logger is not None:
            summary_logger = _summary_logger
            episodic_logger = _episodic_logger
        else:
            summary_logger = gg.get_logger(
                "flowgames.actuation.controller",
                scope="flowgames.actuation.controller",
                with_metrics=True,
            )
            episodic_logger = summary_logger

        # Also set loggers on the internal actuator if it exists
        if hasattr(self, "actuator"):
            self.actuator.set_loggers()
