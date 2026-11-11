"""Filter bank publisher node.

This node consumes a single input stream, applies a stateful filter function,
and publishes the filtered output.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.logging import get_loggers, log_value
from flowgames.transport import wait_for_delivery
from flowgames.utils import POLLING_TIME_S

FilterFn = Callable[[Any], Any]
FilterFnFactory = Callable[[], FilterFn]

VALID_CMDS = [
    "reset_filter_bank",  # Recreate the internal stateful filter instance.
]

BOOTSTRAP_DELIVERY_TIMEOUT_S = 2.0


class FilterBankPublisher(ComponentNode):
    """TinyROS node applying a stateful filter bank to incoming values."""

    def __init__(
        self,
        *,
        name: str,
        network_config: TinyNetworkConfig,
        config: dict[str, Any],
        filter_fn_factory: FilterFnFactory,
        publish_on_input: bool = False,
    ) -> None:
        """Initialize the filter bank publisher.

        Args:
            name: Node name.
            network_config: TinyROS network config.
            config: Node config dict.
            filter_fn_factory: Factory creating a new stateful callable filter.
            publish_on_input:
                If True, publish a filtered value immediately for each incoming
                sample in ``on_input``.
        """
        self.name = name
        self.config = config
        self.set_loggers()

        self.info_topic = config["info_topic"]
        self.output_topic = config["output_topic"]
        self.should_publish = bool(config.get("publish", True))
        self.should_log = bool(config.get("log", True))
        self.timer_mode = float(config.get("sampling_hz", 0.0)) > 0.0
        self.episode_number = int(config["first_episode_number"])
        self.is_stopping = False

        self._filter_fn_factory = filter_fn_factory
        self._filter_fn = self._new_filter_fn()
        # Input callbacks can arrive while the base node is connecting.
        self._publish_on_input = False

        self._latest_filtered: Any | None = None
        self._has_filtered = False
        self._warmup_remaining = 0
        self._lock = threading.Lock()
        self._last_publish_time: float | None = None

        super().__init__(
            name=name,
            network_config=network_config,
            info_topic=self.info_topic,
        )
        self._publish_on_input = bool(publish_on_input)

    def _new_filter_fn(self) -> FilterFn:
        """Create a new stateful filter callable from the configured factory."""
        fn = self._filter_fn_factory()
        if not callable(fn):
            raise ValueError(
                "filter_fn_factory must return a callable filter instance."
            )
        return fn

    def reset_filter_bank(self, *, warmup_samples: object = 0) -> None:
        """Recreate the filter and count warmup_samples fresh inputs."""
        if (
            isinstance(warmup_samples, (np.ndarray, np.generic))
            and warmup_samples.ndim == 0
        ):
            warmup_samples = warmup_samples.item()
        if (
            isinstance(warmup_samples, bool)
            or not isinstance(warmup_samples, int)
            or warmup_samples < 0
        ):
            raise ValueError("warmup_samples must be a nonnegative integer")
        with self._lock:
            self._filter_fn = self._new_filter_fn()
            self._latest_filtered = None
            self._has_filtered = False
            self._warmup_remaining = warmup_samples
            self._last_publish_time = None
        self._summary_logger.info(
            f"Filter bank state reset for node '{self.name}'."
        )

    def _init_filter_state(self) -> Any:
        """Initialize filter state by calling filter_fn(None).

        Returns the filtered value from filter_fn(None).
        Thread-safe and updates internal state.
        """
        with self._lock:
            filtered = self._filter_fn(None)
            self._latest_filtered = filtered
            self._has_filtered = True
        return filtered

    def bootstrap_output(self) -> None:
        """Initialize and publish first episode output via ``filter_fn(None)``.

        For event-based mode: Retries rejection only within a bounded total
        delivery budget. A disconnected or stalled environment is reported
        through Goggles and cannot hold the lifecycle callback forever.

        For timer-based mode: Only performs initialization, publishing is
        handled externally.
        """
        filtered = self._init_filter_state()

        self._summary_logger.debug(
            f"Bootstrapped filter output for node '{self.name}' at episode"
            " start."
        )

        if self.should_log and filtered is not None:
            log_value(
                value=filtered,
                prefix=f"{self.name}/output",
                logger_type="episodic",
            )

        if self.should_publish and not self.timer_mode:
            # Retry explicit rejection within one bounded episode-start budget.
            last_log_time = time.perf_counter()
            start_time = time.perf_counter()
            deadline = start_time + BOOTSTRAP_DELIVERY_TIMEOUT_S

            while not self.is_stopping:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    self._summary_logger.warning(
                        f"Bootstrap delivery timed out for '{self.name}' "
                        f"after {BOOTSTRAP_DELIVERY_TIMEOUT_S:.2f}s."
                    )
                    return
                futures = self.publish(self.output_topic, filtered)
                delivery = wait_for_delivery(
                    futures,
                    timeout_s=remaining,
                    logger=self._summary_logger,
                    context=f"{self.name} bootstrap output",
                )
                accepted = (
                    delivery.failed == 0
                    and delivery.timed_out == 0
                    and all(
                        result in (None, True) for result in delivery.results
                    )
                )

                now = time.perf_counter()
                elapsed = now - start_time
                if accepted:
                    self._summary_logger.info(
                        "Bootstrap value published successfully for"
                        f" '{self.name}' after {elapsed:.2f}s."
                    )
                    return
                if delivery.failed > 0 or delivery.timed_out > 0:
                    return
                if now - last_log_time >= 1.0:
                    self._summary_logger.info(
                        "Trying to publish bootstrap value for "
                        f"'{self.name}' (elapsed {elapsed:.2f}s)."
                    )
                    last_log_time = now
                time.sleep(min(POLLING_TIME_S, max(0.0, deadline - now)))

    def on_input(self, value: Any) -> None:
        """Filter and store the latest value from input topic.

        Filtering happens on each incoming sample to preserve stateful-filter
        semantics even when publish rate is lower than input rate.
        """
        warmup_complete = False
        with self._lock:
            filtered = self._filter_fn(value)
            self._latest_filtered = filtered
            self._has_filtered = True
            if value is not None and self._warmup_remaining:
                self._warmup_remaining -= 1
                warmup_complete = self._warmup_remaining == 0

        if self.should_log:
            if value is not None:
                log_value(
                    value=value,
                    prefix=f"{self.name}/input",
                    logger_type="episodic",
                )
            if not self.timer_mode and filtered is not None:
                log_value(
                    value=filtered,
                    prefix=f"{self.name}/output",
                    logger_type="episodic",
                )

        if self._publish_on_input:
            self.publish_output()
        if warmup_complete:
            self.ready()

    def get_filtered_output(self) -> tuple[bool, Any | None]:
        """Return latest filtered output, if available."""
        with self._lock:
            if not self._has_filtered:
                return False, None
            latest = self._latest_filtered

        return True, latest

    def publish_output(self) -> bool:
        """Publish latest filtered value to output topic.

        Returns:
            True if a value was published, False otherwise.
        """
        has_value, value = self.get_filtered_output()
        if not has_value:
            return False

        now = time.perf_counter()

        # Log time between publishes using log_value
        if self._last_publish_time is not None:
            time_delta = now - self._last_publish_time
            metric_name = self.output_topic.strip("/").replace("/", "_")
            log_value(
                value=time_delta,
                prefix=f"timing/{self.name}/dt_pub_{metric_name}_s",
                logger_type="episodic",
            )

        self._last_publish_time = now

        if self.should_log and self.timer_mode and value is not None:
            log_value(
                value=value,
                prefix=f"{self.name}/output",
                logger_type="episodic",
            )

        if self.should_publish:
            self.publish(self.output_topic, value)

        return True

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle filter-bank specific commands."""
        if cmd.command == "reset_filter_bank":
            warmup_samples = cmd.data.get("warmup_samples", 0)
            self.reset_filter_bank(warmup_samples=warmup_samples)
            if warmup_samples == 0:
                self.ready()
            return

        raise ValueError(
            f"Received invalid command: {cmd.command}. "
            f"Valid commands are: {BASE_VALID_CMDS + VALID_CMDS}"
        )

    def on_cmd(self, cmd_dict: dict) -> None:
        """Handle lifecycle commands and bootstrap output on episode start."""
        cmd = FlowGamesCmd.from_dict(cmd_dict)
        super().on_cmd(cmd_dict)
        if cmd.command == "start_episode":
            self.bootstrap_output()

    def stop(self) -> None:
        """Stop the node."""
        self.is_stopping = True

    def set_loggers(self) -> None:
        """Set the loggers for this node."""
        summary, episodic = get_loggers()
        if summary is not None and episodic is not None:
            self._summary_logger = summary
            self._episodic_logger = episodic
        else:
            self._summary_logger = gg.get_logger(
                "flowgames.aux_nodes.filter_bank.publisher",
                scope="flowgames.aux_nodes.filter_bank.publisher",
                with_metrics=True,
            )
            self._episodic_logger = self._summary_logger
