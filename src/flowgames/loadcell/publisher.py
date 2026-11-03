"""A TinyNode that publishes the load cell's lift and drag."""

import threading
import time

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.component import VALID_CMDS as BASE_VALID_CMDS
from flowgames.component import ComponentNode
from flowgames.environment.types import FlowGamesCmd
from flowgames.loadcell.factory import get_load_cell
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.raw_log import RawLogWriter
from flowgames.logging import get_loggers

VALID_CMDS = [
    "tare",  # Zero both channels on their present load
]


class LoadCellPublisher(ComponentNode):
    """Publish the latest valid, filtered lift and drag.

    Incoming readings are logged before filtering when ``raw_log_path`` is
    set, including NaNs. Only finite force pairs enter the filter; the last
    filtered value is held between updates. Health checks detect device
    faults, missing readings and raw-log write failures. Tare completes
    before the next episode can start.
    """

    _summary_logger: gg.GogglesLogger
    _episodic_logger: gg.GogglesLogger

    def __init__(
        self,
        load_cell_config: LoadCellConfig,
        network_config: TinyNetworkConfig,
        topic: str | None = None,
    ) -> None:
        """Starts the node and opens the load cell.

        Args:
            load_cell_config: The load cell's configuration.
            network_config: The network configuration.
            topic: Where the node publishes ``[lift, drag]``, or None when
                it only logs.

        Raises:
            Exception: Whatever stops the load cell from opening (an
                operator tool holding the bus, a silent node), after the
                node has signalled ``fatal`` with it and ``terminated``.
        """
        self.config = load_cell_config
        self.topic = topic
        self.is_stopping = False
        self.episode_number = load_cell_config.first_episode_number

        # Shared with the driver's read thread; guarded by (and notified
        # through) ``_state``.
        self._state = threading.Condition()
        self._forces: np.ndarray | None = None
        self._good_readings = 0
        self._last_good = time.perf_counter()
        self._taring = False
        # Written on the driver's read thread; a failed write is kept for
        # the next health check.
        self._raw_log: RawLogWriter | None = None
        self._raw_log_error: OSError | None = None
        self.filter = gg.filters.create_concat_filter(
            load_cell_config.filter_configs
        )

        self.set_loggers()
        super().__init__(
            name=load_cell_config.name,
            network_config=network_config,
            info_topic=load_cell_config.info_topic,
        )
        try:
            # Open first because the driver can emit readings during startup.
            if load_cell_config.raw_log_path is not None:
                self._raw_log = RawLogWriter(load_cell_config.raw_log_path)
            self.load_cell = get_load_cell(
                load_cell_config, on_reading=self._on_reading
            )
        except Exception as exc:
            self._close_raw_log()
            # The launcher gets no node to signal on, so say why here: the
            # run ends at once instead of at the environment's timeout.
            self.fatal(f"Load cell could not start: {exc}")
            self.terminated()
            raise

    # ------------------------------------------------------------------ #
    # Readings
    # ------------------------------------------------------------------ #
    def _on_reading(self, reading: np.ndarray) -> None:
        """Filters a good reading into the latest value; skips a NaN one.

        Every reading, NaN included, first goes to the raw log, if any.
        Called on the driver's read thread.
        """
        if self._raw_log is not None:
            self._log_raw(reading)
        if not np.isfinite(reading).all():
            return
        with self._state:
            self._forces = np.asarray(self.filter(reading), dtype=float)
            self._good_readings += 1
            self._last_good = time.perf_counter()
            self._state.notify_all()

    def _log_raw(self, reading: np.ndarray) -> None:
        """Log a reading with its monotonic arrival time.

        Retain write failures for the next health check, which ends the run.
        """
        raw_log = self._raw_log
        if raw_log is None or self._raw_log_error is not None:
            return
        try:
            raw_log.write(time.monotonic(), reading)
        except OSError as exc:
            with self._state:
                self._raw_log_error = exc

    def get_forces(self) -> np.ndarray:
        """Returns the latest good filtered lift and drag, in mN.

        Returns:
            ``[lift, drag]``, never NaN.

        Raises:
            RuntimeError: If no good reading has arrived yet.
        """
        with self._state:
            if self._forces is None:
                raise RuntimeError("Load cell: no good reading yet.")
            return self._forces.copy()

    @property
    def is_taring(self) -> bool:
        """Whether a tare is under way; nothing is published meanwhile."""
        with self._state:
            return self._taring

    def check_health(self) -> None:
        """Raises if the run can no longer trust the published value.

        Raises:
            RuntimeError: If the driver latched a fault (another sender on
                the node), the raw log could not be written, or no good
                reading arrived for ``max_hold_s`` outside a tare.
        """
        # The readings keep coming after a driver fault, so ask the driver.
        self.load_cell.read()
        now = time.perf_counter()
        with self._state:
            taring = self._taring
            silent_s = now - self._last_good
            raw_log_error = self._raw_log_error
        if raw_log_error is not None:
            raise RuntimeError(
                f"Load cell: could not write the raw log "
                f"{self.config.raw_log_path}: {raw_log_error}"
            )
        if not taring and silent_s > self.config.max_hold_s:
            raise RuntimeError(
                f"Load cell: no good reading for {silent_s:.2f} s (max_hold_s "
                f"is {self.config.max_hold_s} s). Check the node and the bus."
            )

    def wait_for_a_good_reading(self, since: int = 0) -> np.ndarray:
        """Blocks until more than ``since`` good readings have arrived.

        Args:
            since: The count of good readings to wait past.

        Returns:
            The latest value once one has.

        Raises:
            RuntimeError: If none arrives within ``startup_timeout_s``.
        """
        timeout_s = self.config.startup_timeout_s
        deadline = time.perf_counter() + timeout_s
        with self._state:
            while self._good_readings <= since or self._forces is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise RuntimeError(
                        f"Load cell: no good reading came within {timeout_s} s."
                    )
                self._state.wait(remaining)
            return self._forces.copy()

    # ------------------------------------------------------------------ #
    # Tare
    # ------------------------------------------------------------------ #
    def tare(self) -> None:
        """Tares, then publishes the first good reading on the new zero.

        Publishing pauses (:attr:`is_taring`), the load cell tares and
        settles, the filter is reset, and the first good reading after it
        is published at once, so the environment holds a value from the new
        zero before the caller signals ready. The load cell hands on no
        reading from its ``_T_`` until its settle ends, and the filter is
        reset once it has, so no reading from around the tare reaches the
        new zero's average.

        Raises:
            RuntimeError: If the load cell refuses the tare, or no good
                reading follows it within ``startup_timeout_s``.
        """
        with self._state:
            self._taring = True
        try:
            self.load_cell.tare()
            with self._state:
                self.filter.reset()
                seen = self._good_readings
            forces = self.wait_for_a_good_reading(since=seen)
            if self.topic is not None:
                self.publish(self.topic, forces)
        finally:
            with self._state:
                self._taring = False

    def startup(self) -> None:
        """Tares (unless ``tare_at_startup`` is off) or awaits a reading.

        Raises:
            RuntimeError: If the tare fails, or no good reading arrives
                within ``startup_timeout_s``.
        """
        if self.config.tare_at_startup:
            self.tare()
        else:
            self.wait_for_a_good_reading()

    def _on_cmd(self, cmd: FlowGamesCmd) -> None:
        """Handle load-cell-specific commands.

        A ``tare`` answers ``ready()`` once the new zero is published, or
        ``fatal`` if the tare fails, since the zero is then unknown.

        Raises:
            ValueError: For a command the node does not know.
        """
        self._summary_logger.debug(
            f"Node '{self.name}' received command: {cmd.command}"
        )
        if cmd.command == "tare":
            try:
                self.tare()
            except Exception as exc:
                self._summary_logger.error(f"Load cell tare failed: {exc}")
                self.fatal(f"Load cell tare failed: {exc}")
                return
            self.ready()
            return

        raise ValueError(
            f"Received invalid command: {cmd.command}. "
            f"Valid commands are: {BASE_VALID_CMDS + VALID_CMDS}"
        )

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def stop(self) -> None:
        """Stop the node and release the load cell."""
        if self.is_stopping:
            return
        self.is_stopping = True
        self._summary_logger.info(f"Stopping load cell node {self.name}...")
        try:
            self.load_cell.close()
        except Exception as exc:
            self._summary_logger.error(f"Failed to close the load cell: {exc}")
        # Close the log after the driver stops emitting readings.
        self._close_raw_log()

    def _close_raw_log(self) -> None:
        """Release the writer, including after startup or write failures."""
        raw_log, self._raw_log = self._raw_log, None
        if raw_log is not None:
            try:
                raw_log.close()
            except OSError as exc:
                self._summary_logger.error(
                    f"Failed to close the raw log: {exc}"
                )

    def set_loggers(self) -> None:
        """Set the loggers for the node."""
        summary_logger, episodic_logger = get_loggers()
        if summary_logger is None or episodic_logger is None:
            summary_logger = gg.get_logger(
                "flowgames.loadcell.publisher",
                scope="flowgames.loadcell.publisher",
                with_metrics=True,
            )
            episodic_logger = summary_logger
        self._summary_logger = summary_logger
        self._episodic_logger = episodic_logger
