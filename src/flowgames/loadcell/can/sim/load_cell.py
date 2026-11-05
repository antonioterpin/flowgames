"""The simulated load cell: lift and drag from the simulated water channel.

The simulated load cell reads forces from the water channel. A
thread pulls the channel's state every ``1 / sim_rate_hz`` and hands each
``[lift, drag]`` in mN, with the noise set, to ``on_reading``, as the CAN
driver's read thread does; the channel's law, ``foil_force``, writes them
under ``sim_topic``. No forces from the law means no reading, and
``read()`` gives NaN once the last reading is older than
``stale_after_s``.

Without a channel (``settings.CHANNEL_RPC`` unset) there is no force, and
it reads zeros, so a run without simulated physics still runs. A tare
changes nothing: the simulated cell has no zero drift, and on the setup a
tare happens with the flow off, where the simulated forces are zero; a
tare that subtracted the present forces would cancel the flow's drag.
"""

from __future__ import annotations

import contextlib
import threading
import time

import goggles as gg
import numpy as np

from flowgames import settings
from flowgames.loadcell.load_cell import (
    LoadCell,
    LoadCellConfig,
    ReadingCallback,
)
from flowgames.sim_water_channel.rpc import ChannelStateClient

# Upper bound on joining the read thread when the load cell closes.
_THREAD_JOIN_TIMEOUT_S = 1.0

logger = gg.get_logger(
    "flowgames.loadcell.can.sim", scope="flowgames.loadcell.can.sim"
)


class SimLoadCell(LoadCell):
    """The load cell in simulation, reading the channel's forces."""

    def __init__(
        self,
        config: LoadCellConfig,
        on_reading: ReadingCallback | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Couples to the channel, if there is one, and starts reading.

        Args:
            config: The load cell's configuration; its ``sim_*`` fields.
            on_reading: Called with each new ``[lift, drag]`` reading, in
                mN, on the read thread.
            rng: The noise's random generator; a fresh one by default.
        """
        self.config = config
        self.on_reading = on_reading
        self._rng = rng if rng is not None else np.random.default_rng()
        self._noise = np.array(config.sim_noise_mn, dtype=float)
        self._lock = threading.Lock()
        self._latest = np.full(2, np.nan)
        self._latest_at: float | None = None
        self._closed = False
        self._stop = threading.Event()
        self._client = (
            ChannelStateClient(
                settings.CHANNEL_RPC, name=f"{config.name}_channel"
            )
            if settings.CHANNEL_RPC
            else None
        )
        self._thread = threading.Thread(
            target=self._read_loop, name="loadcell-sim", daemon=True
        )
        self._thread.start()

    def read(self) -> np.ndarray:
        """The latest ``[lift, drag]`` in mN, NaN when there is none fresh.

        Returns:
            A copy of the latest reading, or NaN for both channels before
            the first one, once it is older than ``stale_after_s``, or
            after closing.
        """
        with self._lock:
            if (
                self._closed
                or self._latest_at is None
                or time.perf_counter() - self._latest_at
                > self.config.stale_after_s
            ):
                return np.full(2, np.nan)
            return self._latest.copy()

    def tare(self) -> None:
        """Does nothing: the simulated cell has no zero to drift."""

    def close(self) -> None:
        """Ends the read thread and the channel's client. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        self._thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client.close()

    def _pull(self) -> np.ndarray | None:
        """The channel's forces, zeros without a channel, None without forces.

        Raises:
            ValueError: If the topic holds something other than two forces.
        """
        if self._client is None:
            return np.zeros(2)
        value = self._client.get_state().get(self.config.sim_topic)
        if value is None:
            return None
        forces = np.asarray(value, dtype=float)
        if forces.shape != (2,):
            raise ValueError(
                f"{self.config.sim_topic!r} must hold [lift, drag], got "
                f"{value!r}."
            )
        return forces

    def _read_loop(self) -> None:
        """Pulls the channel once per period and hands each reading on.

        Ticks are scheduled against a running deadline, so the rate does
        not drift. A failed pull is logged (rate-limited) and skipped.
        """
        period = 1.0 / self.config.sim_rate_hz
        next_tick = time.perf_counter()
        consecutive_errors = 0
        while True:
            next_tick += period
            now = time.perf_counter()
            next_tick = max(next_tick, now)
            if self._stop.wait(next_tick - now):
                return
            try:
                forces = self._pull()
                consecutive_errors = 0
            except Exception as exc:  # the channel did not answer
                consecutive_errors += 1
                if consecutive_errors <= 3 or consecutive_errors % 100 == 0:
                    logger.warning(
                        f"Simulated load cell read error #{consecutive_errors}"
                        f": {exc}"
                    )
                continue
            if forces is None:
                continue
            reading = forces + self._rng.normal(0.0, self._noise)
            with self._lock:
                self._latest = reading
                self._latest_at = time.perf_counter()
            if self.on_reading is not None:
                self.on_reading(reading.copy())
