"""Out-of-band RPC access to the simulated water channel state.

In simulation the channel is not a bus node: it hosts the physics state and
exposes it over a ``portal`` RPC server. Actuator sim backends push their
command in (:meth:`ChannelStateClient.set_actuators`); sensor / camera sim
backends pull their value out (:meth:`ChannelStateClient.get_state`). This
keeps the sim coupling entirely off the TinyROS network -- the component
network is identical in simulation and on hardware, the only difference being
that in sim the backends read the channel instead of real hardware.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import portal

from flowgames.sim_water_channel.channel import SimWaterChannel, UpdateStateFn
from flowgames.utils import advance_periodic_deadline

# Default port for the channel RPC server; override per run if it collides.
DEFAULT_CHANNEL_RPC_PORT = 6060

# Physics tick rate when ``sim_params`` names none. Matches the laws' own
# ``update_hz`` default, so the law's assumed time base and the rate it is
# actually driven at agree without anyone configuring either.
DEFAULT_UPDATE_HZ = 30.0

# How long ``close`` waits for the tick thread; one slow update at the
# lowest rate anyone runs, so a normal shutdown never truncates a tick.
_TICK_JOIN_TIMEOUT_S = 2.0


class ChannelStateServer:
    """Host the water-channel physics and serve it over a portal RPC server.

    Wraps a :class:`SimWaterChannel` and binds two methods:

    - ``set_actuators(values)``: record the latest actuator command(s).
    - ``get_state()``: pull the current sensor values out.

    **The physics advances on this server's own periodic tick**, at
    ``sim_params["update_hz"]``, not once per pushed command. A law's time
    base is its update rate: ``resonant_drag_law`` and ``wake_mode`` derive
    their clock from an internal step counter, so recomputing once per push
    advanced that clock at the push rate instead -- and with several team
    agents pushing concurrently, at a multiple of it. The bus pipeline has
    always sampled on a periodic tick for exactly this reason
    (:meth:`~flowgames.sim_water_channel.channel.SimWaterChannel.on_actuator_data`);
    this gives the pull-based path the same guarantee, so ``update_hz`` is
    the update rate on both paths and for every law.
    """

    def __init__(
        self,
        *,
        update_state_fn: UpdateStateFn,
        sim_params: dict[str, Any],
        sensor_topics: list[str],
        port: int = DEFAULT_CHANNEL_RPC_PORT,
        name: str = "sim_water_channel_rpc",
        advance_on_push: bool = False,
    ) -> None:
        """Build the physics core and bind it to a portal server.

        Args:
            update_state_fn: Physics law
                ``(sim_params, actuators, sensors, state) ->
                (sensors, state)``.
            sim_params: Parameters bound into ``update_state_fn``. Its
                ``update_hz`` (default 30.0) is the physics tick rate.
            sensor_topics: Sensor keys the channel computes and serves.
            port: TCP port for the RPC server.
            name: Server name (port is appended to keep it unique).
            advance_on_push: Recompute on every push and run no tick.
                **Tests only**, for cases that need exactly one law call
                per push; a pipeline must leave this ``False`` or a
                step-counter law's clock advances at the push rate (see
                the class docstring).

        Raises:
            ValueError: If ``update_hz`` is not a positive finite number.
        """
        self._channel = SimWaterChannel(
            update_state_fn=update_state_fn,
            sim_params=sim_params,
            sensor_topics=list(sensor_topics),
        )
        update_hz = float(sim_params.get("update_hz", DEFAULT_UPDATE_HZ))
        if not math.isfinite(update_hz) or update_hz <= 0.0:
            raise ValueError(
                f"update_hz must be a positive finite number, got {update_hz}"
            )
        self.update_hz = update_hz
        self._advance_on_push = advance_on_push
        self.port = port
        self._stop = threading.Event()
        self._tick_thread: threading.Thread | None = None
        self._server = portal.Server(
            name=f"{name}_{port}", port=port, logging=False
        )
        self._server.bind("set_actuators", self._set_actuators)
        self._server.bind("get_state", self._get_state)
        self._server.bind("reset_state", self._reset_state)

    def start(self) -> None:
        """Start serving and advancing the physics (both non-blocking)."""
        self._server.start(block=False)
        if self._advance_on_push:
            return
        self._stop.clear()
        self._tick_thread = threading.Thread(
            target=self._run_ticks, name="sim-channel-tick", daemon=True
        )
        self._tick_thread.start()

    def close(self) -> None:
        """Stop the tick and the server; safe to call more than once."""
        self._stop.set()
        thread, self._tick_thread = self._tick_thread, None
        if thread is not None:
            thread.join(timeout=_TICK_JOIN_TIMEOUT_S)
        try:
            self._server.close()
        except Exception:
            pass

    def _run_ticks(self) -> None:
        """Advance the physics on a steady schedule until stopped.

        Uses the shared periodic-deadline helper, so a slow update drops
        the missed slots instead of accumulating catch-up debt -- the law
        sees a uniform time base rather than a burst.
        """
        period = 1.0 / self.update_hz
        deadline = time.perf_counter() + period
        while not self._stop.is_set():
            remaining = deadline - time.perf_counter()
            if remaining > 0.0 and self._stop.wait(remaining):
                return
            self._channel.update_state()
            deadline = advance_periodic_deadline(
                deadline=deadline,
                period=period,
                completed_at=time.perf_counter(),
            )

    def _set_actuators(self, values: dict[str, Any]) -> dict[str, Any]:
        """RPC: record actuator values; the tick advances the physics."""
        if self._advance_on_push:
            self._channel.set_actuators(values)
        else:
            self._channel.record_actuators(values)
        return {"ok": True}

    def _get_state(self) -> dict[str, Any]:
        """RPC: return the current sensor values."""
        return self._channel.snapshot()

    def _reset_state(self) -> dict[str, Any]:
        """RPC: restore the channel to its initial state."""
        self._channel.reset()
        return {"ok": True}


class ChannelStateClient:
    """Client a sim backend uses to push actuators / pull state via RPC."""

    def __init__(
        self,
        address: str,
        *,
        name: str = "sim_water_channel_client",
        connect_timeout: float = 10.0,
    ) -> None:
        """Connect to a :class:`ChannelStateServer`.

        Args:
            address: ``"host:port"`` of the channel RPC server.
            name: Client name (for diagnostics).
            connect_timeout: Seconds to wait for the server.

        Raises:
            RuntimeError: If the server cannot be reached in time.
        """
        self._client = portal.Client(address, name=name)
        if not self._client.connect(timeout=connect_timeout):
            raise RuntimeError(
                f"Could not connect to sim water channel RPC at '{address}'. "
                "Is the channel server running (FLOWGAMES_SIM)?"
            )

    def set_actuators(self, values: dict[str, Any]) -> None:
        """Push the latest actuator command(s) to the channel.

        Args:
            values: Mapping of actuator topic name to its latest value.
        """
        self._client.set_actuators(values).result()

    def get_state(self) -> dict[str, Any]:
        """Pull the current sensor values from the channel.

        Returns:
            Mapping of sensor topic name to its latest value.
        """
        result = self._client.get_state().result()
        if not isinstance(result, dict):
            raise RuntimeError(
                "Invalid sim water channel RPC response: expected a dict, "
                f"got {type(result).__name__}."
            )
        return result

    def reset_state(self) -> None:
        """Restore the remote channel to its initial state."""
        self._client.reset_state().result()

    def close(self) -> None:
        """Close the client; safe to call more than once."""
        try:
            self._client.close()
        except Exception:
            pass
