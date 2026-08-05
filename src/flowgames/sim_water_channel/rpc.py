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

from typing import Any

import portal

from flowgames.sim_water_channel.channel import SimWaterChannel, UpdateStateFn

# Default port for the channel RPC server; override per run if it collides.
DEFAULT_CHANNEL_RPC_PORT = 6060


class ChannelStateServer:
    """Host the water-channel physics and serve it over a portal RPC server.

    Wraps a :class:`SimWaterChannel` and binds two methods:

    - ``set_actuators(values)``: push the latest actuator command(s) in and
      recompute the physics once.
    - ``get_state()``: pull the current sensor values out.
    """

    def __init__(
        self,
        *,
        update_state_fn: UpdateStateFn,
        sim_params: dict[str, Any],
        sensor_topics: list[str],
        port: int = DEFAULT_CHANNEL_RPC_PORT,
        name: str = "sim_water_channel_rpc",
    ) -> None:
        """Build the physics core and bind it to a portal server.

        Args:
            update_state_fn: Physics law
                ``(sim_params, actuators, sensors, state) ->
                (sensors, state)``.
            sim_params: Parameters bound into ``update_state_fn``.
            sensor_topics: Sensor keys the channel computes and serves.
            port: TCP port for the RPC server.
            name: Server name (port is appended to keep it unique).
        """
        self._channel = SimWaterChannel(
            update_state_fn=update_state_fn,
            sim_params=sim_params,
            sensor_topics=list(sensor_topics),
        )
        self.port = port
        self._server = portal.Server(
            name=f"{name}_{port}", port=port, logging=False
        )
        self._server.bind("set_actuators", self._set_actuators)
        self._server.bind("get_state", self._get_state)
        self._server.bind("reset_state", self._reset_state)

    def start(self) -> None:
        """Start serving (non-blocking)."""
        self._server.start(block=False)

    def close(self) -> None:
        """Stop serving; safe to call more than once."""
        try:
            self._server.close()
        except Exception:
            pass

    def _set_actuators(self, values: dict[str, Any]) -> dict[str, Any]:
        """RPC: set actuator values and recompute the physics once."""
        self._channel.set_actuators(values)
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
