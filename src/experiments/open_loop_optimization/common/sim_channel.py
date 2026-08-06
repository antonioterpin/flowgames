"""Sim water-channel coupling shared by the open-loop setups.

In simulation a trial hosts the water-channel physics in-process and
couples the sim actuator / torque backends to it over the portal RPC
server (:mod:`flowgames.sim_water_channel.rpc`): actuators push their
physical outputs in, the torque sensor pulls the computed torque out.
Both setup_v0 and setup_v1 start the channel the same way from their
``run_one`` entry points, and both swap the hardware torque-sensor noise
chain for a sim-clean one; this module is the single implementation of
that coupling.
"""

from __future__ import annotations

import os
import socket
from typing import Any

import goggles as gg
from omegaconf import OmegaConf

from flowgames import settings
from flowgames.sim_water_channel.laws import get_law
from flowgames.sim_water_channel.rpc import ChannelStateServer

# Sim torque smoothing. The matched-filter laws re-estimate amplitudes on
# every push, and their sliding windows drift off an integer number of
# periods, so the raw estimate wobbles (~0.3 s leakage ripple). A ~1 s
# trailing average smooths that ripple into a clean signal without the
# hardware filter's ~33 s lag (a 1000-sample window at 30 Hz).
_SIM_TORQUE_AVG_WINDOW: int = 30

__all__ = ["maybe_start_channel", "torque_sensor_config"]


def _free_port() -> int:
    """Return an OS-assigned free TCP port on localhost."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def torque_sensor_config(shared_cfg_dir: str) -> str | dict[str, Any]:
    """Torque-sensor config: the shared YAML on hardware, sim-clean in sim.

    The shared ``torque_sensor.yaml`` carries the GSV-3USB hardware noise
    chain -- a 1000-sample ``AverageFilter`` (~33 s of lag at 30 Hz) and a
    small additive disturbance sinusoid. In sim the water-channel law
    already produces an exact torque, so the long average only adds lag
    (it also stops the reset baseline from ever settling) and the
    disturbance only adds noise. In sim we keep the ``ScaleFilter`` sign
    flip, swap the 1000-sample average for a short (~1 s) one that smooths
    the matched filter's leakage wobble, and disable the disturbance.

    Args:
        shared_cfg_dir: Directory holding the shared ``torque_sensor.yaml``.

    Returns:
        The shared YAML path on hardware, or a sim-clean config dict in
        sim.
    """
    if settings.RUN_ON_HARDWARE:
        return f"{shared_cfg_dir}/torque_sensor.yaml"
    cfg: dict[str, Any] = dict(
        gg.load_configuration(f"{shared_cfg_dir}/torque_sensor.yaml")
    )
    cfg["filter_configs"] = [
        {"type": "ScaleFilter", "parameters": {"scale": -1.0}},
        {
            "type": "AverageFilter",
            "parameters": {"window_size": _SIM_TORQUE_AVG_WINDOW},
        },
    ]
    # Silence the simulated-sensor disturbance so the baseline is exactly 0.
    cfg["sim_config"] = {"sin_amplitude": 0.0}
    return cfg


def resolve_sim_params(
    cfg: dict[Any, Any], sim: dict[Any, Any]
) -> dict[str, Any]:
    """Law parameters with the trial's common blocks folded in.

    Two parts of the trial config outside the ``simulation`` block feed
    the law, and both are folded in here (explicit ``sim_params`` values
    win):

    - ``geometry``: the setup's physical arrangement -- ``cylinders`` (in
      flow order, upstream first) and ``propellers``. It describes the
      hardware, so it is not a simulation parameter; the laws read it as
      ``cylinder_ids`` / ``propeller_ids``.
    - ``clock.time_scale``: a law that timestamps pushes on the wall
      clock must convert them to simulated seconds when the environment
      clock runs faster than real time.

    Args:
        cfg: Fully-resolved trial config, whose optional ``geometry`` and
            ``clock`` blocks are folded in.
        sim: The trial's ``simulation`` block.

    Returns:
        The ``sim_params`` dict to bind into the law.
    """
    params = dict(sim.get("sim_params", {}))
    geometry = cfg.get("geometry")
    if isinstance(geometry, dict):
        if "cylinders" in geometry:
            params.setdefault("cylinder_ids", list(geometry["cylinders"]))
        if "propellers" in geometry:
            params.setdefault("propeller_ids", list(geometry["propellers"]))
    clock = cfg.get("clock")
    if isinstance(clock, dict) and "time_scale" in clock:
        params.setdefault("time_scale", float(clock["time_scale"]))
    return params


def maybe_start_channel(cfg_path: str) -> ChannelStateServer | None:
    """In sim, host the water-channel RPC so torque tracks the commands.

    Reads the optional ``simulation`` block from the trial config; when
    present (and not on hardware) it starts a per-trial channel server
    running the named law and points the actuator / torque sim backends at
    it through the ``FLOWGAMES_CHANNEL_RPC`` env var (which spawned
    subprocesses inherit).

    Args:
        cfg_path: Path to the fully-resolved trial config YAML.

    Returns:
        The running channel server (close it after the trial), or ``None``
        when no coupling applies (hardware, or no ``simulation`` block).
    """
    if settings.RUN_ON_HARDWARE:
        return None
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    if not isinstance(cfg, dict):
        return None
    sim = cfg.get("simulation")
    if not isinstance(sim, dict):
        return None
    port = _free_port()
    server = ChannelStateServer(
        update_state_fn=get_law(str(sim["law"])),
        sim_params=resolve_sim_params(cfg, sim),
        sensor_topics=[str(t) for t in sim.get("sensor_topics", ["torque"])],
        port=port,
    )
    server.start()
    address = f"127.0.0.1:{port}"
    os.environ["FLOWGAMES_CHANNEL_RPC"] = address
    settings.CHANNEL_RPC = address
    return server
