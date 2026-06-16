"""The resonant benchmark law runs through the real multi-process sim pipeline.

The in-process tests drive ``resonant_drag_law`` over the ``CHANNEL_RPC`` push/
pull coupling; the *environment* instead couples over TinyROS topics: an
actuator node publishes its command, the ``ChannelPublisher`` subscribes, runs
``SimWaterChannel(update_state_fn)`` once per publish tick, and republishes the
sensor. This test exercises that real path -- spawning the actual
``launch_sim_water_channel`` plus actuator/sensor nodes as ``portal`` processes
(mirroring test_full_pipeline) -- with the resonant law as the channel's law.

The channel samples the actuator's *latest* value once per tick (not once per
actuator message), so a driven sinusoid's exact resonant amplitude is sensitive
to cross-process timing. The assertions are therefore the timing-robust ones:
driving a 1 Hz sinusoid yields a substantial torque, while a constant command
yields ~0 -- i.e. the law executes in the real pipeline and is frequency
selective. Marked run_explicitly (spawns processes; opt in with
``-m run_explicitly``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import portal
import pytest
from tinyros import (
    TinyNetworkConfig,
    TinyNode,
    TinyNodeDescription,
    TinySubscription,
)

from flowgames.agents.types import AgentsConfig
from flowgames.sim_water_channel.channel_launcher import (
    launch_sim_water_channel,
)
from flowgames.sim_water_channel.laws import resonant_drag_law

# The actuator publishes at _ACTUATOR_HZ; the channel ticks (and the law's time
# base advances) at the faster _CHANNEL_HZ, so each command is held as a clean
# zero-order hold and the matched filter recovers the 1 Hz drive despite async
# sampling (a matched rate randomly double-captures/skips and smears it).
_ACTUATOR_HZ = 30.0
_CHANNEL_HZ = 90.0
_F0 = 1.0
_MOTOR_TOPIC = "motor.command"
_TORQUE_TOPIC = "torque"
_INFO_TOPIC = "system.info"
_CMD_TOPIC = "channel.cmd"


def _launch_resonant_channel(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Run the real channel launcher with the resonant law (in-subprocess).

    Args:
        config: Channel launcher config dict (topics, sensor publish rates,
            and the resonant ``state_update_config``).
        network_config: TinyROS network describing the channel/motor/torque
            nodes and their topic connections.

    Returns:
        Exit status ``0`` after the launcher returns.
    """
    agent_config = AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=0,
        env_agent_server_name="",
        agents={},
    )
    launch_sim_water_channel(
        config,
        agent_config,
        network_config=network_config,
        update_state_fn=resonant_drag_law,
    )
    return 0


def _launch_actuator_drive(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Actuator node: on trigger, publish a paced command sequence.

    Args:
        config: Actuator config dict with the publish ``topic``, the
            ``samples`` to send, the publish ``rate_hz``, and the
            ready/trigger/done sentinel file paths.
        network_config: TinyROS network the actuator node joins to publish
            its command topic.

    Returns:
        Never returns; spins forever after sending so the process stays
        alive until killed.
    """
    topic = config["topic"]
    samples = config["samples"]
    period = 1.0 / config["rate_hz"]
    ready_file = Path(config["ready_file"])
    trigger_file = Path(config["trigger_file"])
    done_file = Path(config["done_file"])

    node = TinyNode(name=config["name"], network_config=network_config)
    ready_file.write_text("ready\n", encoding="utf-8")
    while not trigger_file.exists():
        time.sleep(0.02)

    next_t = time.perf_counter()
    for value in samples:
        for f in node.publish(topic, float(value)):
            f.result(timeout=2.0)
        next_t += period
        dt = next_t - time.perf_counter()
        if dt > 0:
            time.sleep(dt)

    done_file.write_text("sent\n", encoding="utf-8")
    while True:
        time.sleep(1)


def _launch_torque_logger(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Sensor node: subscribe to the torque topic, append each value.

    Args:
        config: Sensor config dict with the torque-callback name
            (``cb_name``), the node ``name``, and the ready/log file paths.
        network_config: TinyROS network the sensor node joins to receive
            torque messages.

    Returns:
        Never returns; spins forever so the process stays alive until
        killed.
    """
    log_file = Path(config["log_file"])

    class Sensor(TinyNode):
        """Logs received torque messages."""

    def _on_torque(self: TinyNode, msg: Any) -> None:
        """Append one received torque value to the log file.

        Args:
            self: The bound ``Sensor`` node instance.
            msg: The received torque message, coerced to ``float``.
        """
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(f"{float(msg)}\n")

    setattr(Sensor, config["cb_name"], _on_torque)
    _ = Sensor(name=config["name"], network_config=network_config)
    Path(config["ready_file"]).write_text("ready\n", encoding="utf-8")
    while True:
        time.sleep(1)


def _build_network(pick_free_port: Callable[[], int]) -> TinyNetworkConfig:
    """Build the TinyROS network wiring channel, motor, and torque nodes.

    Args:
        pick_free_port: Fixture-provided callable returning an unused
            localhost port, used to assign each node a distinct port.

    Returns:
        A ``TinyNetworkConfig`` mapping the motor command and torque topics
        to their channel/torque subscribers.
    """
    nodes = {
        "channel": TinyNodeDescription(port=pick_free_port(), host="127.0.0.1"),
        "motor": TinyNodeDescription(port=pick_free_port(), host="127.0.0.1"),
        "torque": TinyNodeDescription(port=pick_free_port(), host="127.0.0.1"),
    }
    connections = {
        "motor": {
            _MOTOR_TOPIC: [
                TinySubscription(actor="channel", cb_name="on_motor")
            ],
            # cmd topic the channel subscribes to (on_cmd); never published
            # here -- the channel is stopped by killing its process.
            _CMD_TOPIC: [TinySubscription(actor="channel", cb_name="on_cmd")],
        },
        "channel": {
            _TORQUE_TOPIC: [
                TinySubscription(actor="torque", cb_name="on_torque")
            ],
            _INFO_TOPIC: [],
        },
    }
    return TinyNetworkConfig(nodes=nodes, connections=connections)


def _run_pipeline(
    tmp_path: Path,
    pick_free_port: Callable[[], int],
    wait_file_exists: Callable[..., None],
    samples: np.ndarray,
) -> list[float]:
    """Spawn channel+actuator+torque, drive ``samples``, return torque log.

    Args:
        tmp_path: Base directory for this run's sentinel and log files.
        pick_free_port: Fixture returning a free localhost port for each
            node.
        wait_file_exists: Fixture blocking until a sentinel file appears or
            a timeout elapses.
        samples: The actuator command sequence to publish, one value per
            tick.

    Returns:
        The torque values logged by the sensor node, or an empty list if no
        log file was produced.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    network = _build_network(pick_free_port)
    ready = {n: tmp_path / f"{n}_ready.txt" for n in ("motor", "torque")}
    trigger = tmp_path / "motor_trigger.txt"
    done = tmp_path / "motor_done.txt"
    log_file = tmp_path / "torque_rx.txt"

    channel_cfg = {
        "name": "channel",
        "cmd_topic": _CMD_TOPIC,
        "info_topic": _INFO_TOPIC,
        "sensor_publish_hz": {_TORQUE_TOPIC: _CHANNEL_HZ},
        "state_update_config": {
            "actuator_key": _MOTOR_TOPIC,
            "resonant_freq_hz": _F0,
            "update_hz": _CHANNEL_HZ,
            "window_s": 2.0,
        },
    }
    motor_cfg = {
        "name": "motor",
        "topic": _MOTOR_TOPIC,
        "samples": [float(v) for v in samples],
        "rate_hz": _ACTUATOR_HZ,
        "ready_file": str(ready["motor"]),
        "trigger_file": str(trigger),
        "done_file": str(done),
    }
    torque_cfg = {
        "name": "torque",
        "cb_name": "on_torque",
        "ready_file": str(ready["torque"]),
        "log_file": str(log_file),
    }

    procs: list[portal.Process] = []
    try:
        procs.append(
            portal.Process(
                _launch_torque_logger,
                torque_cfg,
                network,
                name="torque",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                _launch_actuator_drive,
                motor_cfg,
                network,
                name="motor",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                _launch_resonant_channel,
                channel_cfg,
                network,
                name="channel",
                start=True,
            )
        )

        for ready_file in ready.values():
            wait_file_exists(ready_file, 5.0)
        trigger.write_text("go\n", encoding="utf-8")
        wait_file_exists(done, len(samples) / _ACTUATOR_HZ + 3.0)
        time.sleep(0.5)
        if not log_file.exists():
            return []
        return [
            float(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    finally:
        for proc in procs:
            try:
                proc.kill()
            except Exception:
                pass


@pytest.mark.run_explicitly
def test_resonant_law_drives_torque_through_real_pipeline(
    tmp_path: Path,
    pick_free_port: Callable[[], int],
    wait_file_exists: Callable[..., None],
) -> None:
    """A 1 Hz drive yields substantial torque; a constant command yields ~0.

    Args:
        tmp_path: pytest-provided temporary directory for sentinel and log
            files.
        pick_free_port: fixture returning a free localhost port.
        wait_file_exists: fixture blocking until a sentinel file appears or
            a timeout elapses.
    """
    n = int(6.0 * _ACTUATOR_HZ)
    k = np.arange(n)
    resonant = np.sin(2.0 * np.pi * _F0 * k / _ACTUATOR_HZ)
    constant = np.full(n, 0.8)

    resonant_torque = _run_pipeline(
        tmp_path / "res", pick_free_port, wait_file_exists, resonant
    )
    constant_torque = _run_pipeline(
        tmp_path / "const", pick_free_port, wait_file_exists, constant
    )

    assert len(resonant_torque) >= 5, "pipeline produced no torque samples"
    peak_resonant = max(resonant_torque)
    peak_constant = max(constant_torque) if constant_torque else 0.0
    # The law executes in the real topic pipeline and is frequency selective:
    # a 1 Hz drive produces substantial torque (observed ~0.7-0.9 through the
    # async pipeline), a constant command ~0.
    assert peak_resonant > 0.4
    assert peak_constant < 0.15
    assert peak_resonant > 3.0 * peak_constant
