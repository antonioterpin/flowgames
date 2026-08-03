"""Shared multi-process harness for SimWaterChannel pipeline tests.

The pipeline tests spawn real TinyNode processes (via ``portal``) around
``launch_sim_water_channel``: actuator nodes drive command topics, sensor
nodes log what the channel republishes, and sentinel files sequence the
processes (``ready_file`` -> ``trigger_file`` -> ``done_file``). This
module holds the spawn targets and bookkeeping both pipeline tests share;
the per-test channel laws and assertions stay with the tests.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import portal
from tinyros import TinyNetworkConfig, TinyNode, TinyNodeDescription

from flowgames.agents.types import AgentsConfig
from flowgames.sim_water_channel.channel_launcher import (
    launch_sim_water_channel,
)

_log = logging.getLogger(__name__)


def local_nodes(
    pick_free_port: Callable[[], int], names: Iterable[str]
) -> dict[str, TinyNodeDescription]:
    """One localhost TinyNodeDescription per name, each on its own free port."""
    return {
        name: TinyNodeDescription(port=pick_free_port(), host="127.0.0.1")
        for name in names
    }


def run_channel_launcher(
    config: dict,
    network_config: TinyNetworkConfig,
    update_state_fn: Callable[..., Any],
) -> int:
    """Run the real channel launcher with an agent-less AgentsConfig.

    Call this inside a ``portal.Process`` target so the given law runs in
    the channel subprocess.

    Args:
        config: Channel launcher config dict (topics, sensor publish rates,
            and any ``state_update_config``).
        network_config: TinyROS network describing the pipeline's nodes and
            their topic connections.
        update_state_fn: The channel law to run once per publish tick.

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
        update_state_fn=update_state_fn,
    )
    return 0


def launch_actuator_drive(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Actuator node: on trigger, publish a paced command sequence.

    Args:
        config: Actuator config dict with the publish ``topic``, the
            ``samples`` to send, the publish ``rate_hz`` (may be omitted
            for a single-sample script), and the ready/trigger/done
            sentinel file paths.
        network_config: TinyROS network the actuator node joins to publish
            its command topic.

    Returns:
        Never returns; spins forever after sending so the process stays
        alive until killed.
    """
    topic = config["topic"]
    samples = config["samples"]
    period = 1.0 / config["rate_hz"] if "rate_hz" in config else 0.0
    ready_file = Path(config["ready_file"])
    trigger_file = Path(config["trigger_file"])
    done_file = Path(config["done_file"])

    node = TinyNode(name=config["name"], network_config=network_config)
    ready_file.write_text("ready\n", encoding="utf-8")
    while not trigger_file.exists():
        time.sleep(0.02)

    next_t = time.perf_counter()
    for i, value in enumerate(samples):
        if i:
            next_t += period
            dt = next_t - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        for f in node.publish(topic, float(value)):
            f.result(timeout=2.0)

    done_file.write_text("sent\n", encoding="utf-8")
    while True:
        time.sleep(1)


def launch_sensor_logger(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Sensor node: subscribes to one topic, logs (time, value) per message.

    Args:
        config: Sensor config dict with the node ``name``, the callback
            name to bind (``cb_name``), and the ready/log file paths.
        network_config: TinyROS network the sensor node joins to receive
            its topic.

    Returns:
        Never returns; spins forever so the process stays alive until
        killed.
    """
    name = config["name"]
    cb_name = config["cb_name"]
    ready_file = Path(config["ready_file"])
    log_file = Path(config["log_file"])

    class Sensor(TinyNode):
        """Sensor node that logs received messages."""

    def _cb(self: TinyNode, msg: Any) -> None:
        # Stamp arrival BEFORE any I/O and append (O(1)). Rewriting the whole
        # file per message took longer as it grew and -- since the timestamp
        # was sampled after that read -- injected file-size-dependent latency
        # into the measured publish interval.
        t = time.perf_counter()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(f"{t:.9f}\t{msg}\n")

    setattr(Sensor, cb_name, _cb)

    _ = Sensor(name=name, network_config=network_config)
    ready_file.write_text("ready\n", encoding="utf-8")

    while True:
        time.sleep(1)


def read_sensor_log(path: Path) -> list[tuple[float, float]]:
    r"""Parse sensor-logger lines '<t_perf_counter>\t<value>'."""
    if not path.exists():
        return []
    out: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t_s, v_s = line.split("\t", 1)
        out.append((float(t_s), float(v_s)))
    return out


@contextlib.contextmanager
def process_group() -> Iterator[list[portal.Process]]:
    """Kill every process appended to the yielded list on exit."""
    procs: list[portal.Process] = []
    try:
        yield procs
    finally:
        for proc in procs:
            try:
                proc.kill()
            except Exception:
                # A leaked subprocess holds its ports and poisons later
                # tests with no trace -- surface the failure instead of
                # hiding it.
                _log.exception(
                    "Failed to kill pipeline subprocess %r; it may still "
                    "hold ports and poison later tests.",
                    proc,
                )
