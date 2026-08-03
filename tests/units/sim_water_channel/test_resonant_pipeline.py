"""The resonant benchmark law runs through the real multi-process sim pipeline.

The in-process tests drive ``resonant_drag_law`` over the ``CHANNEL_RPC`` push/
pull coupling; the *environment* instead couples over TinyROS topics: an
actuator node publishes its command, the ``ChannelPublisher`` subscribes, runs
``SimWaterChannel(update_state_fn)`` once per publish tick, and republishes the
sensor. This test exercises that real path -- spawning the actual
``launch_sim_water_channel`` plus actuator/sensor nodes as ``portal`` processes
(mirroring test_full_pipeline) -- with the resonant law as the channel's law.

The channel samples the actuator's *latest* value once per periodic tick (not
once per actuator message): the law's step-based clock must advance exactly once
per channel tick for its time base to equal real time. A regression that also
advanced the clock on every actuator message would run law-time fast by
``(channel_hz + actuator_hz) / channel_hz`` and shift the apparent resonant peak
off ``resonant_freq_hz``. The assertions therefore *pin the time base*: a unit
sinusoid driven at ``resonant_freq_hz`` is recovered at ~unit amplitude and
outscores both a constant command and a drive at the double-advance-favored
frequency -- so the matched-filter peak sits at the true drive frequency. Marked
run_explicitly (spawns processes; opt in with ``-m run_explicitly``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import portal
import pytest
from tinyros import TinyNetworkConfig, TinySubscription

from flowgames.sim_water_channel.laws import resonant_drag_law
from tests.support.sim_pipeline import (
    launch_actuator_drive,
    launch_sensor_logger,
    local_nodes,
    process_group,
    read_sensor_log,
    run_channel_launcher,
)

# The actuator publishes at _ACTUATOR_HZ; the channel ticks (and the law's time
# base advances) at the faster _CHANNEL_HZ, so each command is held as a clean
# zero-order hold and the matched filter recovers the 1 Hz drive despite async
# sampling (a matched rate randomly double-captures/skips and smears it).
_ACTUATOR_HZ = 30.0
_CHANNEL_HZ = 90.0
_F0 = 1.0
# The frequency a double-advancing clock (one step per tick AND one per actuator
# message) would resonate with: law-time then runs fast by
# (channel_hz + actuator_hz) / channel_hz, so a real drive at this frequency is
# seen at _F0 in law-time and peaks the matched filter. Driving here lets the
# test catch a time-base regression: a double-advancing pipeline peaks at this
# frequency rather than at _F0.
_DOUBLE_ADVANCE_HZ = _F0 * (_CHANNEL_HZ + _ACTUATOR_HZ) / _CHANNEL_HZ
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
    return run_channel_launcher(config, network_config, resonant_drag_law)


def _build_network(pick_free_port: Callable[[], int]) -> TinyNetworkConfig:
    """Build the TinyROS network wiring channel, motor, and torque nodes.

    Args:
        pick_free_port: Fixture-provided callable returning an unused
            localhost port, used to assign each node a distinct port.

    Returns:
        A ``TinyNetworkConfig`` mapping the motor command and torque topics
        to their channel/torque subscribers.
    """
    nodes = local_nodes(pick_free_port, ("channel", "motor", "torque"))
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

    with process_group() as procs:
        procs.append(
            portal.Process(
                launch_sensor_logger,
                torque_cfg,
                network,
                name="torque",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                launch_actuator_drive,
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
        return [v for _, v in read_sensor_log(log_file)]


@pytest.mark.run_explicitly
def test_resonant_law_pins_time_base_through_real_pipeline(
    tmp_path: Path,
    pick_free_port: Callable[[], int],
    wait_file_exists: Callable[..., None],
) -> None:
    """The matched-filter peak sits at the true drive frequency (time base ok).

    Drives the pipeline three ways -- a unit sinusoid at ``_F0``, a unit
    sinusoid at the double-advance-favored ``_DOUBLE_ADVANCE_HZ``, and a
    constant -- and asserts the ``_F0`` drive both recovers ~unit amplitude and
    outscores the other two. This *pins the law's time base*: it only holds when
    the step clock advances exactly once per channel tick. A regression that
    also advances it per actuator message runs law-time fast, so the ``_F0``
    drive is recovered suppressed (~0.73 rather than ~1.0) while the
    ``_DOUBLE_ADVANCE_HZ`` drive is the one that peaks -- flipping the last
    assertion and failing the amplitude check.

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
    double_advance = np.sin(2.0 * np.pi * _DOUBLE_ADVANCE_HZ * k / _ACTUATOR_HZ)
    constant = np.full(n, 0.8)

    resonant_torque = _run_pipeline(
        tmp_path / "res", pick_free_port, wait_file_exists, resonant
    )
    double_advance_torque = _run_pipeline(
        tmp_path / "dbl", pick_free_port, wait_file_exists, double_advance
    )
    constant_torque = _run_pipeline(
        tmp_path / "const", pick_free_port, wait_file_exists, constant
    )

    # Every sub-pipeline must actually produce samples: a dead arm (port
    # clash, spawn failure, missing log) would otherwise default its peak
    # to 0.0 and let the comparisons below pass vacuously.
    min_samples = 5
    assert len(resonant_torque) >= min_samples, (
        f"resonant sub-pipeline produced {len(resonant_torque)} torque "
        f"samples (< {min_samples}); the peak comparison would be vacuous"
    )
    assert len(double_advance_torque) >= min_samples, (
        f"double-advance sub-pipeline produced {len(double_advance_torque)} "
        f"torque samples (< {min_samples}); the peak comparison would be "
        "vacuous"
    )
    assert len(constant_torque) >= min_samples, (
        f"constant sub-pipeline produced {len(constant_torque)} torque "
        f"samples (< {min_samples}); the peak comparison would be vacuous"
    )
    peak_resonant = max(resonant_torque)
    peak_double_advance = max(double_advance_torque)
    peak_constant = max(constant_torque)

    # Time base pinned: a unit drive at the true resonant frequency is recovered
    # at ~unit amplitude (observed ~1.0; a double-advancing clock suppresses it
    # to ~0.73), and its peak beats both an off-resonant drive at the
    # double-advance-favored frequency and a (resonance-free) constant command.
    assert (
        peak_constant < 0.15
    ), f"constant drive must show no resonance, got peak {peak_constant:.3f}"
    assert peak_resonant == pytest.approx(1.0, abs=0.15), (
        "unit drive at the resonant frequency must be recovered at ~unit "
        f"amplitude (a double-advancing clock suppresses it), got "
        f"{peak_resonant:.3f}"
    )
    assert peak_resonant > 1.15 * peak_double_advance, (
        "the resonant drive must outscore the double-advance-favored drive "
        f"(got {peak_resonant:.3f} vs {peak_double_advance:.3f})"
    )
