"""End-to-end integration test for SimWaterChannel pipeline.

Spawns real TinyNode processes (via portal) for actuators, sensors, and
a stop node. Verifies:
1. Channel does NOT publish to sensors until all actuators are ready.
2. After both actuators are ready, channel publishes at configured frequencies.
3. Sensor payloads match actuator values via a monkeypatched update_state_fn.
4. Stop signal terminates the launcher.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

_log = logging.getLogger(__name__)

# Negative-gate dwell: with only one actuator ready the channel must stay
# silent. Absence of output has no event to wait on, so the test dwells
# for several would-be publish periods (camera at 10 Hz -> 4 periods)
# before asserting that no sensor log appeared.
_GATE_DWELL_S = 0.4

# Sample counts collected once publishing starts: enough inter-arrival
# gaps for a stable median on the slower 5 Hz torque stream (~1.4 s of
# publishing) and the 10 Hz camera stream, without a fixed sleep.
_MIN_CAM_SAMPLES = 13
_MIN_TQ_SAMPLES = 8

# The camera/torque publish-rate ratio is configured as 10 Hz / 5 Hz.
# Asserting the dt ratio cancels receive-side jitter that is common to
# both streams; 10% tolerance is generous for the residual noise on a
# >= 7-gap median.
_EXPECTED_DT_RATIO = 2.0
_DT_RATIO_REL_TOL = 0.1


def _launch_channel_with_test_update(
    config: dict,
    network_config: TinyNetworkConfig,
) -> int:
    """Register test update fn inside subprocess, then run launcher."""

    def _match_update(
        sim_params: dict[str, Any],
        actuator_values: dict[str, Any],
        sensor_values: dict[str, Any],
        state_values: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        a = actuator_values.get("act.actuator")
        c = actuator_values.get("act.cylinder")
        # Gate: withhold sensor output until BOTH actuators have produced a
        # value (channel skips publishing None-valued sensor topics).
        if a is None or c is None:
            return {"camera": None, "torque": None}, state_values
        return {"camera": float(a), "torque": float(c)}, state_values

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
        update_state_fn=_match_update,
    )
    return 0


def _launch_actuator_publisher(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Actuator node: waits for trigger file then publishes one value."""
    name = config["name"]
    topic = config["topic"]
    value = config["value"]
    ready_file = Path(config["ready_file"])
    trigger_file = Path(config["trigger_file"])
    done_file = Path(config["done_file"])

    node = TinyNode(name=name, network_config=network_config)
    ready_file.write_text("ready\n", encoding="utf-8")

    while not trigger_file.exists():
        time.sleep(0.02)

    futures = node.publish(topic, value)
    for f in futures:
        f.result(timeout=2.0)

    done_file.write_text("sent\n", encoding="utf-8")

    while True:
        time.sleep(1)


def _launch_sensor_logger(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Sensor node: subscribes to one topic, logs (time, value) per message."""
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


def _launch_stop_publisher(
    config: dict, network_config: TinyNetworkConfig
) -> int:
    """Stop node: waits for trigger file then publishes stop_topic once."""
    name = config["name"]
    stop_topic = config["stop_topic"]
    trigger_file = Path(config["trigger_file"])
    done_file = Path(config["done_file"])
    ready_file = Path(config["ready_file"])

    node = TinyNode(name=name, network_config=network_config)
    ready_file.write_text("ready\n", encoding="utf-8")

    while not trigger_file.exists():
        time.sleep(0.02)

    futures = node.publish(stop_topic, {"command": "stop", "data": {}})
    for f in futures:
        f.result(timeout=2.0)

    done_file.write_text("stop_sent\n", encoding="utf-8")
    return 0


def _read_sensor_log(path: Path) -> list[tuple[float, float]]:
    r"""Parse log file lines: '<t_perf_counter>\\t<value>'."""
    if not path.exists():
        return []
    out: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t_s, v_s = line.split("\t", 1)
        out.append((float(t_s), float(v_s)))
    return out


def _wait_for_min_lines(path: Path, n: int, timeout_s: float = 5.0) -> None:
    """Wait until file exists and has at least n lines."""
    t0 = time.perf_counter()
    while True:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= n:
                return
        if time.perf_counter() - t0 > timeout_s:
            raise AssertionError(f"Timed out waiting for {n} lines in {path}")
        time.sleep(0.02)


def _median_dt(samples: list[tuple[float, float]]) -> float:
    """Median inter-sample interval (drops the first, jittery, gap)."""
    ts = [t for t, _ in samples]
    dts = [ts[i] - ts[i - 1] for i in range(1, len(ts))]
    dts = dts[1:] if len(dts) > 1 else dts
    dts_sorted = sorted(dts)
    return dts_sorted[len(dts_sorted) // 2]


@dataclass(frozen=True)
class _Pipeline:
    """Spawn-ready configuration bundle for the full-pipeline test.

    ``configs``/``ready``/``triggers``/``done`` are keyed by node role
    ("camera", "torque", "actuator", "cylinder", "stopper", "channel").
    """

    network_cfg: TinyNetworkConfig
    configs: dict[str, dict[str, Any]]
    ready: dict[str, Path]
    triggers: dict[str, Path]
    done: dict[str, Path]
    cam_log: Path
    tq_log: Path


def _build_pipeline(
    tmp_path: Path,
    pick_free_port: Callable[[], int],
) -> _Pipeline:
    """Build the network, files, and per-node configs for the pipeline test."""
    channel_port = pick_free_port()
    prop_port = pick_free_port()
    cyl_port = pick_free_port()
    camera_port = pick_free_port()
    torque_port = pick_free_port()
    stop_port = pick_free_port()

    prop_topic = "act.actuator"
    cyl_topic = "act.cylinder"
    camera_topic = "camera"
    torque_topic = "torque"
    stop_topic = "stop"
    info_topic = "system.info"

    nodes = {
        "channel": TinyNodeDescription(port=channel_port, host="127.0.0.1"),
        "actuator": TinyNodeDescription(port=prop_port, host="127.0.0.1"),
        "cylinder": TinyNodeDescription(port=cyl_port, host="127.0.0.1"),
        "camera": TinyNodeDescription(port=camera_port, host="127.0.0.1"),
        "torque": TinyNodeDescription(port=torque_port, host="127.0.0.1"),
        "stopper": TinyNodeDescription(port=stop_port, host="127.0.0.1"),
    }
    connections = {
        "actuator": {
            prop_topic: [
                TinySubscription(actor="channel", cb_name="on_act_actuator")
            ],
        },
        "cylinder": {
            cyl_topic: [
                TinySubscription(actor="channel", cb_name="on_act_cylinder")
            ],
        },
        "stopper": {
            # cmd_topic of the channel: handled by ComponentNode.on_cmd.
            stop_topic: [TinySubscription(actor="channel", cb_name="on_cmd")],
        },
        "channel": {
            camera_topic: [
                TinySubscription(actor="camera", cb_name="on_camera")
            ],
            torque_topic: [
                TinySubscription(actor="torque", cb_name="on_torque")
            ],
            # Lifecycle/state topic the channel publishes (ready/terminated).
            info_topic: [],
        },
    }
    network_cfg = TinyNetworkConfig(nodes=nodes, connections=connections)

    ready = {
        "actuator": tmp_path / "prop_ready.txt",
        "cylinder": tmp_path / "cyl_ready.txt",
        "camera": tmp_path / "cam_ready.txt",
        "torque": tmp_path / "tq_ready.txt",
        "stopper": tmp_path / "stop_ready.txt",
    }
    triggers = {
        "actuator": tmp_path / "prop_trigger.txt",
        "cylinder": tmp_path / "cyl_trigger.txt",
        "stopper": tmp_path / "stop_trigger.txt",
    }
    done = {
        "actuator": tmp_path / "prop_done.txt",
        "cylinder": tmp_path / "cyl_done.txt",
        "stopper": tmp_path / "stop_done.txt",
    }
    cam_log = tmp_path / "camera_rx.txt"
    tq_log = tmp_path / "torque_rx.txt"

    configs: dict[str, dict[str, Any]] = {
        "actuator": {
            "name": "actuator",
            "topic": prop_topic,
            "value": 1.0,
            "ready_file": str(ready["actuator"]),
            "trigger_file": str(triggers["actuator"]),
            "done_file": str(done["actuator"]),
        },
        "cylinder": {
            "name": "cylinder",
            "topic": cyl_topic,
            "value": 2.0,
            "ready_file": str(ready["cylinder"]),
            "trigger_file": str(triggers["cylinder"]),
            "done_file": str(done["cylinder"]),
        },
        "camera": {
            "name": "camera",
            "topic": camera_topic,
            "cb_name": "on_camera",
            "ready_file": str(ready["camera"]),
            "log_file": str(cam_log),
        },
        "torque": {
            "name": "torque",
            "topic": torque_topic,
            "cb_name": "on_torque",
            "ready_file": str(ready["torque"]),
            "log_file": str(tq_log),
        },
        "stopper": {
            "name": "stopper",
            "stop_topic": stop_topic,
            "ready_file": str(ready["stopper"]),
            "trigger_file": str(triggers["stopper"]),
            "done_file": str(done["stopper"]),
        },
        "channel": {
            "name": "channel",
            "cmd_topic": stop_topic,
            "info_topic": info_topic,
            "sensor_publish_hz": {
                camera_topic: 10.0,
                torque_topic: 5.0,
            },
        },
    }

    return _Pipeline(
        network_cfg=network_cfg,
        configs=configs,
        ready=ready,
        triggers=triggers,
        done=done,
        cam_log=cam_log,
        tq_log=tq_log,
    )


@pytest.mark.integration
def test_sim_water_channel_full_pipeline_with_files(
    tmp_path: Path,
    pick_free_port: Callable[[], int],
    wait_file_exists: Callable[[str | Path], None],
) -> None:
    """Full pipeline: actuators -> channel -> sensors with gating and stop."""
    p = _build_pipeline(tmp_path, pick_free_port)

    procs: list[portal.Process] = []
    try:
        procs.append(
            portal.Process(
                _launch_sensor_logger,
                p.configs["camera"],
                p.network_cfg,
                name="camera",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                _launch_sensor_logger,
                p.configs["torque"],
                p.network_cfg,
                name="torque",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                _launch_actuator_publisher,
                p.configs["actuator"],
                p.network_cfg,
                name="actuator",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                _launch_actuator_publisher,
                p.configs["cylinder"],
                p.network_cfg,
                name="cylinder",
                start=True,
            )
        )
        procs.append(
            portal.Process(
                _launch_stop_publisher,
                p.configs["stopper"],
                p.network_cfg,
                name="stopper",
                start=True,
            )
        )
        channel_proc = portal.Process(
            _launch_channel_with_test_update,
            p.configs["channel"],
            p.network_cfg,
            name="channel_launcher",
            start=True,
        )
        procs.append(channel_proc)

        for ready_file in p.ready.values():
            wait_file_exists(ready_file)

        # Gating: only ONE actuator ready -> sensors get nothing.
        p.triggers["actuator"].write_text("go\n", encoding="utf-8")
        wait_file_exists(p.done["actuator"])

        time.sleep(_GATE_DWELL_S)
        assert (
            not p.cam_log.exists()
        ), "Camera should not receive data before all actuators ready."
        assert (
            not p.tq_log.exists()
        ), "Torque should not receive data before all actuators ready."

        # Trigger the second actuator -> channel starts publishing.
        p.triggers["cylinder"].write_text("go\n", encoding="utf-8")
        wait_file_exists(p.done["cylinder"])

        # Poll until both streams delivered enough samples for a robust
        # median, instead of sleeping for a fixed collection window.
        _wait_for_min_lines(p.cam_log, n=_MIN_CAM_SAMPLES, timeout_s=10.0)
        _wait_for_min_lines(p.tq_log, n=_MIN_TQ_SAMPLES, timeout_s=10.0)

        cam_samples = _read_sensor_log(p.cam_log)
        tq_samples = _read_sensor_log(p.tq_log)

        assert len(cam_samples) >= _MIN_CAM_SAMPLES, (
            f"Expected >= {_MIN_CAM_SAMPLES} camera samples at 10 Hz, got "
            f"{len(cam_samples)}."
        )
        assert len(tq_samples) >= _MIN_TQ_SAMPLES, (
            f"Expected >= {_MIN_TQ_SAMPLES} torque samples at 5 Hz, got "
            f"{len(tq_samples)}."
        )

        assert all(
            abs(v - 1.0) < 1e-9 for _, v in cam_samples
        ), "Camera payload should match actuator value."
        assert all(
            abs(v - 2.0) < 1e-9 for _, v in tq_samples
        ), "Torque payload should match cylinder value."

        cam_med = _median_dt(cam_samples)
        tq_med = _median_dt(tq_samples)

        # Publish deadlines advance by exact period multiples (no drift),
        # so the medians track the two periods. Receive-side jitter under
        # load hits both streams alike, so the RATIO of the medians is the
        # jitter-cancelling form of "torque runs at half the camera rate".
        assert cam_med > 0.0, (
            f"Camera median dt must be positive, got {cam_med:.6f}s "
            "(duplicate timestamps in the log?)."
        )
        assert tq_med / cam_med == pytest.approx(
            _EXPECTED_DT_RATIO, rel=_DT_RATIO_REL_TOL
        ), (
            f"Torque/camera median dt ratio {tq_med / cam_med:.3f} "
            f"(cam {cam_med:.6f}s, tq {tq_med:.6f}s) not within "
            f"{_DT_RATIO_REL_TOL:.0%} of {_EXPECTED_DT_RATIO}: the 5 Hz "
            "stream must publish at half the 10 Hz stream's rate."
        )
        # Coarse absolute anchor so the ratio cannot mask both streams
        # running at a uniformly wrong rate; 2x slack keeps it load-proof.
        assert 0.05 <= cam_med <= 0.2, (
            f"Camera median dt {cam_med:.6f}s is not within 2x of the "
            "configured 0.1 s period."
        )

        # Stop.
        p.triggers["stopper"].write_text("stop\n", encoding="utf-8")
        wait_file_exists(p.done["stopper"])

        t0 = time.perf_counter()
        while channel_proc.running:
            if time.perf_counter() - t0 > 0.5:
                raise AssertionError(
                    "Channel launcher did not stop after stop signal."
                )
            time.sleep(0.01)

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
