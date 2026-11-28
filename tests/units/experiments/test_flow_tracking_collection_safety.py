"""Failure-path tests use fake devices and never open physical interfaces."""

import copy
import json
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.flow_tracking import collect
from experiments.shared import composition
from flowgames.actuation.myactuator.hw import actuator
from flowgames.vision.optolution.hw import camera


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_metadata_rejects_nonfinite_values_before_writing(tmp_path, nonfinite):
    """Reject nested nonfinite metadata before opening the destination."""
    path = tmp_path / "collection_plan.json"
    value = {"records": [{"label": 1}], "started_unix": 1.5}
    collect.write_json(path, value)

    with pytest.raises(ValueError, match="Out of range float"):
        collect.write_json(path, {"records": [{"label": (nonfinite,)}]})

    assert json.loads(path.read_text()) == value, "Preserve published metadata."


@pytest.fixture
def devices(monkeypatch):
    """Replace constructors and retain the order of every hardware operation."""
    config = collect.read_config()
    config.update(settle_seconds=0, frame_count=8)
    state = SimpleNamespace(
        config=config,
        mode="speed",
        events=[],
        command=collect.plan(config)[0]["command_rpm"],
    )

    class Motors:
        def __init__(self, settings):
            state.events.append(("construct_motors", settings.actuation_mode))

        def apply(self, command):
            state.events.append(("command", command))

        def _get_feedback(self):
            return np.array(state.command)

        def close(self):
            state.events.append(("close_motors", None))

    class Camera:
        def __init__(self, _settings):
            state.events.append(("construct_camera", None))

        def start(self):
            state.events.append(("start_camera", None))

        def close(self):
            assert any(
                e[0] == "close_motors" for e in state.events
            ), "Motor release precedes camera cleanup"
            state.events.append(("close_camera", None))

    def shared(name):
        state.events.append(("config", name))
        return (
            {
                "camera_config": dict(
                    config["camera"],
                    image_height=896,
                    image_width=1028,
                    homography=np.eye(3).tolist(),
                )
            }
            if name == "camera_optolution"
            else {"actuator_model": "MyActuator", "actuation_mode": state.mode}
        )

    monkeypatch.setattr(composition, "load_shared_config", shared)
    monkeypatch.setattr(actuator, "ActuatorMyActuator", Motors)
    monkeypatch.setattr(camera, "OptolutionCamera", Camera)
    return state


@pytest.mark.parametrize("mode", ["current", "position"])
def test_incompatible_mode_never_constructs_devices(devices, tmp_path, mode):
    """Reject non-RPM modes before constructors, commands or metadata writes."""
    devices.mode = mode
    output = tmp_path / "session"
    with pytest.raises(ValueError, match="speed actuation"):
        collect.acquire(devices.config, output)
    assert all(
        e[0] == "config" for e in devices.events
    ), "No device or command was used"
    assert not output.exists(), "Invalid settings create no session"


def test_existing_raw_session_is_untouched(devices, tmp_path):
    """A raw-only failed session cannot be recaptured over."""
    output = tmp_path / "session"
    output.mkdir()
    raw = output / "dis_train01_A.npz"
    raw.write_bytes(b"preserved recording")
    with pytest.raises(FileExistsError, match="new session"):
        collect.acquire(devices.config, output)
    assert (
        raw.read_bytes() == b"preserved recording"
    ), "Raw bytes remain unchanged"
    assert (
        devices.events == []
    ), "Rejection precedes even component configuration"
    assert list(output.iterdir()) == [raw], "No metadata was written"


@pytest.mark.parametrize("failure", ["exception", "keyboard", "sigterm"])
def test_interruption_stops_before_camera_cleanup(
    devices, tmp_path, monkeypatch, failure
):
    """Both interrupt mechanisms and read errors reach motor-first cleanup."""
    old_handler = signal.getsignal(signal.SIGTERM)

    def fail(*_args):
        if failure == "sigterm":
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(
                handler
            ), "Acquisition installs its interrupt handler."
            handler(signal.SIGTERM, None)
        if failure == "keyboard":
            raise KeyboardInterrupt("fixture interrupt")
        raise RuntimeError("fixture read error")

    monkeypatch.setattr(collect, "_capture_record", fail)
    with pytest.raises(
        RuntimeError if failure == "exception" else KeyboardInterrupt
    ):
        collect.acquire(devices.config, tmp_path / "session")
    assert devices.events[-3:] == [
        ("command", {3: 0, 4: 0, 5: 0, 8: -1, 20: 1}),
        ("close_motors", None),
        ("close_camera", None),
    ], "Stop cylinders, close motors, then close camera"
    assert (
        signal.getsignal(signal.SIGTERM) == old_handler
    ), "Restore the previous signal handler"


@pytest.mark.parametrize("failure", ["stop", "motors", "camera"])
def test_cleanup_attempts_both_devices_when_cleanup_fails(failure):
    """A failure in any cleanup step cannot suppress the remaining steps."""
    events = []

    def operation(name):
        events.append(name)
        if name == failure:
            raise RuntimeError(name)

    motors = SimpleNamespace(
        apply=lambda _: operation("stop"), close=lambda: operation("motors")
    )
    sensor = SimpleNamespace(close=lambda: operation("camera"))
    with pytest.raises(RuntimeError, match=failure):
        collect._close_devices(motors, sensor, collect.read_config())
    assert events == [
        "stop",
        "motors",
        "camera",
    ], "Every cleanup step is attempted in order"


def test_capture_stops_before_stacking_or_writing(tmp_path, monkeypatch):
    """Stop immediately after the final frame, before persistence."""
    config = collect.read_config()
    config.update(frame_count=8, settle_seconds=0)
    record = collect.plan(config)[0]
    events = []
    counter = iter(range(8))

    def retrieve(*_args):
        index = next(counter)
        return SimpleNamespace(
            Array=np.zeros((2, 2), np.uint8),
            TimeStamp=index,
            BlockID=index,
            GrabSucceeded=lambda: True,
            Release=lambda: events.append("release"),
        )

    def apply(command):
        events.append("stop" if command[3] == 0 else "command")

    def feedback():
        events.append("feedback")
        return np.array(record["command_rpm"])

    original_stack = np.stack

    def stack(frames):
        assert (
            events[-1] == "stop"
        ), "Stop immediately after final frame release"
        events.append("stack")
        return original_stack(frames)

    original_write = collect.RecordingWriter.write

    def save(writer, *args, **kwargs):
        assert "stop" in events, "Stop precedes serialization"
        events.append("save")
        return original_write(writer, *args, **kwargs)

    monkeypatch.setattr(collect.np, "stack", stack)
    monkeypatch.setattr(collect.RecordingWriter, "write", save)
    archive = collect._capture_record(
        SimpleNamespace(camera=SimpleNamespace(RetrieveResult=retrieve)),
        SimpleNamespace(apply=apply, _get_feedback=feedback),
        record,
        config,
        tmp_path,
    )
    assert (
        events.index("stop") < events.index("stack") < events.index("save")
    ), "Persistence follows stopping"
    with collect.load_capture(archive) as data:
        np.testing.assert_array_equal(
            data["frames"], np.zeros((8, 2, 2), np.uint8)
        )
        np.testing.assert_array_equal(data["block_ids"], np.arange(8))
        np.testing.assert_array_equal(data["timestamps_ns"], np.arange(8))
        np.testing.assert_array_equal(
            data["command_rpm"], record["command_rpm"]
        )
        assert (
            len(json.loads(str(data["feedback_samples_json"]))) >= 2
        ), "Capture retains feedback coverage."
    for line in (archive / "log.jsonl").read_text().splitlines():
        event = json.loads(line)
        assert (
            archive / event["payload"]
        ).is_file(), "Each indexed payload must exist before capture returns."


def test_live_feedback_timeout_stops_cylinders(tmp_path):
    """A fresh-feedback timeout propagates instead of reusing cached RPM."""
    config = collect.read_config()
    config.update(frame_count=8, settle_seconds=0)
    commands = []

    def feedback():
        raise TimeoutError("stale feedback")

    with pytest.raises(TimeoutError, match="stale feedback"):
        collect._capture_record(
            None,
            SimpleNamespace(apply=commands.append, _get_feedback=feedback),
            collect.plan(config)[0],
            config,
            tmp_path,
        )
    assert commands[-1] == {
        3: 0,
        4: 0,
        5: 0,
        8: -1,
        20: 1,
    }, "Feedback failure retains circulation only"
    assert not list(tmp_path.iterdir()), "Failed acquisition is not persisted"


@pytest.fixture
def recording(monkeypatch):
    """Two seconds of sensor timing and timestamped motor evidence."""
    config = collect.read_config()
    config["camera"].update(image_height=720, image_width=768)
    count = 121
    config["frame_count"] = count
    record = collect.plan(config)[0]
    command = record["command_rpm"]
    hosts = 1000 + np.arange(count) / 60
    samples = [
        dict(
            host_unix=t,
            command_rpm=dict(zip(map(str, config["motor_ids"]), command)),
            measured_rpm=dict(zip(map(str, config["motor_ids"]), command)),
        )
        for t in np.arange(1000, 1002.1, 0.5)
    ]
    data = dict(
        frames=np.broadcast_to(np.uint8(0), (count, 896, 1028)),
        block_ids=np.arange(count),
        timestamps_ns=np.rint(np.arange(count) / 60 * 1e9).astype(np.int64),
        frame_host_unix=hosts,
        motor_ids=config["motor_ids"],
        command_rpm=command,
        frame_command_rpm=np.tile(command, (count, 1)),
        feedback_samples_json=json.dumps(samples),
    )
    monkeypatch.setattr(
        collect,
        "short_pair_indices",
        lambda *_: (np.arange(4), dict(short_start_block_parity=0)),
    )
    return config, record, data, samples


@pytest.mark.parametrize("legacy", [False, True])
def test_valid_timing_and_historical_feedback(recording, legacy):
    """Allow clock drift, delivery jitter and an initial historical snapshot."""
    config, record, data, samples = recording
    data["timestamps_ns"] = np.rint(data["timestamps_ns"] * 1.00014).astype(
        np.int64
    )
    data["frame_host_unix"][20] += 0.005
    if legacy:
        for sample in samples:
            sample["updated_unix"] = sample.pop("host_unix") - 0.43
        data["feedback_samples_json"] = json.dumps(samples)
    result = collect.validate_record(data, record, config)
    assert (
        result["pair_count"] == 60
    ), "Timing checks do not change selected pairs"
    assert (
        result["configured_pulse_interval_us"] == 2500
    ), "Pulse interval is configured evidence"


@pytest.mark.parametrize("kind", ["irregular", "gap", "backward", "nonfinite"])
def test_invalid_camera_timestamps_are_rejected(recording, kind):
    """Reject irregular cadence despite a correct total recording span."""
    config, record, data, _ = recording
    if kind == "irregular":
        data["timestamps_ns"][1:60] = np.arange(1, 60)
    elif kind == "gap":
        data["timestamps_ns"][60:] += 16666667
    elif kind == "backward":
        data["timestamps_ns"][5] = 0
    else:
        data["timestamps_ns"] = data["timestamps_ns"].astype(float)
        data["timestamps_ns"][5] = np.nan
    with pytest.raises(ValueError, match=r"cadence|finite"):
        collect.validate_record(data, record, config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("frame_rate", 50),
        ("laser_freq", 30),
        ("laser_interf", 5000),
        ("triggered_mode", False),
    ],
)
def test_camera_config_must_match_published_timing(recording, key, value):
    """Offline export rejects incompatible recorded camera settings."""
    config, record, data, _ = recording
    settings = dict(config["camera"], **{key: value})
    with pytest.raises(ValueError, match="camera timing"):
        collect.validate_record(data, record, config, camera_config=settings)


def test_inconsistent_protocol_rate_is_rejected(recording):
    """The validation rate cannot disagree with the camera configuration."""
    config, record, data, _ = recording
    config["frame_rate"] = 30
    with pytest.raises(ValueError, match="camera timing"):
        collect.validate_record(data, record, config)


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "single",
        "stale",
        "gap",
        "order",
        "duplicate",
        "untimed",
        "nonfinite",
        "start",
        "end",
    ],
)
def test_insufficient_feedback_evidence_is_rejected(recording, kind):
    """Correct RPM values alone do not establish fresh, complete tracking."""
    config, record, data, samples = recording
    samples = copy.deepcopy(samples)
    if kind == "missing":
        samples = []
    elif kind == "single":
        samples = samples[:1]
    elif kind == "stale":
        for sample in samples:
            sample["host_unix"] -= 100
    elif kind == "gap":
        samples = [samples[0], *samples[3:]]
    elif kind == "order":
        samples.reverse()
    elif kind == "duplicate":
        samples[1]["host_unix"] = samples[0]["host_unix"]
    elif kind == "untimed":
        del samples[1]["host_unix"]
    elif kind == "nonfinite":
        samples[1]["host_unix"] = float("nan")
    elif kind == "start":
        samples = samples[3:]
    else:
        samples = samples[:2]
    data["feedback_samples_json"] = json.dumps(samples)
    with pytest.raises(ValueError, match=r"feedback|Feedback"):
        collect.validate_record(data, record, config)


@pytest.mark.parametrize(
    "kind", ["shape", "nonfinite", "order", "gap", "drift"]
)
def test_invalid_host_timestamps_are_rejected(recording, kind):
    """Receipt timestamps must cover frames and agree with sensor time."""
    config, record, data, _ = recording
    if kind == "shape":
        data["frame_host_unix"] = data["frame_host_unix"][:-1]
    elif kind == "nonfinite":
        data["frame_host_unix"][5] = np.nan
    elif kind == "order":
        data["frame_host_unix"][5] = data["frame_host_unix"][4]
    elif kind == "gap":
        data["frame_host_unix"][60:] += 2
    else:
        data["frame_host_unix"] += np.linspace(0, 1.5, 121)
    with pytest.raises(ValueError, match=r"timestamps|delivery gap|elapsed"):
        collect.validate_record(data, record, config)
