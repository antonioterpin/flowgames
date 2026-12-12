"""Failure-path tests use fake devices and never open physical interfaces."""

import csv
import json
import signal
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from experiments.flow_tracking import collect
from experiments.flow_tracking.manifest import write_manifest
from experiments.shared import composition
from flowgames.actuation.myactuator.hw import actuator
from flowgames.vision.optolution.hw import camera


def test_metadata_rejects_nonfinite_values_before_writing(tmp_path):
    """Reject nested nonfinite metadata before opening the destination."""
    path = tmp_path / "collection_plan.json"
    value = {"records": [{"label": 1}], "started_unix": 1.5}
    collect.write_json(path, value)

    with pytest.raises(ValueError, match="Out of range float"):
        collect.write_json(path, {"records": [{"label": (float("nan"),)}]})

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
    )

    def motors(settings):
        state.events.append(("construct_motors", settings.actuation_mode))
        return SimpleNamespace(
            apply=lambda command: state.events.append(("command", command)),
            close=lambda: state.events.append(("close_motors", None)),
        )

    def camera_device(_settings):
        state.events.append(("construct_camera", None))
        return SimpleNamespace(
            start=lambda: None,
            close=lambda: state.events.append(("close_camera", None)),
        )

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
    monkeypatch.setattr(actuator, "ActuatorMyActuator", motors)
    monkeypatch.setattr(camera, "OptolutionCamera", camera_device)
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


@pytest.mark.parametrize("legacy", [False, True])
def test_capture_stops_before_persistence_and_exports_pairs(
    tmp_path, monkeypatch, legacy
):
    """Stop after the final grab, then export raw pixels and rectified pairs."""
    config = collect.read_config()
    config.update(frame_count=8, settle_seconds=0)
    record = collect.plan(config)[0]
    raw = np.zeros((720, 768), np.uint8)
    raw[200:205, 300:305] = 123
    events = []
    grabs = []

    def grab_raw_frame(*, timeout):
        assert timeout == 3000
        index = len(grabs)
        grabs.append(index)
        return raw.copy(), index * 16666667, index

    def feedback(*, require_fresh):
        assert require_fresh
        return np.asarray(record["command_rpm"])

    def apply(command):
        if command[3] == 0:
            events.append(("stop", len(grabs)))

    original_write = collect.RecordingWriter.write

    def save(writer, *args, **kwargs):
        if not events or events[-1][0] != "save":
            events.append(("save", len(grabs)))
        return original_write(writer, *args, **kwargs)

    monkeypatch.setattr(collect.RecordingWriter, "write", save)
    monkeypatch.setattr(
        collect,
        "time",
        SimpleNamespace(
            monotonic=lambda: 0,
            time=lambda: len(grabs) / 60,
        ),
    )
    archive = collect._capture_record(
        SimpleNamespace(grab_raw_frame=grab_raw_frame),
        SimpleNamespace(apply=apply, get_feedback=feedback),
        record,
        config,
        tmp_path,
    )
    assert events == [
        ("stop", 8),
        ("save", 8),
    ], "Finish capture and stop before saving"
    if legacy:
        with collect.load_capture(archive) as data:
            archive = tmp_path / "capture.npz"
            np.savez(archive, **data)

    monkeypatch.setattr(
        collect,
        "short_pair_indices",
        lambda *_: (np.arange(0, 7, 2), {"short_start_block_parity": 0}),
    )
    output = tmp_path / "export"
    collect.export_record(
        archive,
        dict(
            config["camera"],
            image_height=720,
            image_width=768,
            homography=np.eye(3).tolist(),
        ),
        record,
        config,
        output,
    )
    folder = output / "recordings" / record["record_id"]
    for kind in ("sensor_raw", "frames"):
        pixels = cv2.imread(
            str(folder / "images" / kind / "frame000000.png"), -1
        )
        assert pixels is not None, "Exported frame can be read"
        np.testing.assert_array_equal(pixels, raw)
        assert pixels.dtype == np.uint8, "Export keeps grayscale byte pixels"
    images = [
        event
        for event in map(
            json.loads, (folder / "log.jsonl").read_text().splitlines()
        )
        if event["kind"] == "image"
    ]
    assert [event["extra.block_id"] for event in images] == np.repeat(
        np.arange(8), 2
    ).tolist(), "Index both images with their acquisition block"
    assert (
        images[-1]["extra.camera_timestamp_ns"] == 7 * 16666667
    ), "Image events retain acquisition timestamps"
    with write_manifest(output).open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == 4, "List every complete pair"
    for pair in pairs:
        for key in ("frame1", "frame2"):
            assert (output / pair[key]).resolve().parent == (
                folder / "images/frames"
            ), "Every input references a rectified frame"


def test_live_feedback_timeout_stops_cylinders(tmp_path):
    """A fresh-feedback timeout propagates instead of reusing cached RPM."""
    config = collect.read_config()
    config.update(frame_count=8, settle_seconds=0)
    commands = []

    def feedback(*, require_fresh):
        assert require_fresh
        raise TimeoutError("stale feedback")

    with pytest.raises(TimeoutError, match="stale feedback"):
        collect._capture_record(
            None,
            SimpleNamespace(apply=commands.append, get_feedback=feedback),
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


@pytest.mark.parametrize("timed_out", [False, True])
def test_live_grab_failure_stops_cylinders(tmp_path, timed_out):
    """Propagate acquisition failures and leave the failed recording unsaved."""
    config = collect.read_config()
    config.update(frame_count=8, settle_seconds=0)
    record = collect.plan(config)[0]
    commands = []

    def grab_raw_frame(*, timeout: int):
        assert timeout == 3000
        if timed_out:
            raise TimeoutError("Camera timed out")
        return None

    error = TimeoutError if timed_out else RuntimeError
    message = "Camera timed out" if timed_out else "Failed to grab a raw"
    with pytest.raises(error, match=message):
        collect._capture_record(
            SimpleNamespace(grab_raw_frame=grab_raw_frame),
            SimpleNamespace(
                apply=commands.append,
                get_feedback=lambda *, require_fresh: np.asarray(
                    record["command_rpm"]
                ),
            ),
            record,
            config,
            tmp_path,
        )
    assert commands[-1] == {3: 0, 4: 0, 5: 0, 8: -1, 20: 1}
    assert not list(tmp_path.iterdir())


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


def test_irregular_camera_cadence_is_rejected(recording):
    """Reject irregular cadence despite a correct total recording span."""
    config, record, data, _ = recording
    data["timestamps_ns"][1:60] = np.arange(1, 60)
    with pytest.raises(ValueError, match="cadence"):
        collect.validate_record(data, record, config)


@pytest.mark.parametrize(
    ("key", "index", "value", "message"),
    [
        ("frame_command_rpm", (3, 0), 0, "frame_command"),
        ("block_ids", 4, 10, "Dropped"),
    ],
)
def test_record_rejects_changed_commands_and_dropped_blocks(
    recording, key, index, value, message
):
    """Reject a recording with changed actuation or missing camera triggers."""
    config, record, data, _ = recording
    data[key][index] = value
    with pytest.raises(ValueError, match=message):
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
        "gap",
        "order",
        "nonfinite",
        "start",
        "end",
    ],
)
def test_insufficient_feedback_evidence_is_rejected(recording, kind):
    """Correct RPM values alone do not establish fresh, complete tracking."""
    config, record, data, samples = recording
    if kind == "missing":
        samples = []
    elif kind == "single":
        samples = samples[:1]
    elif kind == "gap":
        samples = [samples[0], *samples[3:]]
    elif kind == "order":
        samples.reverse()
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
