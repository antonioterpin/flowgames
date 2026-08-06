"""Tests for the dashboard's startup CAN motor auto-detection.

``wiring._autodetect_motors`` lets a bus scan decide the myactuator motor
set so the dashboard shows the motors that are actually powered: configured
entries label the ids that reply, unlisted responders are added, and
configured ids that do not reply are hidden. When nothing is detected -- an
empty scan or a scan failure -- the motor list is emptied so the whole
actuator is left out of the environment like any other absent node. The scan
must never take the dashboard down: failures are recorded (``detect_note``)
and the web server still comes up. ``detect_nodes`` gates every probe on the
hardware backend; in sim the env gets everything as configured.
"""

import pytest

from flowgames import settings
from flowgames.dashboard import wiring


class _FakeActuator:
    """Stand-in actuator class with a scriptable bus scan and channel list."""

    def __init__(
        self,
        scan_results: list[list[int]],
        channels: list[str] | None = None,
    ) -> None:
        self._scan_results = list(scan_results)
        self._channels = channels if channels is not None else ["0"]
        self.scan_calls: list[tuple[int, object]] = []

    def detect_channel(self) -> list[str]:
        return self._channels

    def scan_bus(self, channel: int, bitrate: object = None) -> list[int]:
        self.scan_calls.append((channel, bitrate))
        # Repeat the last scripted pass once exhausted (two-pass union).
        idx = min(len(self.scan_calls) - 1, len(self._scan_results) - 1)
        return self._scan_results[idx]


@pytest.fixture
def on_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the hardware path and a trivial actuator-config loader."""
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        wiring, "load_node_config", lambda _p: {"channel": 0, "bitrate": "1M"}
    )


def _actuator_entry(motors: list[dict], **extra: object) -> dict:
    base = {
        "name": "myactuator",
        "enabled": True,
        "detect_motors": True,
        "config": "unused.yaml",
        "motors": motors,
    }
    base.update(extra)
    return {"actuators": [base]}


def _ids(config: dict) -> list[int]:
    return [m["id"] for m in config["actuators"][0]["motors"]]


def test_hidden_non_responders_kept_responders_and_added_unlisted(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """Responders keep labels and order; non-responders hide; extras append."""
    fake = _FakeActuator([[11, 12, 30, 7]])
    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: fake)
    config = _actuator_entry(
        [
            {"id": 1, "label": "cylinder 1"},
            {"id": 2, "label": "cylinder 2"},
            {"id": 11, "label": "propeller 11"},
            {"id": 12, "label": "propeller 12"},
            {"id": 30, "label": "propeller 30"},
        ]
    )
    wiring._autodetect_motors(config)
    motors = config["actuators"][0]["motors"]
    # 1, 2 hidden (no reply); 11, 12, 30 kept in configured order with labels;
    # 7 appended as a generic card.
    assert motors == [
        {"id": 11, "label": "propeller 11"},
        {"id": 12, "label": "propeller 12"},
        {"id": 30, "label": "propeller 30"},
        {"id": 7, "label": "motor 7"},
    ], f"Responders keep their label and order, extras append last: {motors}"
    # The non-responders are recorded so the UI can say they were hidden.
    assert config["actuators"][0]["hidden_ids"] == [
        1,
        2,
    ], (
        "The silent motors must be reported as hidden, got"
        f" {config['actuators'][0]}"
    )


def test_added_motors_are_labeled_by_their_id_group(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """Unlisted responders default to their id group's motor label."""
    fake = _FakeActuator([[5, 20, 26, 31]])
    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: fake)
    config = _actuator_entry(
        [],
        groups=[
            {
                "label": "cylinders",
                "motor_label": "cylinder",
                "min": 1,
                "max": 18,
            },
            {
                "label": "propellers",
                "motor_label": "propeller",
                "min": 19,
                "max": 24,
            },
            {
                "label": "seeding device",
                "motor_label": "seeding",
                "min": 25,
                "max": 30,
            },
        ],
    )
    wiring._autodetect_motors(config)
    assert config["actuators"][0]["motors"] == [
        {"id": 5, "label": "cylinder 5"},
        {"id": 20, "label": "propeller 20"},
        {"id": 26, "label": "seeding 26"},
        {"id": 31, "label": "motor 31"},
    ], (
        "An unlisted responder takes its id group's label:"
        f" {config['actuators'][0]['motors']}"
    )


def test_two_pass_union_retains_motor_seen_in_only_one_pass(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """A motor that answers only the second probe is still kept."""
    fake = _FakeActuator([[11, 12], [11, 12, 30]])
    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: fake)
    config = _actuator_entry(
        [
            {"id": 11, "label": "p11"},
            {"id": 12, "label": "p12"},
            {"id": 30, "label": "p30"},
        ]
    )
    wiring._autodetect_motors(config)
    assert _ids(config) == [
        11,
        12,
        30,
    ], f"A motor seen in either probe must be kept, got {_ids(config)}"
    assert (
        len(fake.scan_calls) == 2
    ), f"The bus must be probed twice before deciding, got {fake.scan_calls}"


def test_empty_scan_hides_the_whole_actuator(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """An empty scan (bus down / access denied) empties the motor list."""
    fake = _FakeActuator([[]])
    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: fake)
    config = _actuator_entry([{"id": 1, "label": "a"}, {"id": 2, "label": "b"}])
    wiring._autodetect_motors(config)
    assert (
        _ids(config) == []
    ), f"An empty scan must leave no motors, got {_ids(config)}"
    assert "no motors answered" in config["actuators"][0]["detect_note"], (
        "The note must say why the panel is empty, got"
        f" {config['actuators'][0]['detect_note']}"
    )


def test_detect_channel_overrides_config_channel(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """detect_channel picks the first detected channel for the scan."""
    fake = _FakeActuator([[5]], channels=["2", "0"])
    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: fake)
    config = _actuator_entry([{"id": 5, "label": "x"}], detect_channel=True)
    wiring._autodetect_motors(config)
    assert fake.scan_calls[0][0] == 2, (
        "detect_channel must override the config channel, got"
        f" {fake.scan_calls[0]}"
    )


def test_failure_hides_the_actuator_and_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """An exception mid-scan hides the actuator, never the dashboard."""

    def _boom(_name: str) -> object:
        raise RuntimeError("driver exploded")

    monkeypatch.setattr(wiring, "actuator_cls", _boom)
    config = _actuator_entry([{"id": 9, "label": "z"}])
    wiring._autodetect_motors(config)  # must not raise
    assert (
        _ids(config) == []
    ), f"A scan that raised must leave no motors, got {_ids(config)}"
    assert "driver exploded" in config["actuators"][0]["detect_note"], (
        "The note must carry the failure, got"
        f" {config['actuators'][0]['detect_note']}"
    )


def test_actuator_without_scan_bus_keeps_list(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """An actuator with no bus scan (maxon/apisqueen) keeps its motors."""

    class _NoScan:
        pass

    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: _NoScan())
    config = _actuator_entry([{"id": 1, "label": "m"}])
    wiring._autodetect_motors(config)
    assert _ids(config) == [1], (
        "An actuator with no bus scan keeps its configured motors, got"
        f" {_ids(config)}"
    )


def test_simulation_skips_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under simulation no probe runs; sim builds from the config."""
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    called: list[int] = []

    class _Boom:
        def scan_bus(self, *_a: object, **_k: object) -> list[int]:
            called.append(1)
            return [1]

    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: _Boom())
    config = _actuator_entry([{"id": 1, "label": "m"}])
    wiring.detect_nodes(config)
    assert not called, "Simulation must never probe a physical bus."
    assert _ids(config) == [
        1
    ], f"Simulation must build the motors from the config, got {_ids(config)}"


def test_disabled_actuator_is_not_scanned(
    monkeypatch: pytest.MonkeyPatch, on_hardware: None
) -> None:
    """A disabled actuator entry is skipped even with detect_motors set."""
    fake = _FakeActuator([[11]])
    monkeypatch.setattr(wiring, "actuator_cls", lambda _n: fake)
    config = _actuator_entry([{"id": 1, "label": "m"}], enabled=False)
    wiring._autodetect_motors(config)
    assert (
        not fake.scan_calls
    ), f"A disabled actuator must not be scanned, got {fake.scan_calls}"
    assert _ids(config) == [
        1
    ], f"A disabled actuator keeps its configured motors, got {_ids(config)}"
