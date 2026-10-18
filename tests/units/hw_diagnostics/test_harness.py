"""Tests for the diagnostics harness's full-series data recording.

A benchmark run collects up to 15k samples per metric. ``log_series`` must
record the complete series without flooding W&B: one histogram event
carrying every sample, the verbatim array persisted to disk, and that file
emitted as a run artifact -- and never a per-sample scalar replay.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.hw_diagnostics import _harness


class _RecorderLogger:
    """Fake goggles metrics logger that records every emission."""

    def __init__(self) -> None:
        self.histograms: list[tuple[np.ndarray, str | None]] = []
        self.artifacts: list[tuple[Any, str | None]] = []
        self.scalars: list[tuple[Any, Any]] = []
        self.messages: list[str] = []

    def histogram(
        self, histogram: np.ndarray, step: int, *, name: str | None = None
    ) -> None:
        self.histograms.append((np.asarray(histogram), name))

    def artifact(
        self, data: Any, step: int, *, name: str | None = None, **extra: Any
    ) -> None:
        self.artifacts.append((data, name))

    def scalar(self, *args: Any, **kwargs: Any) -> None:
        self.scalars.append((args, kwargs))

    def info(self, msg: str) -> None:
        self.messages.append(msg)


@pytest.fixture
def series_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the harness's series directory at a temp dir."""
    target = tmp_path / "series"
    monkeypatch.setattr(_harness, "SERIES_DIR", target)
    return target


def test_log_series_keeps_every_sample(series_dir: Path) -> None:
    """The full series reaches the histogram, the file, and the artifact."""
    recorder = _RecorderLogger()
    values = [float(i) for i in range(2000)]

    _harness.log_series(recorder, "delay_ms", values)

    assert len(recorder.histograms) == 1, (
        f"expected exactly one histogram event, got "
        f"{len(recorder.histograms)}"
    )
    hist, hist_name = recorder.histograms[0]
    assert hist.size == len(values), (
        f"the histogram event must carry every sample: got {hist.size} "
        f"of {len(values)}"
    )
    assert hist_name == "delay_ms", f"histogram name wrong: {hist_name!r}"

    assert (
        len(recorder.artifacts) == 1
    ), f"expected exactly one artifact event, got {len(recorder.artifacts)}"
    payload, _ = recorder.artifacts[0]
    path = Path(payload["path"])
    assert path.exists(), f"raw series file must exist: {path}"
    assert (
        path.parent == series_dir
    ), f"series file must land in SERIES_DIR, got {path.parent}"
    np.testing.assert_array_equal(
        np.load(path),
        np.asarray(values, dtype=np.float64),
        err_msg="the persisted array must be the verbatim series",
    )


def test_log_series_never_replays_scalars(series_dir: Path) -> None:
    """No per-sample scalar emissions -- that is the W&B flood."""
    recorder = _RecorderLogger()

    _harness.log_series(recorder, "delay_ms", [1.0, 2.0, 3.0])

    assert recorder.scalars == [], (
        f"log_series must not emit per-sample scalars, got "
        f"{len(recorder.scalars)}"
    )


def test_log_delay_statistics_records_full_series(series_dir: Path) -> None:
    """The delay-stats entry point records everything via log_series."""
    recorder = _RecorderLogger()
    delays_s = [0.001 * (i % 10) for i in range(500)]

    _harness.log_delay_statistics(
        recorder,
        title="Test Delays",
        delays=delays_s,
        ranges=[0.001, 0.01],
        metric_name="test_delay_ms",
    )

    assert (
        recorder.scalars == []
    ), "delay statistics must not emit per-sample scalars"
    assert (
        len(recorder.histograms) == 1
    ), f"expected one histogram event, got {len(recorder.histograms)}"
    hist, _ = recorder.histograms[0]
    assert hist.size == len(
        delays_s
    ), f"histogram must carry all {len(delays_s)} samples, got {hist.size}"
    np.testing.assert_allclose(
        hist,
        np.asarray(delays_s) * 1000.0,
        err_msg="delays must be recorded in milliseconds",
    )


@pytest.mark.parametrize(
    "name", ["actuation_myactuator", "actuation_myactuator_benchmark"]
)
def test_can_diagnostics_resolve_channels_instead_of_ports(
    monkeypatch, name
) -> None:
    """Both real diagnostic entry points pass the detected channel to config."""
    module = importlib.import_module(f"tests.hw_diagnostics.myactuator.{name}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            name,
            "--motor",
            "1=0",
            "--seconds",
            "1",
            "--detect-channel",
            "--no-wandb",
        ],
    )
    monkeypatch.setattr(module, "attach_console", lambda: None)
    monkeypatch.setattr(module, "track_current_process", lambda _: None)
    monkeypatch.setattr(module, "attach_wandb", lambda *a, **kw: None)
    monkeypatch.setattr(module.gg, "finish", lambda: None)
    monkeypatch.setattr(
        module,
        "load_local_config",
        lambda *a, **kw: {
            "name": "myactuator",
            "actuator_model": "MyActuator",
            "motor_ids": [1],
        },
    )
    detect_port = MagicMock(
        side_effect=AssertionError("CAN has no serial port")
    )
    monkeypatch.setattr(module.ActuatorMyActuator, "detect_port", detect_port)
    monkeypatch.setattr(
        module.ActuatorMyActuator, "detect_channel", lambda: ["2"]
    )
    actuator = MagicMock()
    make = MagicMock(return_value=actuator)
    monkeypatch.setattr(module, "get_actuator", make)
    run_name = (
        "run_benchmark" if name.endswith("benchmark") else "run_actuation"
    )
    monkeypatch.setattr(module, run_name, lambda *a: None)

    module.main()

    assert (
        make.call_args.args[0].channel == 2
    ), "Detected CAN channel must reach the driver."
    detect_port.assert_not_called()
    actuator.stop.assert_called_once()
    actuator.close.assert_called_once()


@pytest.mark.parametrize(
    "name", ["actuation_myactuator", "actuation_myactuator_benchmark"]
)
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--seconds", "nan"),
        ("--seconds", "-1"),
        ("--rate-hz", "0"),
        ("--rate-hz", "inf"),
    ],
)
def test_bad_diagnostic_timing_is_rejected_before_device_access(
    monkeypatch, name, option, value
) -> None:
    """Bad timing must fail before device discovery or construction."""
    module = importlib.import_module(f"tests.hw_diagnostics.myactuator.{name}")
    monkeypatch.setattr(sys, "argv", [name, "--motor", "1=0", option, value])
    attach = MagicMock()
    monkeypatch.setattr(module, "attach_console", attach)
    with pytest.raises(SystemExit) as result:
        module.main()
    assert result.value.code == 2, "Invalid diagnostic arguments must fail."
    attach.assert_not_called()


@pytest.mark.parametrize("spec", ["1=nan", "1=0:inf", "1=0:1:nan", "1=0:1:2:3"])
def test_motor_spec_rejects_invalid_values(spec) -> None:
    """No malformed sinusoid may reach a hardware control loop."""
    with pytest.raises(argparse.ArgumentTypeError, match=r"finite|at most"):
        _harness.parse_motor_spec(spec)


@pytest.mark.parametrize(
    "name", ["actuation_myactuator", "actuation_myactuator_benchmark"]
)
def test_diagnostics_reject_overspeed_before_sending_commands(name) -> None:
    """Benchmark and actuation must enforce the same sinusoid peak limits."""
    module = importlib.import_module(f"tests.hw_diagnostics.myactuator.{name}")
    actuator = MagicMock()
    actuator.mode = "speed"
    actuator.config = SimpleNamespace(
        motor_ids=(1,), max_actuation_speed=(60.0,)
    )
    specs = [_harness.MotorSpec(1, 50.0, 20.0, 1.0)]
    if name.endswith("benchmark"):
        run = module.run_benchmark
        args = (SimpleNamespace(rate_hz=30.0), actuator, specs)
    else:
        run = module.run_actuation
        args = (specs, actuator, 1.0, 30.0)
    with pytest.raises(ValueError, match="peak speed"):
        run(*args)
    actuator.apply.assert_not_called()


@pytest.mark.parametrize(
    "name", ["actuation_myactuator", "actuation_myactuator_benchmark"]
)
@pytest.mark.parametrize("mode", ["current", "position"])
def test_cli_selects_mode_and_cleans_up(monkeypatch, name, mode):
    """Both CLIs pass the selected mode and always release their actuator."""
    module = importlib.import_module(f"tests.hw_diagnostics.myactuator.{name}")
    argv = [name, "--motor", "1=0", "--seconds", "1", "--no-wandb"]
    argv += ["--mode", mode]
    monkeypatch.setattr("sys.argv", argv)
    for attr in ["attach_console", "track_current_process", "attach_wandb"]:
        monkeypatch.setattr(module, attr, MagicMock())
    monkeypatch.setattr(module.gg, "finish", MagicMock())
    monkeypatch.setattr(
        module,
        "load_local_config",
        lambda *a, **kw: {
            "actuator_model": "MyActuator",
            "motor_ids": [1],
        },
    )
    act = MagicMock()
    factory = MagicMock(return_value=act)
    monkeypatch.setattr(module, "get_actuator", factory)
    run = "run_benchmark" if name.endswith("benchmark") else "run_actuation"
    monkeypatch.setattr(module, run, MagicMock())
    module.main()
    assert factory.call_args.args[0].actuation_mode == mode, (
        "The diagnostic CLI must pass the selected actuation mode to the factory."
    )
    act.stop.assert_called_once()
    act.close.assert_called_once()
