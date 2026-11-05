"""Tests for the demos' full-payload capture flag and timing self-test.

The full-log period wires the camera node's periodic full-payload capture
(the PIV pair + the flow estimate) into both setups; the timing test
runs bounded and judges every publisher's measured cadence against the
configured rates from the run's local goggles log.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

import experiments.viewer_demo.setup_v0.components as v0
import experiments.viewer_demo.setup_v1.components as v1
from experiments.viewer_demo.shared import load_piv_camera_config
from experiments.viewer_demo.shared.component_rates import component_rates
from experiments.viewer_demo.shared.timing_check import (
    check_timing,
    format_report,
    read_timing_series,
)
from experiments.viewer_demo.shared.vision import apply_log_full_s


def _write_log(path: Path, events: list[dict]) -> None:
    """Write a synthetic goggles ``log.jsonl`` (one event per line)."""
    lines = [json.dumps(e) for e in events]
    (path / "log.jsonl").write_text("\n".join(lines) + "\n")


def _metric(series: str, value: float) -> dict:
    """One metric event carrying a single timing sample."""
    return {"kind": "metric", "payload": {series: value}}


def _demo_config(*overrides: str) -> dict[str, Any]:
    """The demo's shipped Hydra config, resolved with the given overrides."""
    with initialize_config_module(
        config_module="experiments.viewer_demo.setup_v0.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict), "the demo config must be a mapping"
    return cast(dict[str, Any], resolved)


# ---- capture wiring ---------------------------------------------------------


def test_vision_config_log_full_s_sets_both_streams() -> None:
    """The capture period applies to the image pair AND the flow stream."""
    config = load_piv_camera_config()
    apply_log_full_s(config, 2.0)
    assert config["log_full_s"] == {
        "image": 2.0,
        "flow": 2.0,
    }, "one period must arm both capture streams"


def test_vision_config_log_full_s_off_by_default() -> None:
    """Without the edit the capture stays disabled entirely."""
    config = load_piv_camera_config()
    assert (
        "log_full_s" not in config
    ), "an absent period must not enable the capture"


def test_v0_components_pass_the_capture_period_to_the_camera() -> None:
    """v0's vision node receives the capture period."""
    configs = {
        c.name: c.config
        for c in v0.build_components(_demo_config("log_full_s=3.0"))
    }
    assert configs[v0.VISION]["log_full_s"] == {
        "image": 3.0,
        "flow": 3.0,
    }, "one period must arm both v0 capture streams"


def test_v1_components_pass_the_capture_period_to_the_camera() -> None:
    """v1's vision node receives the capture period."""
    configs = {c.name: c.config for c in v1.build_components(log_full_s=3.0)}
    assert configs[v1.VISION]["log_full_s"] == {
        "image": 3.0,
        "flow": 3.0,
    }, "one CLI period must arm both v1 capture streams"


def test_v0_publishers_log_their_cadence() -> None:
    """The torque and Maxon nodes log, so their dt_pub series exist.

    The timing self-test reads ``timing/torque/dt_pub_torque_s`` and
    ``timing/maxon/dt_pub_feedback_s`` back from the local log; both are
    emitted only when the node's log flag is on.
    """
    configs = {c.name: c.config for c in v0.build_components(_demo_config())}
    assert (
        configs[v0.TORQUE]["log_torque"] is True
    ), "the torque node must log so its dt_pub series exists"
    assert (
        configs[v0.MAXON]["log_feedback"] is True
    ), "the maxon node must log so its dt_pub series exists"


# ---- expected-timing maps ---------------------------------------------------


def test_v0_expected_timing_covers_every_judged_publisher() -> None:
    """One expected series per v0 publisher, at the configured periods."""
    rates = component_rates(None, {"torque": "torque_sensor", "maxon": "maxon"})
    expected = v0.expected_timing()
    assert expected == {
        "timing/vision/dt_pub_img_s": 1.0 / rates["image"],
        "timing/vision/dt_pub_flow_s": 1.0 / rates["flow"],
        "timing/torque/dt_pub_torque_s": 1.0 / rates["torque"],
        "timing/maxon/dt_pub_feedback_s": 1.0 / rates["maxon"],
    }, "each v0 publisher is judged at its configured period"


def test_v1_expected_timing_follows_the_pipeline_rate() -> None:
    """A ``--topic-hz`` override moves every expected v1 period."""
    expected = v1.expected_timing(topic_hz=100.0)
    assert expected == {
        "timing/vision/dt_pub_img_s": 0.01,
        "timing/vision/dt_pub_flow_s": 0.01,
        "timing/myactuator/dt_pub_feedback_s": 0.01,
    }, "every v1 period follows the pipeline rate"


# ---- the check itself -------------------------------------------------------


def test_check_timing_passes_series_on_their_configured_rate(
    tmp_path: Path,
) -> None:
    """Medians at the configured period with full coverage pass."""
    _write_log(
        tmp_path,
        [_metric("timing/vision/dt_pub_img_s", 0.05) for _ in range(100)],
    )
    verdicts = check_timing(
        tmp_path, {"timing/vision/dt_pub_img_s": 0.05}, run_seconds=5.0
    )
    assert [v.ok for v in verdicts] == [
        True
    ], "a series at its configured rate must pass"
    assert "all series at their configured rates" in format_report(
        verdicts
    ), "the report must state the clean verdict"


def test_check_timing_fails_a_median_off_the_configured_rate(
    tmp_path: Path,
) -> None:
    """A loop that cannot keep up (median above the period) fails."""
    _write_log(
        tmp_path,
        [_metric("timing/vision/dt_pub_img_s", 0.10) for _ in range(100)],
    )
    verdicts = check_timing(
        tmp_path, {"timing/vision/dt_pub_img_s": 0.05}, run_seconds=5.0
    )
    assert not verdicts[0].ok, "a median above the period must fail"
    assert (
        "off the configured" in verdicts[0].note
    ), "the note must name the cadence mismatch"


def test_check_timing_fails_a_missing_series(tmp_path: Path) -> None:
    """A component that never reports its cadence fails, not skips."""
    _write_log(tmp_path, [_metric("timing/other/dt_pub_img_s", 0.05)])
    verdicts = check_timing(
        tmp_path, {"timing/vision/dt_pub_img_s": 0.05}, run_seconds=5.0
    )
    assert not verdicts[0].ok, "an absent series must fail"
    assert verdicts[0].count == 0, "an absent series has no samples"
    assert (
        "missing" in verdicts[0].note
    ), "the note must say the series is missing"


def test_check_timing_fails_a_stalled_publisher(tmp_path: Path) -> None:
    """A clean median with far too few samples still fails (mid-run stall)."""
    _write_log(
        tmp_path,
        [_metric("timing/vision/dt_pub_img_s", 0.05) for _ in range(10)],
    )
    verdicts = check_timing(
        tmp_path, {"timing/vision/dt_pub_img_s": 0.05}, run_seconds=60.0
    )
    assert not verdicts[
        0
    ].ok, "too few samples must fail despite a clean median"
    assert "stalled" in verdicts[0].note, "the note must point at the stall"


def test_read_timing_series_skips_malformed_and_non_metric_lines(
    tmp_path: Path,
) -> None:
    """Only numeric ``timing/`` payloads of metric events are collected."""
    (tmp_path / "log.jsonl").write_text(
        "\n".join(
            [
                "not json",
                json.dumps({"kind": "log", "payload": {"timing/x": 1.0}}),
                json.dumps({"kind": "metric", "payload": "not a dict"}),
                json.dumps({"kind": "metric", "payload": {"timing/x": "s"}}),
                json.dumps({"kind": "metric", "payload": {"timing/x": 0.5}}),
                json.dumps({"kind": "metric", "payload": {"other/y": 0.5}}),
            ]
        )
        + "\n"
    )
    assert read_timing_series(tmp_path) == {
        "timing/x": [0.5]
    }, "only numeric timing metrics may be collected"


def test_read_timing_series_requires_the_log(tmp_path: Path) -> None:
    """A run that left no log is an error, not an empty pass."""
    with pytest.raises(FileNotFoundError):
        read_timing_series(tmp_path)
