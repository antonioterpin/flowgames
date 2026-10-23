"""Multielementwing config validation: defaults, ranges, mode, tare timeout.

The ranges come from ``protocol.py`` (the firmware's argument limits), so a
bad YAML value fails when the config is loaded, before anything is sent to
the setup.
"""

from typing import Any

import pytest

from flowgames.actuation.hw.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.actuation.hw.multielementwing.protocol import (
    MAX_PERIOD_US,
    MAX_STEP_DEG,
    MAX_TARE_SAMPLES,
    MIN_PERIOD_US,
    N_COORDS,
)


def test_defaults_are_valid() -> None:
    """The defaults build a config in position mode."""
    cfg = ActuatorConfigMultiElementWing()
    assert (
        cfg.actuation_mode == "position"
    ), "The setup takes absolute poses only, so the default mode is position"


def test_the_default_model_is_the_multielementwing() -> None:
    """A config built without ``actuator_model`` names the multielementwing."""
    cfg = ActuatorConfigMultiElementWing()
    assert (
        cfg.actuator_model == "MultiElementWing"
    ), f"The default model must be MultiElementWing, got {cfg.actuator_model}"


def test_limits_from_the_protocol_are_accepted() -> None:
    """Every firmware limit itself is a valid value (the ranges are closed)."""
    for period_us in (MIN_PERIOD_US, MAX_PERIOD_US):
        cfg = ActuatorConfigMultiElementWing(
            period_us=period_us, feedback_stale_after_s=5.0
        )
        assert (
            cfg.period_us == period_us
        ), "A period at the firmware's limit must be accepted"
    cfg = ActuatorConfigMultiElementWing(
        max_step_deg=MAX_STEP_DEG,
        move_to_step_deg=MAX_STEP_DEG,
        tare_samples=MAX_TARE_SAMPLES,
    )
    assert (
        cfg.tare_samples == MAX_TARE_SAMPLES
    ), "The largest sample count the firmware takes must be accepted"


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("port", "", "port"),
        ("port", 3, "port"),
        ("period_us", MIN_PERIOD_US - 1, "period_us"),
        ("period_us", MAX_PERIOD_US + 1, "period_us"),
        ("period_us", 20_000.0, "period_us"),
        ("period_us", True, "period_us"),
        ("max_step_deg", 0.0, "max_step_deg"),
        ("max_step_deg", MAX_STEP_DEG + 0.1, "max_step_deg"),
        ("max_step_deg", float("nan"), "max_step_deg"),
        ("watchdog_ms", 0, "watchdog_ms"),
        ("watchdog_ms", 2**32, "watchdog_ms"),
        ("move_to_step_deg", -1.0, "move_to_step_deg"),
        ("move_to_step_deg", MAX_STEP_DEG + 0.1, "move_to_step_deg"),
        ("move_to_step_delay_ms", -1, "move_to_step_delay_ms"),
        ("move_to_step_delay_ms", 0x10000, "move_to_step_delay_ms"),
        ("reply_timeout_s", 0.0, "reply_timeout_s"),
        ("wait_timeout_s", -1.0, "wait_timeout_s"),
        ("wait_timeout_s", float("inf"), "wait_timeout_s"),
        ("feedback_stale_after_s", 0.0, "feedback_stale_after_s"),
        ("feedback_stale_after_s", 0.02, "feedback_stale_after_s"),
        ("tare_on_start", 1, "tare_on_start"),
        ("tare_samples", 0, "tare_samples"),
        ("tare_samples", MAX_TARE_SAMPLES + 1, "tare_samples"),
        ("home_pose", [0.5] * 11, "home_pose"),
        ("home_pose", [0.5] * 11 + [1.1], "home_pose"),
        ("home_pose", [-0.1] + [0.5] * 11, "home_pose"),
        ("home_pose", [float("nan")] + [0.5] * 11, "home_pose"),
        ("home_pose", [True] + [0.5] * 11, "home_pose"),
        ("home_pose", 0.5, "home_pose"),
        ("coord_min", [0.0] * 11, "coord_min"),
        ("coord_min", [-0.1] + [0.0] * 11, "coord_min"),
        ("coord_min", [float("nan")] + [0.0] * 11, "coord_min"),
        ("coord_max", [1.0] * 11 + [1.1], "coord_max"),
        ("coord_max", [False] + [1.0] * 11, "coord_max"),
        ("tare_settle_s", -0.1, "tare_settle_s"),
        ("tare_settle_s", float("nan"), "tare_settle_s"),
        ("tare_settle_s", True, "tare_settle_s"),
    ],
)
def test_rejects_invalid_value(field: str, value: Any, match: str) -> None:
    """Each field rejects a value the driver or firmware cannot use."""
    with pytest.raises(ValueError, match=match):
        ActuatorConfigMultiElementWing(**{field: value})


def test_home_pose_from_a_yaml_list_is_accepted() -> None:
    """A home pose given as a YAML list loads as an immutable tuple."""
    pose = [0.0] * 6 + [1.0] * 6
    cfg = ActuatorConfigMultiElementWing(
        home_pose=pose  # type: ignore[arg-type]
    )
    assert cfg.home_pose == tuple(
        pose
    ), "A list of 12 coordinates in [0, 1] must load as the home pose"


def test_default_bands_are_the_whole_range() -> None:
    """Without bands every coordinate spans the firmware's [0, 1]."""
    cfg = ActuatorConfigMultiElementWing()
    assert (
        cfg.coord_min == (0.0,) * N_COORDS
    ), "The default lower band ends must be 0"
    assert (
        cfg.coord_max == (1.0,) * N_COORDS
    ), "The default upper band ends must be 1"


def test_band_with_min_above_max_is_rejected() -> None:
    """coord_min above coord_max names the coordinate and fails at load."""
    coord_min = [0.0] * N_COORDS
    coord_min[4] = 0.7
    coord_max = [1.0] * N_COORDS
    coord_max[4] = 0.6
    with pytest.raises(ValueError, match="coordinate 4"):
        ActuatorConfigMultiElementWing(
            coord_min=coord_min,  # type: ignore[arg-type]
            coord_max=coord_max,  # type: ignore[arg-type]
        )


def test_home_pose_outside_its_band_is_rejected() -> None:
    """A home pose must lie inside the band of every coordinate."""
    coord_max = [1.0] * N_COORDS
    coord_max[1] = 0.4
    with pytest.raises(ValueError, match="home_pose"):
        ActuatorConfigMultiElementWing(
            home_pose=[0.5] * N_COORDS,  # type: ignore[arg-type]
            coord_max=coord_max,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("mode", ["speed", "current"])
def test_rejects_non_position_mode(mode: str) -> None:
    """The setup takes poses only: speed and current mode fail at load."""
    with pytest.raises(ValueError, match="position"):
        ActuatorConfigMultiElementWing(
            actuation_mode=mode  # type: ignore[arg-type]
        )


def test_base_validation_still_runs() -> None:
    """The fields of ``ActuatorConfig`` are still checked."""
    with pytest.raises(ValueError, match="max_attempts"):
        ActuatorConfigMultiElementWing(max_attempts=0)


def test_tare_timeout_scales_with_samples() -> None:
    """The TARE timeout covers the ADC time and grows with the sample count.

    The firmware reads 4 channels per sample at 500 SPS, so 500 samples
    take about 4 s; the timeout must be longer than that for any count.
    """
    short = ActuatorConfigMultiElementWing(tare_samples=500)
    long = ActuatorConfigMultiElementWing(tare_samples=5000)
    assert (
        short.tare_timeout_s > 500 * 4 / 500
    ), "The TARE timeout must leave a margin over the measured 4 s"
    assert (
        long.tare_timeout_s > 5000 * 4 / 500
    ), "A 5000-sample TARE (~40 s) must not time out"
    assert (
        long.tare_timeout_s > short.tare_timeout_s
    ), "More tare samples must give a longer timeout"
