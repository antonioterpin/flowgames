"""Cross-backend actuator config validation.

Guards that every concrete config chains the base ActuatorConfig
validation from its own ``__post_init__``, which a subclass silently
bypasses unless it calls up, and that the Maxon config rejects an
out-of-range value itself rather than leaving it to fail on the bench.
"""

import pytest

from flowgames.actuation.hw.apisqueen.config import ActuatorConfigApisqueen
from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.hw.maxon.config import ActuatorConfigMaxon
from flowgames.actuation.hw.multielementwing.config import (
    ActuatorConfigMultielementwing,
)
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator


def _kwargs(model: str) -> dict:
    base: dict[str, object] = {"name": "act", "actuator_model": model}
    if model == "MyActuator":
        base["motor_ids"] = (1,)
    if model == "KSTX06plus":
        base["joint_nodes"] = (101,)
        base["joint_signs"] = (1,)
    return base


@pytest.mark.parametrize(
    ("cls", "model"),
    [
        (ActuatorConfigApisqueen, "Apisqueen"),
        (ActuatorConfigMaxon, "Maxon"),
        (ActuatorConfigMyActuator, "MyActuator"),
        (ActuatorConfigKstx06Plus, "KSTX06plus"),
        (ActuatorConfigMultielementwing, "Multielementwing"),
    ],
)
def test_subclass_config_runs_base_validation(cls: type, model: str) -> None:
    """Every subclass __post_init__ must chain super().__post_init__().

    max_attempts is a base-class field; a subclass that forgot to call
    super() would accept max_attempts=0 (invalid) silently.
    """
    with pytest.raises(ValueError, match="max_attempts"):
        cls(max_attempts=0, **_kwargs(model))


@pytest.mark.parametrize(
    ("cls", "model"),
    [
        (ActuatorConfigApisqueen, "Apisqueen"),
        (ActuatorConfigMaxon, "Maxon"),
        (ActuatorConfigMyActuator, "MyActuator"),
        (ActuatorConfigKstx06Plus, "KSTX06plus"),
        (ActuatorConfigMultielementwing, "Multielementwing"),
    ],
)
def test_subclass_config_rejects_unknown_actuator_model(
    cls: type, model: str
) -> None:
    """Base validation (model whitelist) is enforced via super()."""
    kw = _kwargs(model)
    kw["actuator_model"] = "NotAModel"
    with pytest.raises(ValueError, match="Unsupported actuator model"):
        cls(**kw)


@pytest.mark.parametrize(
    ("pos_min", "pos_max"),
    [(-5.0, 10.0), (0.0, 1.5), (-0.1, 1.0), (0.5, 0.5), (0.8, 0.2)],
)
def test_maxon_rejects_position_bounds_outside_unit_interval(
    pos_min: float, pos_max: float
) -> None:
    """ActuatorMaxon requires 0 <= position_min < position_max <= 1."""
    with pytest.raises(ValueError, match="position_min"):
        ActuatorConfigMaxon(
            name="m",
            actuator_model="Maxon",
            position_min=pos_min,
            position_max=pos_max,
        )


def test_maxon_accepts_valid_position_bounds() -> None:
    """A valid unit-interval position range constructs cleanly."""
    cfg = ActuatorConfigMaxon(
        name="m",
        actuator_model="Maxon",
        position_min=0.1,
        position_max=0.9,
    )
    assert (
        cfg.position_min == 0.1
    ), f"position_min not stored: {cfg.position_min}"
    assert (
        cfg.position_max == 0.9
    ), f"position_max not stored: {cfg.position_max}"


@pytest.mark.parametrize("counts", [0, -1, 2.5])
def test_maxon_rejects_bad_counts_per_rev(counts: object) -> None:
    """counts_per_rev is a divisor in _get_position; 0 -> ZeroDivision."""
    with pytest.raises(ValueError, match="counts_per_rev"):
        ActuatorConfigMaxon(
            name="m",
            actuator_model="Maxon",
            counts_per_rev=counts,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("timeout", [0, -1.0])
def test_maxon_rejects_non_positive_timeout(timeout: float) -> None:
    """Timeout feeds a @timeout(...) decorator; <=0 is a footgun."""
    with pytest.raises(ValueError, match="timeout"):
        ActuatorConfigMaxon(
            name="m",
            actuator_model="Maxon",
            timeout=timeout,
        )


def test_maxon_rejects_non_bool_use_real_position_mode() -> None:
    """use_real_position_mode must be a real boolean."""
    with pytest.raises(ValueError, match="use_real_position_mode"):
        ActuatorConfigMaxon(
            name="m",
            actuator_model="Maxon",
            use_real_position_mode="yes",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("speed", [0.5, 0.25, 0.0])
def test_maxon_rejects_sub_one_rpm_max_speed(speed: float) -> None:
    """EPOS speed control is integer-RPM: <1 RPM silently floors to 0.

    The dev-era base default was 0.25, so a stale YAML carrying it must
    fail loudly rather than no-op all motion.
    """
    with pytest.raises(ValueError, match="max_actuation_speed"):
        ActuatorConfigMaxon(
            name="m",
            actuator_model="Maxon",
            max_actuation_speed=speed,
        )


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_maxon_rejects_non_positive_wait_timeout(value: float) -> None:
    """wait_timeout_s bounds apply(wait=True); must be positive."""
    with pytest.raises(ValueError, match="wait_timeout_s"):
        ActuatorConfigMaxon(
            name="m",
            actuator_model="Maxon",
            wait_timeout_s=value,
        )
