"""Tests for the foil_force law: the simulated foil's shape to lift and drag.

The simulated KSTX06plus pushes the foil's shape to the channel; this law
turns it into the load cell's reading, ``[lift, drag]`` in mN. These tests
pin the arithmetic with a model of fixed coefficients, so every answer is
exact: force = coefficient x 1/2 rho U^2 x span x chord, with lift's sign
and each channel's gain applied; the Reynolds number from each pose's
chord; the neutral foil before the twin's first push; no new computation
while the foil is still. They pin how it fails: a missing or bad setting,
or a missing NeuralFoil, is logged once and gives no forces; a model that
raises keeps the last forces, since a law that raises would kill the
channel's tick. Outside the channel, ``shape_forces`` gives one shape's
forces with the law's very numbers, plus the model's confidence, and
raises rather than logs, for an offline search that must stop on a bad
setting. And with NeuralFoil installed (the ``sim-foil`` extra), they pin
its answers on the foil's own shapes: bending every joint the positive way
in FlowGames' frame gives positive lift.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.sim.kstx06plus.foil import foil_shape
from flowgames.sim_water_channel import foil_force
from flowgames.sim_water_channel.foil_force import foil_force_law, shape_forces

_KEY = "foil"
_TOPIC = "loadcell"

# The constant model's coefficients, and the forces they give for the
# neutral foil (chord 0.125 m, span 0.086 m) at 0.2 m/s: q = 1/2 x 998.2 x
# 0.2^2 = 19.964 Pa, S = 0.086 x 0.125 = 0.01075 m^2.
_CL, _CD = 0.5, 0.05
_LIFT_MN = 0.5 * 19.964 * 0.01075 * 1000.0
_DRAG_MN = 0.05 * 19.964 * 0.01075 * 1000.0


def _payload(angles_deg: Sequence[float] = (0.0,) * 7) -> dict[str, Any]:
    """What the twin pushes for these joint angles."""
    shape = foil_shape(angles_deg)
    return {
        "joint_angles_deg": list(angles_deg),
        "chord_m": shape.chord_m,
        "span_m": shape.span_m,
        "coordinates": shape.coordinates.tolist(),
    }


def _params(**overrides: Any) -> dict[str, Any]:
    """The law's settings with the constant model, with overrides."""
    params: dict[str, Any] = {
        "actuator_key": _KEY,
        "water_speed_m_s": 0.2,
        "aero_model": "constant",
        "cl": _CL,
        "cd": _CD,
    }
    params.update(overrides)
    return {key: value for key, value in params.items() if value is not None}


def _tick(
    params: dict[str, Any],
    actuators: dict[str, Any],
    state: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """One channel tick: the law's reading for the load cell, and its state."""
    sensors, new_state = foil_force_law(
        params, actuators, {_TOPIC: None}, state if state is not None else {}
    )
    assert set(sensors) == {
        _TOPIC
    }, f"The law must return exactly its topic, got {set(sensors)}"
    return sensors[_TOPIC], new_state


class _RecordingModel:
    """A coefficient model that records what it is given."""

    def __init__(self, confidence: float = 1.0) -> None:
        """Answer CL 0.5, CD 0.05 with the given confidence."""
        self.calls: list[tuple[np.ndarray, float]] = []
        self.confidence = confidence

    def __call__(
        self, coordinates: np.ndarray, reynolds: float
    ) -> tuple[float, float, float]:
        """Record the shape and Reynolds number, then answer."""
        self.calls.append((np.asarray(coordinates), reynolds))
        return _CL, _CD, self.confidence


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The law's logger, replaced by a recorder."""
    recorder = MagicMock()
    monkeypatch.setattr(foil_force, "logger", recorder)
    return recorder


@pytest.fixture
def recording(monkeypatch: pytest.MonkeyPatch) -> _RecordingModel:
    """A recording model, registered as aero_model 'record'."""
    model = _RecordingModel()
    monkeypatch.setitem(foil_force.AERO_MODELS, "record", lambda _p: model)
    return model


def _logged(recorder: MagicMock, level: str) -> str:
    """Everything the law logged at one level, joined."""
    return " ".join(
        str(call.args[0]) for call in getattr(recorder, level).call_args_list
    )


# --------------------------------------------------------------------- #
# The arithmetic
# --------------------------------------------------------------------- #
def test_force_is_the_coefficient_times_dynamic_pressure_and_area() -> None:
    """Neutral foil, 0.2 m/s, CL 0.5 and CD 0.05: 107.3 mN and 10.73 mN."""
    forces, _ = _tick(_params(), {_KEY: _payload()})

    assert forces == pytest.approx(
        [_LIFT_MN, _DRAG_MN]
    ), f"F = C x 1/2 rho U^2 x span x chord, in mN, got {forces}"


def test_the_area_is_the_span_times_each_poses_chord() -> None:
    """A pose with a 100 mm chord has 0.8 times the neutral foil's area."""
    payload = _payload() | {"chord_m": 0.1}

    forces, _ = _tick(_params(), {_KEY: payload})

    assert forces == pytest.approx(
        [0.8 * _LIFT_MN, 0.8 * _DRAG_MN]
    ), f"The area must follow the pose's chord, got {forces}"


def test_the_water_speed_enters_squared() -> None:
    """Twice the speed, four times the force."""
    forces, _ = _tick(_params(water_speed_m_s=0.4), {_KEY: _payload()})

    assert forces == pytest.approx(
        [4 * _LIFT_MN, 4 * _DRAG_MN]
    ), f"Force goes with the dynamic pressure, U^2, got {forces}"


def test_lifts_sign_and_each_channels_gain_apply() -> None:
    """lift_sign flips lift only; lift_gain and drag_gain scale each."""
    params = _params(lift_sign=-1, lift_gain=2.0, drag_gain=3.0)

    forces, _ = _tick(params, {_KEY: _payload()})

    assert forces == pytest.approx(
        [-2 * _LIFT_MN, 3 * _DRAG_MN]
    ), f"Sign and gains must apply per channel, got {forces}"


def test_the_topic_is_a_setting() -> None:
    """The forces go out under the topic the experiment's sensor reads."""
    sensors, _ = foil_force_law(
        _params(topic="forces"), {_KEY: _payload()}, {"forces": None}, {}
    )

    assert sensors["forces"] == pytest.approx(
        [_LIFT_MN, _DRAG_MN]
    ), f"The forces must go out under 'forces', got {sensors}"


# --------------------------------------------------------------------- #
# What the model is given
# --------------------------------------------------------------------- #
def test_the_model_gets_the_shape_and_the_reynolds_number_of_its_chord(
    recording: _RecordingModel,
) -> None:
    """Re = U x chord / nu, with water's nu = 1.004e-6 m^2/s."""
    payload = _payload((1.0, 2.0, 0.0, -1.0, 0.0, 1.0, 0.0))

    _tick(_params(aero_model="record"), {_KEY: payload})

    ((coordinates, reynolds),) = recording.calls
    assert reynolds == pytest.approx(
        0.2 * payload["chord_m"] / 1.004e-6
    ), f"Re must come from the pose's chord, got {reynolds}"
    assert np.array_equal(
        coordinates, np.array(payload["coordinates"])
    ), "The model must get the pushed coordinates"


@pytest.mark.parametrize(
    "actuators", [{}, {_KEY: None}], ids=["nothing-pushed", "none-pushed"]
)
def test_before_the_first_push_the_neutral_foil_is_used(
    recording: _RecordingModel, actuators: dict[str, Any]
) -> None:
    """The load cell reads the neutral foil's forces from the first tick.

    Its startup waits for a first reading, so it must not depend on which
    process starts first.
    """
    forces, _ = _tick(_params(aero_model="record"), actuators)

    ((coordinates, reynolds),) = recording.calls
    assert np.array_equal(
        coordinates, foil_shape([0.0] * 7).coordinates
    ), "The neutral foil's shape must be used"
    assert reynolds == pytest.approx(
        0.2 * 0.125 / 1.004e-6
    ), "With the neutral foil's 125 mm chord"
    assert forces is not None, "There must be forces from the first tick"


def test_a_still_foil_is_not_computed_again(
    recording: _RecordingModel,
) -> None:
    """The same shape gives the same forces without calling the model."""
    params = _params(aero_model="record")
    still = {_KEY: _payload()}

    first, state = _tick(params, still)
    again, state = _tick(params, still, state)
    _tick(params, {_KEY: _payload((1.0,) * 7)}, state)

    assert again == first, "A still foil keeps its forces"
    assert len(recording.calls) == 2, (
        "The model runs once per new shape, not per tick, got"
        f" {len(recording.calls)} calls"
    )


# --------------------------------------------------------------------- #
# Failing without killing the channel's tick
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        ({"water_speed_m_s": None}, "water_speed_m_s"),
        ({"water_speed_m_s": 0.0}, "water_speed_m_s"),
        ({"actuator_key": None}, "actuator_key"),
        ({"lift_sign": 2}, "lift_sign"),
        ({"drag_gain": -1.0}, "drag_gain"),
        ({"aero_model": "xfoil"}, "xfoil"),
        ({"cl": None}, "cl"),
    ],
    ids=[
        "no-speed",
        "zero-speed",
        "no-actuator",
        "bad-sign",
        "negative-gain",
        "unknown-model",
        "constant-without-cl",
    ],
)
def test_a_missing_or_bad_setting_is_logged_and_gives_no_forces(
    logger: MagicMock, overrides: dict[str, Any], named: str
) -> None:
    """No forces, and an error naming the setting, rather than a raise."""
    forces, _ = _tick(_params(**overrides), {_KEY: _payload()})

    assert forces is None, f"A bad setting gives no forces, got {forces}"
    assert named in _logged(
        logger, "error"
    ), f"The error must name {named!r}, got {_logged(logger, 'error')!r}"


def test_an_error_is_logged_once_not_every_tick(logger: MagicMock) -> None:
    """The channel ticks at up to 100 Hz: one line, not a flood."""
    params, state = _params(water_speed_m_s=None), {}

    for _ in range(3):
        _, state = _tick(params, {_KEY: _payload()}, state)

    assert (
        logger.error.call_count == 1
    ), f"The same error must be logged once, got {logger.error.call_count}"


def test_without_neuralfoil_the_law_says_how_to_install_it(
    logger: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NeuralFoil is the optional extra sim-foil; its absence is said."""
    monkeypatch.setitem(sys.modules, "neuralfoil", None)

    forces, _ = _tick(
        _params(aero_model="neuralfoil", cl=None, cd=None), {_KEY: _payload()}
    )

    assert forces is None, "Without NeuralFoil there are no forces"
    assert "uv sync --extra sim-foil" in _logged(
        logger, "error"
    ), f"The error must say how to install it: {_logged(logger, 'error')!r}"


def test_a_model_that_raises_keeps_the_last_forces(
    logger: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed shape is logged; the load cell keeps reading the last one."""
    answers: list[Any] = [(_CL, _CD, 1.0), RuntimeError("NeuralFoil failed")]

    def model(_coordinates: np.ndarray, _reynolds: float) -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setitem(foil_force.AERO_MODELS, "flaky", lambda _p: model)
    params = _params(aero_model="flaky")

    first, state = _tick(params, {_KEY: _payload()})
    after, _ = _tick(params, {_KEY: _payload((1.0,) * 7)}, state)

    assert after == first, "The last forces must stay after a failure"
    assert "NeuralFoil failed" in _logged(
        logger, "error"
    ), "The failure must be logged"


def test_low_confidence_is_logged_at_most_once_a_second(
    logger: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NeuralFoil's confidence below 0.5 is said, without a flood."""
    model = _RecordingModel(confidence=0.2)
    monkeypatch.setitem(foil_force.AERO_MODELS, "unsure", lambda _p: model)
    times = iter([0.0, 0.5, 1.2])
    monkeypatch.setattr(foil_force.time, "monotonic", lambda: next(times))
    params, state = _params(aero_model="unsure"), {}

    for angle in (1.0, 2.0, 3.0):
        _, state = _tick(params, {_KEY: _payload((angle,) * 7)}, state)

    assert logger.warning.call_count == 2, (
        "Three low-confidence shapes in 1.2 s must log twice, got"
        f" {logger.warning.call_count}"
    )
    assert "confidence 0.20" in _logged(logger, "warning"), _logged(
        logger, "warning"
    )


# --------------------------------------------------------------------- #
# One shape's forces, outside the channel
# --------------------------------------------------------------------- #
@pytest.mark.usefixtures("logger")  # the law warns of the low confidence
def test_shape_forces_are_the_laws_with_the_models_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An offline search scores a shape exactly as a run's channel does.

    The same settings and shape give the same lift and drag as a tick of
    the law, sign and gains included, and the model's confidence besides.
    """
    model = _RecordingModel(confidence=0.7)
    monkeypatch.setitem(foil_force.AERO_MODELS, "unsure", lambda _p: model)
    params = _params(
        aero_model="unsure", lift_sign=-1, lift_gain=2.0, drag_gain=3.0
    )
    payload = _payload((1.0, 2.0, 0.0, -1.0, 0.0, 1.0, 0.0))

    forces = shape_forces(params, payload)
    from_law, _ = _tick(params, {_KEY: payload})

    assert [forces.lift_mn, forces.drag_mn] == from_law, (
        f"The law's very numbers, {from_law}, got"
        f" {[forces.lift_mn, forces.drag_mn]}"
    )
    assert (
        forces.confidence == 0.7
    ), f"The model's confidence must come with them, got {forces.confidence}"


@pytest.mark.parametrize(
    ("overrides", "payload", "named"),
    [
        ({"water_speed_m_s": None}, _payload(), "water_speed_m_s"),
        ({"aero_model": "xfoil"}, _payload(), "xfoil"),
        ({}, {"chord_m": 0.1}, "foil shape"),
    ],
    ids=["no-speed", "unknown-model", "not-a-shape"],
)
def test_shape_forces_raise_rather_than_log(
    logger: MagicMock,
    overrides: dict[str, Any],
    payload: dict[str, Any],
    named: str,
) -> None:
    """Outside the channel a bad setting or shape is an error to stop on."""
    with pytest.raises(ValueError, match=named):
        shape_forces(_params(**overrides), payload)

    assert (
        not logger.error.called
    ), "The caller handles the error; nothing is logged"


def test_shape_forces_raise_on_a_non_finite_coefficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model answering NaN must not score a shape."""

    def model(_coordinates: np.ndarray, _reynolds: float) -> Any:
        return float("nan"), _CD, 1.0

    monkeypatch.setitem(foil_force.AERO_MODELS, "broken", lambda _p: model)

    with pytest.raises(ValueError, match="CL nan"):
        shape_forces(_params(aero_model="broken"), _payload())


# --------------------------------------------------------------------- #
# NeuralFoil itself
# --------------------------------------------------------------------- #
def test_neuralfoil_on_the_foils_own_shapes() -> None:
    """Bending every joint the positive way gives positive lift.

    At 0.2 m/s with NeuralFoil's defaults (alpha 0, n_crit 9, xxxlarge):
    the neutral foil gives almost no lift and a few mN of drag; every joint
    at +3 deg lifts, every joint at -3 deg pushes down.
    """
    pytest.importorskip("neuralfoil")
    params = _params(aero_model=None, cl=None, cd=None)

    neutral, _ = _tick(params, {_KEY: _payload()})
    up, _ = _tick(params, {_KEY: _payload((3.0,) * 7)})
    down, _ = _tick(params, {_KEY: _payload((-3.0,) * 7)})

    assert abs(neutral[0]) < 5.0, f"Neutral lift must be small, got {neutral}"
    assert 5.0 < neutral[1] < 15.0, f"Neutral drag is a few mN, got {neutral}"
    assert up[0] > 50.0, f"+3 deg on every joint must lift, got {up}"
    assert down[0] < -50.0, f"-3 deg on every joint must push down, got {down}"
