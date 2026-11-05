"""The foil_force law: the simulated foil's shape to lift and drag.

The simulated KSTX06plus pushes the foil's shape to the channel under its
name: ``{joint_angles_deg, chord_m, span_m, coordinates}``, the coordinates
at unit chord. On every tick this law turns the latest shape into the load
cell's reading, ``[lift, drag]`` in mN:

- Re = U x chord / nu, with water's nu = 1.004e-6 m^2/s;
- the coefficients CL and CD from a model: NeuralFoil (the ``sim-foil``
  extra) at alpha 0, since the foil's tilt is in its coordinates, which
  are never rotated; or fixed coefficients, for tests and for runs
  without the extra;
- force = C x 1/2 rho U^2 x span x chord, with rho = 998.2 kg/m^3, then
  lift's sign and each channel's gain.

Before the twin's first push it uses the neutral foil, and it calls the
model only when the shape changes. It never raises: a law that raises
kills the channel's tick thread, so a bad setting or a missing NeuralFoil
is logged once and gives no forces, and a model that fails keeps the last
forces.

For calibration and tests, :func:`shape_forces` computes lift, drag and
model confidence directly from joint angles and simulation settings. It
raises an exception if the settings are invalid or the model fails.
Experiment searches instead read the simulated load cell through the
environment, just as they read the physical load cell on hardware.

Settings (``sim_params``): ``actuator_key`` (the twin's name) and
``water_speed_m_s`` are required; ``aero_model`` (``"neuralfoil"`` by
default, or ``"constant"`` with ``cl`` and ``cd``), ``topic``
(``"loadcell"``), ``lift_sign`` (+1), ``lift_gain`` and ``drag_gain``
(1.0), and NeuralFoil's ``n_crit`` (9) and ``model_size`` (``"xxxlarge"``)
are optional.
"""

from __future__ import annotations

import functools
import importlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import goggles as gg
import numpy as np

from flowgames.actuation.sim.kstx06plus.foil import foil_shape

TOPIC = "loadcell"
WATER_DENSITY_KG_M3 = 998.2
WATER_VISCOSITY_M2_S = 1.004e-6

# NeuralFoil's confidence below which the forces are said to be doubtful,
# and how often that is said at most.
_CONFIDENCE_WARNING = 0.5
_WARNING_PERIOD_S = 1.0

# Where the law keeps its memory between ticks, in the channel's state.
_STATE_KEY = "foil_force"

CoefficientModel = Callable[[np.ndarray, float], tuple[float, float, float]]
"""Coordinates at unit chord and a Reynolds number to CL, CD, confidence."""

# The shape a tick works on: chord in m, span in m, the coordinates.
_Shape = tuple[float, float, list[list[float]]]

logger = gg.get_logger(
    "flowgames.sim.foil_force", scope="flowgames.sim.foil_force"
)


def _constant_model(sim_params: dict[str, Any]) -> CoefficientModel:
    """Fixed coefficients, ``cl`` and ``cd``, whatever the shape.

    Raises:
        ValueError: If ``cl`` or ``cd`` is missing or not a finite number.
    """
    try:
        lift_coefficient = float(sim_params["cl"])
        drag_coefficient = float(sim_params["cd"])
    except (KeyError, TypeError, ValueError):
        lift_coefficient = drag_coefficient = math.nan
    if not (
        math.isfinite(lift_coefficient) and math.isfinite(drag_coefficient)
    ):
        raise ValueError(
            "The constant aero_model needs cl and cd, the lift and drag "
            f"coefficients, as numbers; got cl {sim_params.get('cl')!r} and "
            f"cd {sim_params.get('cd')!r}."
        )

    def model(
        _coordinates: np.ndarray, _reynolds: float
    ) -> tuple[float, float, float]:
        return lift_coefficient, drag_coefficient, 1.0

    return model


def _neuralfoil_model(sim_params: dict[str, Any]) -> CoefficientModel:
    """NeuralFoil at alpha 0.

    Raises:
        ImportError: If NeuralFoil, the ``sim-foil`` extra, is not
            installed.
    """
    try:
        # An optional extra, so imported only when this model is chosen.
        neuralfoil = importlib.import_module("neuralfoil")
    except ImportError as error:
        raise ImportError(
            "NeuralFoil is not installed: it is the optional extra sim-foil. "
            "Install it with `uv sync --extra sim-foil`."
        ) from error
    n_crit = float(sim_params.get("n_crit", 9.0))
    model_size = str(sim_params.get("model_size", "xxxlarge"))

    def model(
        coordinates: np.ndarray, reynolds: float
    ) -> tuple[float, float, float]:
        aero = neuralfoil.get_aero_from_coordinates(
            coordinates=coordinates,
            alpha=0.0,
            Re=reynolds,
            n_crit=n_crit,
            model_size=model_size,
        )
        return (
            float(np.squeeze(aero["CL"])),
            float(np.squeeze(aero["CD"])),
            float(np.squeeze(aero["analysis_confidence"])),
        )

    return model


AERO_MODELS: dict[str, Callable[[dict[str, Any]], CoefficientModel]] = {
    "neuralfoil": _neuralfoil_model,
    "constant": _constant_model,
}


@dataclass(frozen=True)
class _Settings:
    """The law's settings, checked."""

    actuator_key: str
    water_speed_m_s: float
    lift_sign: int
    lift_gain: float
    drag_gain: float
    model: CoefficientModel


def _positive(sim_params: dict[str, Any], name: str, default: float) -> float:
    """A setting that must be a positive finite number.

    Raises:
        ValueError: If it is not.
    """
    value = sim_params.get(name, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive number, got {value!r}.")
    return float(value)


def _settings(sim_params: dict[str, Any]) -> _Settings:
    """Check the law's settings.

    Raises:
        ValueError: If a setting is missing or wrong.
        ImportError: If the model's package is not installed.
    """
    actuator_key = sim_params.get("actuator_key")
    if not actuator_key:
        raise ValueError(
            "foil_force needs actuator_key: the name the simulated "
            "KSTX06plus pushes its shape under."
        )
    if "water_speed_m_s" not in sim_params:
        raise ValueError(
            "foil_force needs water_speed_m_s, the water speed in m/s; it "
            "has no default."
        )
    lift_sign = sim_params.get("lift_sign", 1)
    if lift_sign not in (1, -1) or isinstance(lift_sign, bool):
        raise ValueError(f"lift_sign must be +1 or -1, got {lift_sign!r}.")
    name = str(sim_params.get("aero_model", "neuralfoil"))
    if name not in AERO_MODELS:
        raise ValueError(
            f"Unknown aero_model {name!r}; available: {sorted(AERO_MODELS)}."
        )
    return _Settings(
        actuator_key=str(actuator_key),
        water_speed_m_s=_positive(sim_params, "water_speed_m_s", 0.0),
        lift_sign=int(lift_sign),
        lift_gain=_positive(sim_params, "lift_gain", 1.0),
        drag_gain=_positive(sim_params, "drag_gain", 1.0),
        model=AERO_MODELS[name](sim_params),
    )


@functools.cache
def _neutral_shape() -> _Shape:
    """The neutral foil, the twin's shape before its first push."""
    shape = foil_shape([0.0] * 7)
    return (shape.chord_m, shape.span_m, shape.coordinates.tolist())


def _shape(payload: Any) -> _Shape:
    """The shape the twin pushed, or the neutral foil before it has.

    Raises:
        ValueError: If the push is not a foil shape.
    """
    if payload is None:
        return _neutral_shape()
    try:
        return (
            float(payload["chord_m"]),
            float(payload["span_m"]),
            list(payload["coordinates"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "The actuator pushed no foil shape: foil_force needs chord_m, "
            f"span_m and coordinates, got {payload!r:.80}."
        ) from error


def _forces(settings: _Settings, shape: _Shape) -> tuple[list[float], float]:
    """Lift and drag in mN for one shape, and the model's confidence.

    Raises:
        ValueError: If the model gives a non-finite coefficient.
    """
    chord, span, coordinates = shape
    speed = settings.water_speed_m_s
    cl, cd, confidence = settings.model(
        np.asarray(coordinates, dtype=float),
        speed * chord / WATER_VISCOSITY_M2_S,
    )
    if not (math.isfinite(cl) and math.isfinite(cd)):
        raise ValueError(f"the model gave CL {cl} and CD {cd}")
    force_n = 0.5 * WATER_DENSITY_KG_M3 * speed**2 * span * chord
    lift = settings.lift_gain * settings.lift_sign * cl * force_n * 1000.0
    drag = settings.drag_gain * cd * force_n * 1000.0
    return [lift, drag], confidence


@dataclass(frozen=True)
class ShapeForces:
    """One shape's forces, and how sure the model is of them.

    Attributes:
        lift_mn: Lift, mN, with lift's sign and gain applied.
        drag_mn: Drag, mN, with drag's gain applied.
        confidence: The model's confidence, 0 to 1: NeuralFoil's analysis
            confidence, or 1 for fixed coefficients.
    """

    lift_mn: float
    drag_mn: float
    confidence: float


def shape_forces(
    sim_params: dict[str, Any], shape: dict[str, Any]
) -> ShapeForces:
    """One shape's forces, as the law computes them, outside the channel.

    Args:
        sim_params: The law's settings; see the module's docstring.
        shape: A shape as the simulated KSTX06plus pushes it, such as its
            ``shape_payload`` for a pose.

    Returns:
        The lift and drag a tick of the law gives for this shape, and the
        model's confidence.

    Raises:
        ValueError: If a setting is missing or wrong, the shape is not a
            foil shape, or the model gives a non-finite coefficient.
        ImportError: If the model's package is not installed.
    """
    (lift, drag), confidence = _forces(_settings(sim_params), _shape(shape))
    return ShapeForces(lift_mn=lift, drag_mn=drag, confidence=confidence)


def _log_once(memory: dict[str, Any], message: str) -> None:
    """Log an error the first time it happens, not on every tick."""
    logged = list(memory.get("logged", []))
    if message not in logged:
        logger.error(message)
        memory["logged"] = [*logged, message]


def _warn_if_unsure(memory: dict[str, Any], confidence: float) -> None:
    """Say NeuralFoil doubts its answer, at most once a second."""
    if confidence >= _CONFIDENCE_WARNING:
        return
    now = time.monotonic()
    last = memory.get("warned_at")
    if last is not None and now - last < _WARNING_PERIOD_S:
        return
    memory["warned_at"] = now
    logger.warning(
        f"NeuralFoil's confidence {confidence:.2f} is below "
        f"{_CONFIDENCE_WARNING} for the foil's present shape: its lift and "
        "drag may be far off."
    )


def foil_force_law(
    sim_params: dict[str, Any],
    actuator_values: dict[str, Any],
    sensor_values: dict[str, Any],
    state_values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The load cell's reading for the foil's latest shape.

    Args:
        sim_params: The law's settings; see the module's docstring.
        actuator_values: The latest push of each actuator, by name.
        sensor_values: The previous tick's readings; unused.
        state_values: The law's memory from the previous tick.

    Returns:
        ``{topic: [lift, drag]}`` in mN, or ``{topic: None}`` when there
        are no forces yet, and the law's memory for the next tick.
    """
    del sensor_values
    memory = dict(state_values.get(_STATE_KEY, {}))
    topic = str(sim_params.get("topic", TOPIC))
    forces = memory.get("forces")
    try:
        settings = _settings(sim_params)
        shape = _shape(actuator_values.get(settings.actuator_key))
        if forces is None or shape != memory.get("shape"):
            forces, confidence = _forces(settings, shape)
            memory["shape"] = shape
            memory["forces"] = forces
            _warn_if_unsure(memory, confidence)
    except (ValueError, ImportError) as error:
        _log_once(memory, str(error))
    except Exception as error:  # the model failed: keep the last forces
        _log_once(
            memory, f"foil_force could not compute this shape's forces: {error}"
        )
    forces = memory.get("forces")
    return (
        {topic: list(forces) if forces is not None else None},
        {**state_values, _STATE_KEY: memory},
    )
