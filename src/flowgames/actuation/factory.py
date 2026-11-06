"""Resolve actuator configuration and load the selected device backend."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, cast

import goggles as gg

from flowgames.actuation.config import ActuatorConfig
from flowgames.actuation.models import (
    ACTUATOR_MODELS,
    SIM_ACTUATOR_MODELS,
    ActuatorModelName,
)
from flowgames.component import warn_unknown_config_keys
from flowgames.logging import get_loggers
from flowgames.settings import RUN_ON_HARDWARE

if TYPE_CHECKING:
    from flowgames.actuation.actuator import Actuator


# Keys consumed by the actuator *launcher* (not the config dataclass).
# They legitimately appear in the same YAML block, so they must not be
# flagged as unknown/typo'd keys.
_LAUNCHER_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "publish_feedback",
        "log_feedback",
        "sampling_hz",
        "run_start_time",
        "sim_publish_delay_min_s",
        "sim_publish_delay_max_s",
        # Device auto-detection, consumed by the launcher (not the config).
        "detect_port",
        "detect_channel",
    }
)


def get_actuator_config_from_dict(config_dict: dict) -> ActuatorConfig:
    """Load the actuator configuration from a dictionary.

    Unknown keys (typos, or stale flat-config names that do not exist on
    the resolved concrete config) are silently dropped by
    ``PrettyConfig.from_config``; this would let e.g.
    ``max_actuaton_current`` load with the default and misbehave on the
    bench. ``warn_unknown_config_keys`` logs a clear warning for any key
    that is not a field of the concrete config class, a launcher-level
    key, or a key the spawning orchestrator recorded as injected.

    Args:
        config_dict: The dictionary containing the actuator configuration.

    Returns:
        ActuatorConfig: The loaded actuator configuration.
    """
    base_actuator_config = ActuatorConfig.from_config(config_dict)
    actuator_model_info = ACTUATOR_MODELS[base_actuator_config.actuator_model]
    module = importlib.import_module(
        f"flowgames.actuation.{base_actuator_config.actuator_model.lower()}.config"
    )
    actuator_config_class = cast(
        type[ActuatorConfig],
        getattr(module, actuator_model_info.config_class_name),
    )
    actuator_config = actuator_config_class.from_config(config_dict)
    assert (
        actuator_config is not None
    ), "Failed to load actuator configuration from dict."

    warn_unknown_config_keys(
        config_dict,
        actuator_config_class,
        scope="flowgames.actuation.actuator",
        subject=f"{base_actuator_config.actuator_model} actuator",
        launcher_keys=_LAUNCHER_LEVEL_KEYS,
    )
    return actuator_config


def get_actuator_class(model: str, *, hardware: bool) -> type[Actuator]:
    """Load the selected driver or simulator without constructing a device.

    Args:
        model: Registered actuator model name.
        hardware: Select hardware or simulation explicitly.

    Returns:
        The model's backend class, or the ideal simulator when no twin exists.

    Raises:
        ValueError: If the model is not registered.
    """
    if model not in ACTUATOR_MODELS:
        raise ValueError(f"Unsupported actuator model: {model}.")
    name = cast(ActuatorModelName, model)
    models = ACTUATOR_MODELS if hardware else SIM_ACTUATOR_MODELS
    if name not in models:
        from flowgames.actuation.ideal import (  # noqa: PLC0415 - selected backend
            ActuatorSim,
        )

        return ActuatorSim
    entry = models[name]
    backend = "hw" if hardware else "sim"
    module = importlib.import_module(
        f"flowgames.actuation.{name.lower()}.{backend}"
    )
    return cast("type[Actuator]", getattr(module, entry.class_name))


def get_actuator(actuator_config: ActuatorConfig) -> Actuator:
    """Construct a fresh actuator using the run's hardware/simulation setting.

    Args:
        actuator_config: Validated configuration for the selected model.

    Returns:
        A new actuator instance.
    """
    actuator_class = get_actuator_class(
        actuator_config.actuator_model, hardware=RUN_ON_HARDWARE
    )
    actuator = actuator_class(actuator_config)
    summary, _ = get_loggers()
    if summary is None:
        summary = gg.get_logger(
            "flowgames.actuation.actuator",
            scope="flowgames.actuation.actuator",
            with_metrics=True,
        )
    summary.debug(
        f"Using {actuator_config.actuator_model} actuator "
        f"(hardware={RUN_ON_HARDWARE})."
    )
    return actuator
