"""Actuator API-contract tests shared across backends.

Covers the normalized-range guard (NaN/inf), the empty-dict contract,
ActuatorSim's key-aligned feedback, the unknown-config-key warning, the
public re-exports, and that every registered model resolves to exported
classes.
"""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest

import flowgames.actuation as fa
import flowgames.actuation.actuator as actuator_interface
import flowgames.actuation.config as actuator_config
import flowgames.actuation.factory as actuator_factory
import flowgames.actuation.models as actuator_models
import flowgames.actuation.multielementwing.hw as wing_hw
from experiments.shared.composition import load_shared_config
from flowgames.actuation.actuator import (
    ActuatorConfig,
    ActuatorModelName,
    get_actuator,
    get_actuator_config_from_dict,
)
from flowgames.actuation.ideal import ActuatorSim
from flowgames.actuation.maxon.hw.actuator import ActuatorMaxon
from flowgames.actuation.multielementwing.config import (
    ActuatorConfigMultiElementWing,
)
from flowgames.environment.types import INJECTED_KEYS_KEY

LOCAL_EXAMPLE = Path(__file__).resolve().parents[3] / "local.yaml.example"


def test_public_imports_share_config_and_factory_definitions() -> None:
    """Existing imports keep the canonical types and factory functions."""
    assert (
        fa.ActuatorConfig
        is actuator_interface.ActuatorConfig
        is actuator_config.ActuatorConfig
    ), "Public configuration imports must remain the same class"
    assert (
        fa.get_actuator
        is actuator_interface.get_actuator
        is actuator_factory.get_actuator
    ), "Construction must have one implementation"
    assert (
        fa.get_actuator_config_from_dict
        is actuator_interface.get_actuator_config_from_dict
        is actuator_factory.get_actuator_config_from_dict
    ), "Configuration parsing must have one implementation"


@pytest.fixture
def sim() -> ActuatorSim:
    """An ActuatorSim with a minimal Apisqueen config."""
    return ActuatorSim(ActuatorConfig(name="sim", actuator_model="Apisqueen"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_apply_rejects_non_finite_command(sim: ActuatorSim, bad: float) -> None:
    """NaN/inf must be rejected by the normalized-range guard.

    abs(nan) > 1.0 is False, so the old check let them through.
    """
    with pytest.raises(ValueError, match="not within the valid range"):
        sim.apply({0: bad})


@pytest.mark.parametrize("good", [0.0, 1.0, -1.0, 0.5])
def test_apply_accepts_in_range_command(sim: ActuatorSim, good: float) -> None:
    """Finite values within [-1, 1] still pass."""
    sim.apply({0: good})
    assert sim.get_feedback()[0] == pytest.approx(
        good
    ), f"An in-range command must be applied verbatim, got {sim.get_feedback()}"


def test_sim_feedback_is_key_aligned_not_insertion_order(
    sim: ActuatorSim,
) -> None:
    """Sparse/out-of-order keys scatter into feedback[k], deterministically.

    {2: 0.1, 0: 0.3} must yield [0.3, 0.0, 0.1], not the insertion-order
    [0.1, 0.3] the old list(values()) produced.
    """
    sim._apply_command({2: 0.1, 0: 0.3})
    assert np.allclose(sim.get_feedback(), [0.3, 0.0, 0.1]), (
        "Feedback must be keyed by motor id, not insertion order:"
        f" {sim.get_feedback()}"
    )


def test_sim_empty_command_yields_empty_feedback(
    sim: ActuatorSim,
) -> None:
    """An empty dict is valid and produces empty feedback (base contract)."""
    sim._apply_command({})
    assert sim.get_feedback().shape == (0,), (
        "An empty command must give empty feedback, got"
        f" {sim.get_feedback().shape}"
    )


def test_sim_dense_command_unchanged(sim: ActuatorSim) -> None:
    """The common dense {0,1,2} case is preserved (no regression)."""
    sim._apply_command({0: 0.1, 1: 0.0, 2: -0.1})
    assert np.allclose(
        sim.get_feedback(), [0.1, 0.0, -0.1]
    ), f"A dense command must land unchanged, got {sim.get_feedback()}"


def test_maxon_apply_command_handles_empty_dict() -> None:
    """Maxon._apply_command({}) returns {} instead of StopIteration.

    The controller's retry loop would otherwise treat StopIteration as a
    transient failure and burn through max_attempts before fatal().
    """
    maxon = object.__new__(ActuatorMaxon)
    maxon.mode = "speed"
    assert (
        maxon._apply_command({}) == {}
    ), "An empty command must return an empty dict, not raise."


def test_maxon_velocity_normalizes_and_clips_before_dispatch() -> None:
    """The normalized velocity path rounds and clamps before hardware I/O."""
    maxon = object.__new__(ActuatorMaxon)
    maxon.max_actuation_speed = 100.0
    maxon.set_velocity = MagicMock()

    maxon._apply_velocity(1.5)

    maxon.set_velocity.assert_called_once_with(100)
    assert (
        type(maxon.set_velocity.call_args.args[0]) is int
    ), "The hardware API must receive a built-in int, not a NumPy scalar."


def test_maxon_current_scales_before_dispatch() -> None:
    """The normalized current path converts the command to milliamps."""
    maxon = object.__new__(ActuatorMaxon)
    maxon.max_actuation_current = 800.0
    maxon.set_current = MagicMock()

    maxon._apply_current(0.25)

    maxon.set_current.assert_called_once_with(200)


def test_get_actuator_uses_registered_hardware_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hardware factory resolves and constructs the registered class."""
    config = ActuatorConfig(name="maxon", actuator_model="Maxon")
    built = object()
    factory = MagicMock(return_value=built)
    module = SimpleNamespace(ActuatorMaxon=factory)
    monkeypatch.setattr(actuator_factory, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        actuator_factory, "get_loggers", lambda: (MagicMock(), MagicMock())
    )
    monkeypatch.setattr(
        actuator_factory.importlib, "import_module", lambda _name: module
    )

    actuator = get_actuator(config)

    assert actuator is built, (
        "The hardware factory must return the instance built by the "
        "registered actuator class."
    )
    factory.assert_called_once_with(config)


def test_get_actuator_uses_registered_simulation_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The simulation factory resolves the model-specific simulator."""
    config = ActuatorConfig(name="maxon", actuator_model="Maxon")
    built = object()
    factory = MagicMock(return_value=built)
    module = SimpleNamespace(ActuatorSimMaxon=factory)
    monkeypatch.setattr(actuator_factory, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(
        actuator_factory, "get_loggers", lambda: (MagicMock(), MagicMock())
    )
    monkeypatch.setattr(
        actuator_factory.importlib, "import_module", lambda _name: module
    )

    actuator = get_actuator(config)

    assert actuator is built, (
        "The simulation factory must return the instance built by the "
        "model-specific simulator."
    )
    factory.assert_called_once_with(config)


def test_get_actuator_falls_back_to_ideal_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model without a specialized simulator uses the ideal backend."""
    config = ActuatorConfig(name="maxon", actuator_model="Maxon")
    monkeypatch.setattr(actuator_factory, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(actuator_factory, "SIM_ACTUATOR_MODELS", {})
    monkeypatch.setattr(
        actuator_factory, "get_loggers", lambda: (MagicMock(), MagicMock())
    )

    actuator = get_actuator(config)

    assert isinstance(
        actuator, ActuatorSim
    ), "A missing model-specific simulator must fall back to ActuatorSim."


def test_get_actuator_config_warns_on_unknown_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown keys are dropped silently by PrettyConfig.

    get_actuator_config_from_dict must warn so a typo is not invisible.
    """
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    cfg = get_actuator_config_from_dict(
        {
            "actuator_model": "Maxon",
            "name": "m",
            "max_actuaton_current": 100.0,  # deliberate typo
        }
    )
    assert (
        cfg.actuator_model == "Maxon"
    ), f"The known keys must still be read, got {cfg.actuator_model}"
    assert (
        log.warning.called
    ), "A dropped unknown key must be warned about, not silently lost."
    assert "max_actuaton_current" in log.warning.call_args[0][0], (
        "The warning must name the dropped key, got"
        f" {log.warning.call_args[0][0]}"
    )


def test_get_actuator_config_no_warning_for_launcher_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Launcher-level keys in the same YAML block are not flagged."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    get_actuator_config_from_dict(
        {
            "actuator_model": "Maxon",
            "name": "m",
            "publish_feedback": True,
            "sampling_hz": 30,
            "log_feedback": False,
        }
    )
    assert not log.warning.called, (
        "Launcher-level keys are expected here, got"
        f" {log.warning.call_args_list}"
    )


def test_get_actuator_config_no_warning_for_declared_injected_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keys recorded under INJECTED_KEYS_KEY are accepted, not flagged.

    The environment records the names of the keys it adds to every spawned
    process config (``FlowGamesEnvironment._spawn_config``), so the actuator
    does not need to know what the environment injects.
    """
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    get_actuator_config_from_dict(
        {
            "actuator_model": "Maxon",
            "name": "m",
            "env_node_name": "env",
            "command_topic": "/m/cmd",
            INJECTED_KEYS_KEY: ["command_topic", "env_node_name", "name"],
        }
    )
    assert (
        not log.warning.called
    ), f"Declared injected keys are expected, got {log.warning.call_args_list}"


def test_get_actuator_config_warns_on_undeclared_orchestration_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env-style keys not recorded as injected still warn.

    Only keys the orchestrator declares under INJECTED_KEYS_KEY are accepted;
    a hand-written config with a stray ``env_node_name`` reads nothing from it
    and must be told so.
    """
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    get_actuator_config_from_dict(
        {
            "actuator_model": "Maxon",
            "name": "m",
            "env_node_name": "env",
        }
    )
    assert log.warning.called, "An undeclared unknown key must be warned about."
    assert (
        "env_node_name" in log.warning.call_args[0][0]
    ), f"The warning must name the key, got {log.warning.call_args[0][0]}"


def test_typed_configs_and_aliases_are_publicly_exported() -> None:
    """Import configuration classes and command types from the package."""
    for name in (
        "ActuatorConfigApisqueen",
        "ActuatorConfigKstx06Plus",
        "ActuatorConfigMaxon",
        "ActuatorConfigMultiElementWing",
        "ActuatorConfigMyActuator",
        "ActuationCommand",
        "ActuationMode",
    ):
        assert hasattr(fa, name), name
        assert name in fa.__all__, name


@pytest.mark.parametrize("model", sorted(actuator_models.ACTUATOR_MODELS))
def test_every_registered_model_resolves_to_its_classes(
    model: ActuatorModelName,
) -> None:
    """Resolve configuration and hardware classes from the model package."""
    entry = actuator_models.ACTUATOR_MODELS[model]
    for backend, name in (
        ("config", entry.config_class_name),
        ("hw", entry.class_name),
    ):
        module = importlib.import_module(
            f"flowgames.actuation.{model.lower()}.{backend}"
        )
        assert hasattr(module, name), f"{model}.{backend} must provide {name}"


@pytest.mark.parametrize("model", sorted(actuator_models.SIM_ACTUATOR_MODELS))
def test_every_simulation_model_resolves_to_its_classes(
    model: ActuatorModelName,
) -> None:
    """Resolve every registered simulation from the owning model package."""
    entry = actuator_models.SIM_ACTUATOR_MODELS[model]
    module = importlib.import_module(f"flowgames.actuation.{model.lower()}.sim")
    assert hasattr(
        module, entry.class_name
    ), f"{model} must provide {entry.class_name}"


def test_kstx06plus_has_its_own_simulated_twin() -> None:
    """In simulation the KSTX06plus is its twin, not the generic ActuatorSim.

    The generic one knows nothing of joints, limits or the foil's shape.
    """
    entry = actuator_models.SIM_ACTUATOR_MODELS.get("KSTX06plus")
    assert (
        entry is not None
    ), "The KSTX06plus must have an entry in SIM_ACTUATOR_MODELS"
    assert (
        entry.class_name == "ActuatorSimKstx06Plus"
    ), f"The KSTX06plus must be simulated by its twin, got {entry.class_name}"


def test_kstx06plus_config_loads_from_a_yaml_dict() -> None:
    """A YAML block naming KSTX06plus loads its typed config.

    Three joints, not seven: the joint count is only configuration. The
    block sets no signs: each joint's comes from how it is mounted.
    """
    config = get_actuator_config_from_dict(
        {
            "name": "foil",
            "actuator_model": "KSTX06plus",
            "joint_nodes": [101, 102, 103],
        }
    )

    assert isinstance(
        config, fa.ActuatorConfigKstx06Plus
    ), f"KSTX06plus must load its own config class, got {type(config)}"
    assert config.joint_nodes == (
        101,
        102,
        103,
    ), f"The joint nodes must load as given, got {config.joint_nodes}"
    assert config.joint_signs == (
        1,
        -1,
        1,
    ), f"Joints 1 to 3 are mounted +1, -1, +1, got {config.joint_signs}"


def test_multielementwing_config_loads_from_a_yaml_dict() -> None:
    """A YAML block naming the multielementwing loads its typed config."""
    config = get_actuator_config_from_dict(
        {
            "name": "multielementwing",
            "actuator_model": "MultiElementWing",
            "port": "/dev/ttyACM3",
            "period_us": 40_000,
        }
    )

    assert isinstance(config, ActuatorConfigMultiElementWing), (
        "The multielementwing must load its own config class, got "
        f"{type(config)}"
    )
    assert (
        config.port == "/dev/ttyACM3"
    ), f"The port must load as given, got {config.port}"
    assert (
        config.period_us == 40_000
    ), f"The tick period must load as given, got {config.period_us}"


def test_multielementwing_on_hardware_builds_its_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware, get_actuator builds ActuatorMultiElementWing.

    The driver is replaced by a stand-in, so no serial port is opened.
    """
    config = ActuatorConfigMultiElementWing(
        name="multielementwing", actuator_model="MultiElementWing"
    )
    built = MagicMock()
    driver = MagicMock(return_value=built)
    monkeypatch.setattr(actuator_factory, "RUN_ON_HARDWARE", True)
    monkeypatch.setattr(
        actuator_factory, "get_loggers", lambda: (MagicMock(), MagicMock())
    )
    monkeypatch.setattr(wing_hw, "ActuatorMultiElementWing", driver)

    actuator = get_actuator(config)

    assert (
        actuator is built
    ), "On hardware the multielementwing must be built by its driver class"
    driver.assert_called_once_with(config)


def test_multielementwing_in_simulation_is_the_generic_actuator_sim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In simulation the multielementwing is the generic ActuatorSim.

    ActuatorSim echoes the commands, which is enough to check the wiring.
    """
    config = ActuatorConfigMultiElementWing(
        name="multielementwing", actuator_model="MultiElementWing"
    )
    monkeypatch.setattr(actuator_factory, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(
        actuator_factory, "get_loggers", lambda: (MagicMock(), MagicMock())
    )

    actuator = get_actuator(config)

    assert (
        type(actuator) is ActuatorSim
    ), f"The simulation must use the generic ActuatorSim, got {type(actuator)}"


@pytest.mark.parametrize(
    "overlay",
    ["/nonexistent/local.yaml", str(LOCAL_EXAMPLE)],
    ids=["without-local-yaml", "with-the-example-local-yaml"],
)
def test_the_shared_multielementwing_yaml_loads_without_warnings(
    monkeypatch: pytest.MonkeyPatch, overlay: str
) -> None:
    """The shared YAML loads the typed config and warns about no key.

    The bench scripts read the same ``local.yaml`` section, so a setup
    filled in from the example must load without an unknown key.
    """
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", overlay)
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    loaded = load_shared_config("multielementwing")

    config = get_actuator_config_from_dict(loaded)

    assert isinstance(config, ActuatorConfigMultiElementWing), (
        "The shared YAML must load the multielementwing config, got "
        f"{type(config)}"
    )
    assert (
        not log.warning.called
    ), f"No key may be unknown, got {log.warning.call_args_list}"
    assert (
        loaded.get("detect_port") is True
    ), "The shared YAML must detect the Teensy's data port"
    assert loaded.get("sampling_hz") == 50, (
        "Feedback must be sampled once per tick, got "
        f"{loaded.get('sampling_hz')}"
    )


def test_the_example_local_yaml_sets_the_node_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The node takes ``port`` from the flat ``multielementwing`` section."""
    example = dict(gg.load_configuration(str(LOCAL_EXAMPLE)))
    section = example.get("multielementwing") or {}
    monkeypatch.setenv("FLOWGAMES_LOCAL_CONFIG", str(LOCAL_EXAMPLE))

    loaded = load_shared_config("multielementwing")

    assert "port" in section, (
        "local.yaml.example must set multielementwing.port, got "
        f"{sorted(section)}"
    )
    assert (
        loaded.get("port") == section["port"]
    ), f"The node must get the example's port, got {loaded.get('port')}"
