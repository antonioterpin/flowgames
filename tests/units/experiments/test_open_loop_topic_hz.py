"""Tests for the open-loop runs' ``topic_hz`` session rate override.

``topic_hz`` is the counterpart of the viewer demos' and the dashboard's
``--topic-hz``: one knob that runs everything at a given rate for a
session, leaving the checked-in configs alone. It moves every publisher,
the environment clock's tick (so the agents step at it), and the viewer's
pull rate with the observer headroom.
"""

from __future__ import annotations

from typing import Any

import pytest

from experiments.open_loop_optimization.shared.run_one import apply_topic_hz
from flowgames.rates import pull_hz_for


def _process_configs() -> dict[str, dict[str, Any]]:
    """Two publishers and one agent, as a setup's builder returns them."""
    return {
        "motors": {"type": "motors", "config": {"sampling_hz": 30}},
        "torque": {"type": "torque", "config": {"sampling_hz": 30}},
        "team_cyl": {"type": "agent", "config": {"agent_id": "team_cyl"}},
    }


def _env_config() -> dict[str, Any]:
    """An env config with the setup's clock block."""
    return {"clock": {"topic": "environment.clock", "tick_hz": 30.0}}


def test_topic_hz_moves_every_rate_in_the_run() -> None:
    """One knob: publishers, the clock tick, and the viewer's pull."""
    configs, env = _process_configs(), _env_config()
    viewer: dict[str, Any] = {"pull_hz": 90, "ui_hz": 10}

    updated_viewer = apply_topic_hz(configs, env, viewer, 100.0)
    assert isinstance(
        updated_viewer, dict
    ), "a dictionary viewer config must remain a dictionary"
    viewer = updated_viewer

    assert (
        configs["motors"]["config"]["sampling_hz"] == 100.0
    ), "the actuator's feedback rate must follow the override"
    assert (
        configs["torque"]["config"]["sampling_hz"] == 100.0
    ), "the torque sensor's publish rate must follow the override"
    assert (
        env["clock"]["tick_hz"] == 100.0
    ), "the clock must tick at the requested rate, so agents step at it"
    assert viewer["pull_hz"] == pytest.approx(
        pull_hz_for(100.0)
    ), "the viewer must out-poll the topics it plots"
    assert (
        viewer["ui_hz"] == 10
    ), "a browser redraw is not a measurement and must not be scaled"


def test_a_device_rate_is_not_a_publish_rate() -> None:
    """``measure_hz`` is what the device serves and must not move."""
    configs: dict[str, dict[str, Any]] = {
        "torque": {
            "type": "torque",
            "config": {"sampling_hz": 30, "measure_hz": 1000},
        }
    }

    apply_topic_hz(configs, _env_config(), None, 100.0)

    assert (
        configs["torque"]["config"]["measure_hz"] == 1000
    ), "the amplifier's own datarate must survive a session override"


def test_an_agents_command_rate_is_left_alone() -> None:
    """``command_hz`` is a control-rate choice, not a session rate.

    With none set an agent already acts on every tick, which is
    ``topic_hz``; overwriting one that is set would discard a deliberate
    decimation.
    """
    configs = _process_configs()
    configs["team_cyl"]["config"]["command_hz"] = 5.0

    apply_topic_hz(configs, _env_config(), None, 100.0)

    assert (
        configs["team_cyl"]["config"]["command_hz"] == 5.0
    ), "a configured control rate must survive the session override"


def test_a_config_named_by_path_is_still_overridden() -> None:
    """A component may name its config by path; the override still lands.

    The torque sensor does exactly that on hardware, so skipping the case
    would move a different set of components depending on the backend.
    """
    configs: dict[str, dict[str, Any]] = {
        "torque": {
            "type": "torque",
            "config": "src/experiments/shared/configs/torque_sensor.yaml",
        }
    }

    apply_topic_hz(configs, _env_config(), None, 100.0)

    config = configs["torque"]["config"]
    assert isinstance(
        config, dict
    ), f"the path must be loaded so it can be overridden, got {type(config)}"
    assert (
        config["sampling_hz"] == 100.0
    ), f"the loaded config must take the override, got {config}"


def test_none_keeps_every_configured_rate() -> None:
    """Without the override every rate stays as configured."""
    configs, env = _process_configs(), _env_config()
    viewer: dict[str, Any] = {"pull_hz": 90}

    updated_viewer = apply_topic_hz(configs, env, viewer, None)
    assert isinstance(
        updated_viewer, dict
    ), "a dictionary viewer config must remain a dictionary"
    viewer = updated_viewer

    assert (
        configs["motors"]["config"]["sampling_hz"] == 30
    ), "no override must leave the component config untouched"
    assert env["clock"]["tick_hz"] == 30.0, "the clock keeps its rate"
    assert viewer["pull_hz"] == 90, "the viewer keeps its pull rate"


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_a_nonpositive_rate_fails_fast(bad: float) -> None:
    """A rate that cannot pace anything is rejected at the override."""
    with pytest.raises(ValueError, match="topic_hz"):
        apply_topic_hz(_process_configs(), _env_config(), None, bad)
