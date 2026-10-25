"""The previous-action relay's first value has the action's width.

The filter bank relays the commanded action back to the agent as its
``agent.previous_action`` observation; at episode start, before any
action, it publishes the identity filter's bootstrap value. The agents
check every observation against its declared shape, and a scalar passes
only for a width-1 action -- so with 3 cylinders a scalar bootstrap
crashed every agent at its first step on the setup. These tests pin the
bootstrap's width from the filter factory through the shared launcher to
the process configs of drag_control (both setups) and rl_quieting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from experiments.drag_control.setup_v1.process_configs import (
    build_process_configs as build_drag_control_v1,
)
from experiments.rl_quieting.setup_v1.build_config import build_motor_layout
from experiments.rl_quieting.setup_v1.process_configs import (
    build_process_configs as build_rl_quieting,
)
from experiments.shared import launcher_fns
from experiments.shared.filters import identity_filter_factory
from experiments.shared.node_configs import load_filter_bank_config


def _layout(n_cylinders: int) -> Any:
    """A layout with ``n_cylinders`` cylinders and two propellers."""
    return build_motor_layout(
        prop_ids=[8, 20],
        prop_speeds_rpm=[-200.0, 200.0],
        cylinder_ids=list(range(1, n_cylinders + 1)),
        cylinder_max_rpm=150.0,
    )


@pytest.mark.parametrize("width", [1, 3])
def test_bootstrap_is_zeros_of_the_action_width(width: int) -> None:
    """Before any action the relay reports a zero action of full width."""
    bootstrap = identity_filter_factory(width)(None)
    np.testing.assert_array_equal(
        bootstrap,
        np.zeros(width, dtype=np.float32),
        err_msg="The first previous action must match the action's shape",
    )


def test_bootstrap_without_a_width_stays_scalar() -> None:
    """Relays of other quantities keep the scalar bootstrap."""
    assert (
        identity_filter_factory()(None) == 0.0
    ), "Without a width the bootstrap is the scalar 0.0"


def test_identity_filter_passes_actions_through() -> None:
    """After the bootstrap the relay is the identity."""
    action = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    assert (
        identity_filter_factory(3)(action) is action
    ), "A real action must be relayed unchanged"


def test_each_filter_gets_its_own_bootstrap() -> None:
    """A filter mutating its bootstrap cannot leak into the next episode."""
    first = identity_filter_factory(2)(None)
    first[0] = 5.0
    assert (
        identity_filter_factory(2)(None)[0] == 0.0
    ), "Every new filter must start from fresh zeros"


def test_launcher_binds_the_configured_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The setup's filter-bank launcher builds filters of the config's width."""
    seen: dict[str, Any] = {}

    def fake_base(
        config: dict[str, Any], *_: object, filter_fn_factory: Any
    ) -> None:
        seen["config"] = config
        seen["bootstrap"] = filter_fn_factory()(None)

    monkeypatch.setattr(launcher_fns, "_launch_filter_bank_base", fake_base)
    launcher_fns.launch_filter_bank(
        load_filter_bank_config(previous_action_dim=3), None, None  # type: ignore[arg-type]
    )
    assert np.shape(seen["bootstrap"]) == (
        3,
    ), "The launcher must bootstrap with the configured action width"


def test_rl_quieting_relays_a_full_width_previous_action() -> None:
    """rl_quieting's filter bank bootstraps one zero per cylinder."""
    configs = build_rl_quieting(
        agent_type="dreamer",
        layout=_layout(3),
        observations=frozenset(),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=1,
        max_steps_per_episode=1,
        model_save_path="/tmp/m",
        logdir="/tmp/l",
    )
    assert (
        configs["filter_bank"]["config"]["previous_action_dim"] == 3
    ), "The relay's width must be the cylinder count"


def test_drag_control_relays_a_full_width_previous_action() -> None:
    """drag_control setup v1 with 3 cylinders bootstraps 3 zeros."""
    configs = build_drag_control_v1(
        agent_type="ppo",
        layout=_layout(3),
        observations=frozenset({"torque.filtered"}),
        estimator="dis_jax",
        vision_overrides=None,
        max_episodes=1,
        max_steps_per_episode=1,
        model_save_path="/tmp/m",
        logdir="/tmp/l",
    )
    assert (
        configs["filter_bank"]["config"]["previous_action_dim"] == 3
    ), "The relay's width must be the cylinder count"
