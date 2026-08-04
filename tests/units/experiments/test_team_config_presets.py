"""Every shipped ``teams/*.yaml`` preset resolves within the sine norm.

Both open-loop setups ship team presets under ``configs/teams/``. Each is
composed into a run config and resolved by the setup's
``teams_from_config``, which broadcasts the team ``sine`` default onto its
actuators and runs every resolved sine through
:func:`experiments.open_loop_optimization.common.sine.parse_sine` -- the
single source of truth for the ``|amp| + |bias| <= 1`` actuator
normalization rule.

A preset that violates that rule crashes every trial subprocess with
``ValueError`` at resolution time (so the sweep records
``subprocess_failed`` and returns no objective). This parametrized test
loads every preset the same way the setups do and asserts resolution
succeeds and stays within the norm, so a bad preset is caught here instead
of at run time.
"""

from __future__ import annotations

import pathlib
import sys
from collections.abc import Callable
from typing import Any

import pytest
from omegaconf import OmegaConf

from experiments.open_loop_optimization.common.sine import parse_sine
from experiments.open_loop_optimization.setup_v0 import build_config as v0
from experiments.open_loop_optimization.setup_v1 import base_configs as v1

# Each setup ships its team presets next to its config factory module.
_V0_TEAMS_DIR = pathlib.Path(v0.__file__).parent / "configs" / "teams"
_V1_TEAMS_DIR = pathlib.Path(v1.__file__).parent / "configs" / "teams"


def _cases() -> list[tuple[str, Callable[..., Any], pathlib.Path]]:
    """Collect every shipped team preset paired with its setup resolver.

    Returns:
        One ``(setup_name, teams_from_config, yaml_path)`` tuple per
        ``teams/*.yaml`` under both setups.
    """
    cases: list[tuple[str, Callable[..., Any], pathlib.Path]] = []
    for setup_name, resolver, teams_dir in (
        ("setup_v0", v0.teams_from_config, _V0_TEAMS_DIR),
        ("setup_v1", v1.teams_from_config, _V1_TEAMS_DIR),
    ):
        for path in sorted(teams_dir.glob("*.yaml")):
            cases.append((setup_name, resolver, path))
    return cases


_CASES = _cases()


def test_team_presets_are_discovered() -> None:
    """Guard against the glob silently matching nothing (a vacuous pass)."""
    assert _CASES, "no teams/*.yaml presets discovered under either setup"


@pytest.mark.parametrize(
    ("resolver", "yaml_path"),
    [(resolver, path) for _, resolver, path in _CASES],
    ids=[f"{name}/{path.name}" for name, _, path in _CASES],
)
def test_team_preset_resolves_within_sine_norm(
    resolver: Callable[..., Any],
    yaml_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shipped team preset resolves and routes every sine via parse_sine.

    Loads the preset's ``teams`` block and resolves it through the setup's
    ``teams_from_config`` (applying broadcast sine defaults exactly as a
    run does). Successful resolution *is* the norm assertion: a
    ``|amp| + |bias| > 1`` preset raises ``ValueError`` inside
    :func:`parse_sine`. A spy additionally asserts the resolver routed
    every resolved sine through :func:`parse_sine` (one call per motor for
    setup_v1, per team for setup_v0), so a resolver that silently bypassed
    the rule's single owner would fail here.

    Args:
        resolver: The setup's ``teams_from_config`` resolver.
        yaml_path: Path to the shipped ``teams/*.yaml`` preset.
        monkeypatch: pytest fixture used to install the parse_sine spy.
    """
    loaded = OmegaConf.to_container(OmegaConf.load(yaml_path), resolve=True)
    assert isinstance(
        loaded, dict
    ), f"{yaml_path.name}: expected a mapping at the top level"
    assert (
        "teams" in loaded
    ), f"{yaml_path.name}: expected a top-level 'teams' block"
    teams_cfg = loaded["teams"]

    # Spy on the resolver module's parse_sine binding: both setups import
    # it by name, so patching their module attribute intercepts the calls
    # while keeping the real validation behavior.
    calls: list[Any] = []

    def spying_parse_sine(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return parse_sine(*args, **kwargs)

    monkeypatch.setattr(
        sys.modules[resolver.__module__], "parse_sine", spying_parse_sine
    )

    # Resolves broadcast sine defaults and runs each sine through parse_sine;
    # a norm violation raises ValueError here (the crash we are guarding).
    teams = resolver(teams_cfg)
    assert teams, f"{yaml_path.name}: resolved to no teams"

    # setup_v0 resolves one sine per team; setup_v1 one per motor.
    expected_calls = sum(
        len(team.motors) if hasattr(team, "motors") else 1 for team in teams
    )
    assert len(calls) == expected_calls, (
        f"{yaml_path.name}: teams_from_config must validate every resolved "
        f"sine through parse_sine (expected {expected_calls} calls, one per "
        f"resolved sine; saw {len(calls)}) -- bypassing parse_sine would "
        "skip the |amp| + |bias| <= 1 normalization rule"
    )
