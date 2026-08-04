"""Unit tests for ``flowgames.settings``.

Settings are read from the environment at import time, so exercising an
override means reimporting the module with a patched environment. We also
patch ``dotenv.load_dotenv`` to a no-op so an ambient ``.env`` cannot inject
values and make these assertions non-deterministic.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest

import flowgames.settings as settings_module


@pytest.fixture(autouse=True)
def _restore_settings_module() -> Any:
    """Reload ``flowgames.settings`` against the ambient env after each test."""
    yield
    importlib.reload(settings_module)


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        pytest.param(None, "flowgames", id="default"),
        pytest.param("my-custom-project", "my-custom-project", id="override"),
    ],
)
def test_wandb_project_follows_override_env_var(
    monkeypatch: pytest.MonkeyPatch,
    override: str | None,
    expected: str,
) -> None:
    """``FLOWGAMES_WANDB_PROJECT`` overrides the ``flowgames`` default.

    The default matches the project the environment's W&B handler actually
    logs to, so the default is unified across code paths.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if override is None:
        monkeypatch.delenv("FLOWGAMES_WANDB_PROJECT", raising=False)
    else:
        monkeypatch.setenv("FLOWGAMES_WANDB_PROJECT", override)

    reloaded = importlib.reload(settings_module)

    assert reloaded.WANDB_PROJECT == expected, (
        f"With FLOWGAMES_WANDB_PROJECT={override!r} the project must be "
        f"{expected!r}, got {reloaded.WANDB_PROJECT!r}"
    )


@pytest.mark.parametrize(
    ("sim", "expected"),
    [
        pytest.param(None, True, id="unset-means-hardware"),
        pytest.param("false", True, id="false-means-hardware"),
        pytest.param("FALSE", True, id="case-insensitive"),
        pytest.param("true", False, id="true-means-sim"),
        pytest.param("1", False, id="any-other-value-means-sim"),
        pytest.param("", False, id="empty-means-sim"),
    ],
)
def test_run_on_hardware_inverts_the_sim_flag(
    monkeypatch: pytest.MonkeyPatch, sim: str | None, expected: bool
) -> None:
    """``RUN_ON_HARDWARE`` is the negation of ``FLOWGAMES_SIM``.

    The flag routes every node between its hardware driver and its
    simulated stand-in, and it is spelled as an inverted comparison, so
    the polarity is pinned here in both directions. Only the literal
    ``"false"`` (in any case) means hardware: anything else selects
    simulation, which is the safe way round.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if sim is None:
        monkeypatch.delenv("FLOWGAMES_SIM", raising=False)
    else:
        monkeypatch.setenv("FLOWGAMES_SIM", sim)

    reloaded = importlib.reload(settings_module)

    assert reloaded.RUN_ON_HARDWARE is expected, (
        f"With FLOWGAMES_SIM={sim!r} RUN_ON_HARDWARE must be {expected}, "
        f"got {reloaded.RUN_ON_HARDWARE}"
    )


@pytest.mark.parametrize(
    ("debug", "expected"),
    [
        pytest.param(None, False, id="unset"),
        pytest.param("true", True, id="true"),
        pytest.param("TRUE", True, id="case-insensitive"),
        pytest.param("false", False, id="false"),
        pytest.param("1", False, id="only-the-word-true-enables-it"),
    ],
)
def test_debug_requires_the_literal_true(
    monkeypatch: pytest.MonkeyPatch, debug: str | None, expected: bool
) -> None:
    """``FLOWGAMES_DEBUG`` opts in only on the literal ``"true"``.

    This is the mirror image of ``RUN_ON_HARDWARE``: the default is off
    and anything but ``"true"`` leaves it off.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if debug is None:
        monkeypatch.delenv("FLOWGAMES_DEBUG", raising=False)
    else:
        monkeypatch.setenv("FLOWGAMES_DEBUG", debug)

    reloaded = importlib.reload(settings_module)

    assert reloaded.DEBUG is expected, (
        f"With FLOWGAMES_DEBUG={debug!r} DEBUG must be {expected}, got "
        f"{reloaded.DEBUG}"
    )


@pytest.mark.parametrize(
    ("rpc", "expected"),
    [
        pytest.param(None, None, id="unset"),
        pytest.param("", None, id="empty-is-unset"),
        pytest.param("127.0.0.1:6000", "127.0.0.1:6000", id="endpoint"),
    ],
)
def test_channel_rpc_treats_an_empty_endpoint_as_unset(
    monkeypatch: pytest.MonkeyPatch, rpc: str | None, expected: str | None
) -> None:
    """``CHANNEL_RPC`` is None unless a non-empty endpoint is configured.

    Callers branch on ``is None`` to decide whether a run is coupled to
    the simulated channel, so an empty string must not read as coupled.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if rpc is None:
        monkeypatch.delenv("FLOWGAMES_CHANNEL_RPC", raising=False)
    else:
        monkeypatch.setenv("FLOWGAMES_CHANNEL_RPC", rpc)

    reloaded = importlib.reload(settings_module)

    assert (
        reloaded.CHANNEL_RPC == expected
    ), f"An empty endpoint must read as unset, got {reloaded.CHANNEL_RPC!r}"
