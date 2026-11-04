"""GC scheduling stays outside episode clocks and reclaims episode cycles."""

from __future__ import annotations

import gc
import os
import threading
import weakref
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from tinyros import TinyNetworkConfig

import flowgames.environment.env as env_module
from flowgames.agents.types import AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment, Loggers
from tests.support.null_logger import NullLogger

_REAL_THREAD_START = threading.Thread.start


class _Cycle:
    """Weak-referenceable payload that needs cyclic collection."""

    def __init__(self) -> None:
        self.link = self


def _unreachable_cycle() -> weakref.ReferenceType[_Cycle]:
    cycle = _Cycle()
    return weakref.ref(cycle)


@pytest.fixture(autouse=True)
def _restore_gc() -> Iterator[None]:
    enabled = gc.isenabled()
    try:
        yield
    finally:
        gc.unfreeze()
        gc.collect()
        if enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.fixture
def make_env(
    monkeypatch: pytest.MonkeyPatch,
    base_env_config: dict,
    make_agents_config: Callable[..., AgentsConfig],
    make_node_network_config: Callable[..., TinyNetworkConfig],
) -> Callable[..., Any]:
    """Construct the real environment without sockets or worker threads."""
    monkeypatch.setattr(
        env_module, "loggers", {"env": Loggers(NullLogger(), NullLogger())}
    )
    monkeypatch.setattr(
        FlowGamesEnvironment, "_init_loggers", lambda self: None
    )
    monkeypatch.setattr(FlowGamesEnvironment, "_log", lambda *a, **kw: None)
    monkeypatch.setattr(
        env_module.FlowGamesNode,
        "__init__",
        lambda self, **kw: setattr(self, "port", 0),
    )
    monkeypatch.setattr(env_module.portal, "Server", MagicMock())
    monkeypatch.setattr(env_module.threading.Thread, "start", lambda self: None)

    def make(**config: Any) -> Any:
        env = FlowGamesEnvironment(
            {**base_env_config, **config},
            make_agents_config(sync_actions=True, sync_obs=True, obs_specs={}),
            make_node_network_config("env"),
            {},
            {},
            {"reward": lambda *_: 0.0},
        )
        monkeypatch.setattr(env, "_update_episodic_loggers", lambda: None)
        monkeypatch.setattr(env, "shutdown", lambda: None)
        return env

    return make


@pytest.mark.parametrize("configured", [None, True, False])
@pytest.mark.parametrize("initially_enabled", [False, True])
def test_episode_gc_policy_and_collection_precedes_start(
    make_env: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    configured: bool | None,
    initially_enabled: bool,
) -> None:
    """Default and explicit policies apply before both episode start signals."""
    config = (
        {} if configured is None else {"gc_off_during_episodes": configured}
    )
    env = make_env(**config)
    managed = configured is not False
    (gc.enable if initially_enabled else gc.disable)()
    starts = []
    collections = []
    collection_epochs = []
    logged: dict[str, float] = {}
    env._log = lambda **kw: logged.update(kw["values"])
    collect = gc.collect

    def record_collect() -> int:
        collections.append(len(starts))
        collection_epochs.append(env._t0_episode)
        return collect()

    def dispatch(*, cmd: Any, wait_for_ready: bool) -> None:
        if cmd.command == "start_episode":
            assert gc.isenabled() == (
                initially_enabled and not managed
            ), "GC policy must apply before components start their episode."
            starts.append(env._t0_episode)

    monkeypatch.setattr(gc, "collect", record_collect)
    monkeypatch.setattr(env, "_dispatch_component_command", dispatch)
    env.setup()
    first_episode_collections = len(collections)
    assert (
        env._t0_episode not in collection_epochs
    ), "Startup collection must precede the episode clock origin."
    env.new_episode()
    assert (
        env._t0_episode not in collection_epochs
    ), "Reset collection must precede the new episode clock origin."
    assert len(starts) == 2, "Startup and the next episode must both start."
    if managed:
        assert set(collections[:first_episode_collections]) == {
            0
        }, "Startup collections must finish before the first start signal."
        assert set(collections[first_episode_collections:]) == {
            1
        }, "Reset collections must finish before the next start signal."
        assert {
            f"gc_{phase}_{metric}"
            for phase in ("reset", "episode_start")
            for metric in (
                "collect_s",
                "collected_objects",
                "tracked_objects",
            )
        } <= logged.keys(), "Collection timing and heap size must be logged."
    else:
        assert (
            not collections
        ), "Opting out must leave collection to the caller."
    env.close()
    assert gc.isenabled() == (
        managed or initially_enabled
    ), "Shutdown must enable managed GC and preserve an explicit opt-out."


def test_episode_cycles_are_reclaimed_at_reset_and_final_shutdown(
    make_env: Callable[..., Any],
) -> None:
    """Episode cycles are reclaimed at reset and final shutdown."""
    env = make_env(max_episodes=3)
    env.setup()
    for _ in range(2):
        reference = _unreachable_cycle()
        assert reference() is not None, "Episodes defer cyclic collection."
        env.new_episode()
        assert reference() is None, "A reset must reclaim the previous cycle."
    reference = _unreachable_cycle()
    env.new_episode()
    assert env._shutdown_requested.is_set(), "The episode budget ends the run."
    env.close()
    assert (
        reference() is None
    ), "Final episodes need collection without a reset."
    assert gc.isenabled(), "Final shutdown must restore automatic GC."


@pytest.mark.parametrize("managed", [False, True])
def test_interrupted_close_restores_gc_and_collects_before_waiting(
    make_env: Callable[..., Any], managed: bool
) -> None:
    """Shutdown cleanup precedes any failing or blocked delivery wait."""
    env = make_env(gc_off_during_episodes=managed)
    gc.disable()
    reference = _unreachable_cycle()

    def interrupted_delivery(*, done_flag: str) -> None:
        assert done_flag == "shutdown", "Close must deliver the shutdown flag."
        assert gc.isenabled() == managed, "GC must be restored before waiting."
        assert (
            reference() is None
        ) == managed, (
            "Managed shutdown must reclaim episode garbage before waiting."
        )
        raise RuntimeError("shutdown delivery interrupted")

    env._wait_for_done_flag_delivery = interrupted_delivery
    with pytest.raises(RuntimeError, match="shutdown delivery interrupted"):
        env.close()


def test_lifecycle_preserves_externally_frozen_objects(
    make_env: Callable[..., Any],
) -> None:
    """Managing episode collection does not unfreeze the caller's heap."""
    env = make_env()
    cycle = _Cycle()
    reference = weakref.ref(cycle)
    gc.freeze()
    del cycle
    env.setup()
    env.new_episode()
    env.close()
    assert reference() is not None, "Only the caller may unfreeze its objects."
    gc.unfreeze()
    gc.collect()
    assert reference() is None, "The cycle must become collectible when thawed."


def test_shutdown_during_reset_wait_keeps_gc_enabled(
    make_env: Callable[..., Any],
) -> None:
    """A reset that outlives shutdown must not disable GC afterwards."""
    env = make_env()
    gc.disable()

    def interrupted_delivery(*, done_flag: str) -> None:
        raise RuntimeError("shutdown delivery interrupted")

    env._wait_for_done_flag_delivery = interrupted_delivery
    with pytest.raises(RuntimeError, match="shutdown delivery interrupted"):
        env.close()
    env._suspend_episode_gc()
    assert gc.isenabled(), "A late reset must not undo the shutdown GC restore."


def test_shutdown_waits_for_inflight_gc_suspension(
    make_env: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown restores GC only after an in-flight suspension finishes."""
    env = make_env()
    suspending = threading.Event()
    release = threading.Event()
    collect = gc.collect

    def slow_collect() -> int:
        suspending.set()
        release.wait(timeout=5)
        return collect()

    monkeypatch.setattr(gc, "collect", slow_collect)
    monkeypatch.setattr(threading.Thread, "start", _REAL_THREAD_START)
    suspender = threading.Thread(target=env._suspend_episode_gc)
    suspender.start()
    assert suspending.wait(timeout=5), "Suspension must reach its collection."
    monkeypatch.setattr(
        env,
        "_wait_for_done_flag_delivery",
        lambda **_: (_ for _ in ()).throw(RuntimeError("stop")),
    )
    closer = threading.Thread(
        target=lambda: pytest.raises(RuntimeError, env.close)
    )
    closer.start()
    closer.join(timeout=0.2)
    assert closer.is_alive(), "Shutdown must wait for the suspension to end."
    release.set()
    suspender.join(timeout=5)
    closer.join(timeout=5)
    assert gc.isenabled(), "Shutdown must have the last word on GC state."


def test_reset_logs_memory_for_environment_and_components(
    make_env: Callable[..., Any],
) -> None:
    """Each reset boundary logs RSS/USS for the env and every component."""
    env = make_env()
    logged: dict[str, dict[str, float]] = {}
    env._log = lambda **kw: logged.setdefault(kw["prefix"], {}).update(
        kw["values"]
    )
    env.state = env.state.update(
        processes={"cam": SimpleNamespace(pid=os.getpid(), running=True)}
    )
    env._prepare_episode_transition(wait_for_done_delivery=False)
    memory = logged["memory"]
    for name in ("env", "cam"):
        for kind in ("rss_b", "uss_b"):
            assert (
                memory[f"{name}_{kind}"] > 0
            ), f"{name} {kind} must be logged."


def test_reset_memory_skips_vanished_components(
    make_env: Callable[..., Any],
) -> None:
    """A component that exited before the sample does not break the reset."""
    env = make_env()
    logged: dict[str, dict[str, float]] = {}
    env._log = lambda **kw: logged.setdefault(kw["prefix"], {}).update(
        kw["values"]
    )
    env.state = env.state.update(
        processes={"gone": SimpleNamespace(pid=2**22 + 12345, running=False)}
    )
    env._prepare_episode_transition(wait_for_done_delivery=False)
    assert "gone_rss_b" not in logged["memory"], "Dead pids are skipped."
    assert logged["memory"]["env_rss_b"] > 0, "Env memory is still logged."


def test_setup_and_close_log_memory_and_shutdown_collection(
    make_env: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single-episode run still samples memory and logs its collections."""
    env = make_env()
    logged: dict[str, dict[str, float]] = {}
    samples: list[str] = []
    env._log = lambda **kw: logged.setdefault(kw["prefix"], {}).update(
        kw["values"]
    )
    sample = env._log_process_memory
    monkeypatch.setattr(
        env, "_log_process_memory", lambda: (samples.append("x"), sample())
    )
    monkeypatch.setattr(env, "_dispatch_component_command", lambda **_: None)
    env.setup()
    assert samples, "Startup must sample memory without needing a reset."
    assert "env_rss_b" in "".join(logged["memory"]), "Env memory is logged."
    env.close()
    assert len(samples) >= 2, "Shutdown must sample memory too."
    assert {
        "gc_shutdown_collect_s",
        "gc_shutdown_collected_objects",
        "gc_shutdown_tracked_objects",
    } <= logged["timing"].keys(), "Shutdown collection must be reported."


def test_shutdown_stops_observations_before_collection(
    make_env: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slow cleanup cannot extend the final episode with extra rewards."""
    env = make_env()
    collected = []

    def collect(phase: str) -> dict[str, float]:
        assert env._closing.is_set(), "Stop new requests before collecting."
        assert env._rpc_calls_active == 0, "Drain existing requests first."
        feedback = env.get_obs("agent")
        assert feedback["run_done"], "Polls during cleanup must end the run."
        assert feedback["reward"] is None, "Cleanup must not produce rewards."
        collected.append(phase)
        return {}

    monkeypatch.setattr(env_module, "_collect_garbage", collect)
    env.close()
    assert collected == ["shutdown"], "Keep final garbage collection."
