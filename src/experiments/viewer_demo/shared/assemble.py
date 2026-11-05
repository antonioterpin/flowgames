"""Assemble and run the viewer demo from a list of component specs.

The generic wiring (specs, network, env/agents/process configs, port
preflight, teardown) lives in :mod:`flowgames.environment.assemble`; this
module adds what is demo-specific -- the launcher registry, the viewer agent,
the results directory, and the blocking run loop -- so ``setup_v0`` /
``setup_v1`` stay a thin description of *what* runs, not *how* it is wired.
"""

from __future__ import annotations

import os
import signal
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from experiments.shared.agents.sine import launch_sine_agent
from flowgames.actuation.actuator_launcher import launch_actuator
from flowgames.environment.assemble import (
    INFO_TOPIC,
    AgentSpec,
    ComponentSpec,
    build_agents_config,
    build_env_config,
    build_network,
    build_process_configs,
    collect_ports,
    force_kill_spawned,
    preflight_ports,
    zero_reward,
)
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.logging import attach_console
from flowgames.pids import track_current_process
from flowgames.rates import PULL_HEADROOM, pull_hz_for
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor
from flowgames.vision.camera_launcher import launch_camera

__all__ = [
    "CLOCK_TOPIC",
    "INFO_TOPIC",
    "PULL_HEADROOM",
    "AgentSpec",
    "ComponentSpec",
    "pull_hz_for",
    "run_demo",
]

# Simulated-time topic the environment publishes for itself. The demo's
# agents are open loop, so they are gated on it rather than left to step as
# fast as the RPC round-trip returns (issue #146).
CLOCK_TOPIC = "environment.clock"


# Launcher registry: every launch_fn_name a component/agent spec may reference.
LAUNCHER_FNS: dict[str, Any] = {
    "launch_camera": launch_camera,
    "launch_actuator": launch_actuator,
    "launch_torque_sensor": launch_torque_sensor,
    "launch_sine_agent": launch_sine_agent,
}

REWARD_FNS: dict[str, Any] = {"zero_reward": zero_reward}


def _pace_on_clock(agents: list[AgentSpec]) -> dict[str, Any]:
    """Gate every commanding agent on the environment clock, in place.

    A gated agent steps on a fresh tick and samples its waveform at the
    published simulated time, so the run's commands advance with simulated
    time instead of with however fast the RPC round-trip returns. The viewer
    is asynchronous and keeps pulling between ticks.

    Args:
        agents: The demo's agents; the asynchronous ones do not command.

    Returns:
        The environment's ``clock`` config block, ticking fast enough for
        every commanding agent to keep its declared command rate.

    Raises:
        ValueError: If no commanding agent declares a positive
            ``command_hz``, leaving no rate to tick at.
    """
    commanding = [spec for spec in agents if not spec.is_async]
    rates = [
        float(spec.config["command_hz"])
        for spec in commanding
        if float(spec.config.get("command_hz", 0.0)) > 0
    ]
    if not rates:
        raise ValueError(
            "The demo clock ticks at the agents' command rate, so at least "
            "one commanding agent must declare a positive command_hz."
        )
    for spec in commanding:
        spec.config["clock_topic"] = CLOCK_TOPIC
        spec.obs_spec = [
            *spec.obs_spec,
            {"topic": CLOCK_TOPIC, "include_age": False},
        ]
    return {"topic": CLOCK_TOPIC, "tick_hz": max(rates)}


def _add_viewer_agent(
    components: list[ComponentSpec],
    agents: list[AgentSpec],
    viewer_config: str | dict[str, Any],
) -> tuple[list[ComponentSpec], list[AgentSpec]]:
    """Register the viewer as an async, non-acting agent.

    Subscribes the env to each viewer topic a component publishes (via
    ``observe_topics``); env-published topics (the action) need none.
    """
    # the viewer pulls in flask/cv2; import only when wiring the viewer
    from flowgames.viewer.app import build_stream_config  # noqa: PLC0415

    cfg = (
        gg.load_configuration(viewer_config)
        if isinstance(viewer_config, str)
        else viewer_config
    )
    stream_cfg = build_stream_config(cfg)
    obs_topics = sorted(stream_cfg.topics)

    published = {
        topic: comp
        for comp in components
        for topic in comp.data_topics.values()
    }
    for topic in obs_topics:
        comp = published.get(topic)
        if comp is not None and topic not in comp.observe_topics:
            comp.observe_topics.append(topic)

    viewer_agent = AgentSpec(
        agent_id="viewer",
        config={"viewer_config": viewer_config},
        obs_spec=[
            {"topic": topic, "include_age": False} for topic in obs_topics
        ],
        is_async=True,
        launch_fn_name="launch_viewer_agent",
    )
    return components, [*agents, viewer_agent]


def run_demo(
    components: list[ComponentSpec],
    agents: list[AgentSpec],
    *,
    viewer_config: str | dict[str, Any] | None = None,
    env_name: str = "env",
    env_port: int = 2000,
    agent_rpc_port: int = 2222,
    experiment: str = "viewer_demo",
    training_run_name: str | None = None,
    max_episodes: int | None = None,
    max_steps_per_episode: int | None = None,
    reset_spec: list | None = None,
    run_seconds: float | None = None,
) -> Path:
    """Wire the network + env and run the demo until interrupted.

    Args:
        components: Bus nodes the env orchestrates.
        agents: Sine agents commanding the components.
        viewer_config: Viewer config path/dict to tap the bus, or ``None``.
        env_name: Environment node name.
        env_port: Environment node TinyROS port.
        agent_rpc_port: Environment-to-agent RPC port.
        experiment: Experiment name (logging).
        training_run_name: Run name (logging); defaults to a timestamp.
        max_episodes: End the run after this many episodes (None = unbounded).
        max_steps_per_episode: Agent steps per episode (None = unbounded).
        reset_spec: Reset steps run at each episode transition (e.g. an
            env-local sleep as an inter-episode gap); None = no resets.
        run_seconds: End the run after this many seconds (None = until
            interrupted). Used by the timing self-test for a bounded run.

    Returns:
        The run's results directory (``results/viewer_demo/<run>/``), holding
        the recorded log the timing check reads back.
    """
    # Assembly adds viewer observation topics and display settings to component
    # specs.  Isolate those mutations from caller-owned templates while the
    # input graph still contains only dataclasses and configuration containers.
    components, agents = deepcopy((components, agents))

    # Gate the commanding agents before their specs are read into the process
    # and agents configs below.
    clock_config = _pace_on_clock(agents)

    # Resolve the run identity once so the on-disk log dir and the logged
    # training-run name match. Every run leaves an inspectable JSONL log under
    # results/viewer_demo/<run>/ (no W&B account needed); set
    # FLOWGAMES_USE_WANDB=true to additionally stream to W&B.
    run_name = training_run_name or time.strftime("%Y%m%d-%H%M%S")
    results_dir = Path("results") / "viewer_demo" / run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    attach_console(scopes=["flowgames", "experiments"])
    # Register for post-crash recovery (`python -m flowgames.pids`); the
    # atexit hook removes the record on every clean exit.
    track_current_process(f"viewer_demo:{run_name}")
    gg.attach(
        gg.LocalStorageHandler(path=results_dir, name="jsonl"),
        scopes=["flowgames", "experiments"],
    )

    if viewer_config is not None:
        # the viewer pulls in flask/cv2; import only when wiring the viewer
        from flowgames.viewer.app import (  # noqa: PLC0415
            launch_viewer_agent,
        )

        LAUNCHER_FNS["launch_viewer_agent"] = launch_viewer_agent
        components, agents = _add_viewer_agent(
            components, agents, viewer_config
        )

    network = build_network(components, env_name, env_port)
    process_configs = build_process_configs(
        components, agents, default_agent_launch_fn="launch_sine_agent"
    )

    network_config = TinyNetworkConfig.load_from_config(config=network)
    env_config = build_env_config(
        components,
        env_name,
        experiment=experiment,
        training_run_name=run_name,
        # Off by default (the demo just streams); opt in to W&B so the
        # timing/dt metrics also land in the flowgames W&B project.
        use_wandb=_use_wandb(),
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        reset_spec=reset_spec,
    )
    env_config["clock"] = clock_config
    agents_config = build_agents_config(
        agents,
        rpc_port=agent_rpc_port,
        server_name="flowgames_viewer_demo",
    )

    # Every port the demo binds (nodes + agent RPC + viewer HTTP). Used both to
    # fail fast if one is taken and to guarantee they are freed on teardown.
    ports = collect_ports(
        network, agents_config, _viewer_extra_ports(viewer_config)
    )
    preflight_ports(ports)

    env = FlowGamesEnvironment(
        config=env_config,
        agents_config=agents_config,
        network_config=network_config,
        process_configs=process_configs,
        launcher_fns=LAUNCHER_FNS,
        reward_fns=REWARD_FNS,
    )

    # SIGTERM behaves like Ctrl-C so a `kill` unwinds cleanly through the
    # finally below (otherwise component/viewer processes are orphaned).
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    # A bounded run (the timing self-test) ends itself; the timer thread asks
    # for the same clean shutdown a Ctrl-C would.
    timer: threading.Timer | None = None
    if run_seconds is not None:
        timer = threading.Timer(
            run_seconds, env.request_shutdown, kwargs={"wait": False}
        )
        timer.daemon = True

    try:
        env.setup()
        if timer is not None:
            timer.start()
        env.wait_for_shutdown()
    except KeyboardInterrupt:
        pass
    finally:
        # Ignore further interrupts so teardown always runs to completion --
        # impatient repeated Ctrl-C must not abort the reap below.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if timer is not None:
            timer.cancel()
        _tear_down(env, results_dir, run_name)
    return results_dir


def _tear_down(
    env: FlowGamesEnvironment, results_dir: Path, run_name: str
) -> None:
    """Publish the run artifact, stop the env, reap, and finish logging.

    Args:
        env: The running environment.
        results_dir: The run's local log directory.
        run_name: The run identity the artifact is named after.
    """
    try:
        # Publish before the env teardown so the env-owned W&B handler is
        # still attached; the upload itself happens when goggles finishes,
        # with every captured payload on disk by then.
        _publish_run_artifact(results_dir, run_name)
    finally:
        try:
            env.request_shutdown(wait=True, timeout=30.0)
        finally:
            # Force-kill every process the env spawned (and its tree). The
            # cooperative "stop" can miss a node still starting up, and is
            # never sent to the viewer. Lingering TIME_WAIT sockets on the
            # ports are harmless -- portal's servers bind over them.
            try:
                force_kill_spawned(env, tag="viewer_demo")
            finally:
                # Always finish goggles last, even if reaping raised: this
                # is what drains the bus and flushes/finalizes the W&B
                # run(s).
                gg.finish()


def _viewer_extra_ports(
    viewer_config: str | dict[str, Any] | None,
) -> dict[int, str]:
    """The viewer's HTTP port for the preflight (empty without a viewer)."""
    if viewer_config is None:
        return {}
    cfg = (
        gg.load_configuration(viewer_config)
        if isinstance(viewer_config, str)
        else viewer_config
    )
    return {int(cfg.get("port", 9925)): "viewer HTTP"}


def _raise_keyboard_interrupt(_signum: int, _frame: Any) -> None:
    """SIGTERM handler: re-raise as KeyboardInterrupt to unwind the run."""
    raise KeyboardInterrupt


def _use_wandb() -> bool:
    """Whether this run opted into W&B (``FLOWGAMES_USE_WANDB``)."""
    return os.environ.get("FLOWGAMES_USE_WANDB", "").lower() in (
        "1",
        "true",
        "yes",
    )


def _publish_run_artifact(results_dir: Path, run_name: str) -> None:
    """Register the run's local log as a W&B artifact on shutdown.

    The local storage under ``results/viewer_demo/<run>/`` holds the run's
    exact data: metrics as JSONL and, with ``log_full_s``, the captured PIV
    pairs and the flow estimates as raw ``.npy``. With the
    ``FLOWGAMES_USE_WANDB`` opt-in that directory is uploaded byte-exact as
    a ``viewer-demo-run`` artifact of the run's family, so the data can be
    pulled back from W&B for postprocessing -- the same contract the
    dashboard gives its sessions. Runs before the env teardown so the
    env-owned W&B handler is still attached.

    Args:
        results_dir: The run's local log directory.
        run_name: The run identity the artifact is named after.
    """
    if not _use_wandb() or not results_dir.exists():
        return
    metrics = gg.get_logger(
        "flowgames.viewer_demo",
        scope="flowgames.viewer_demo",
        with_metrics=True,
        config_wandb={"node_id": "viewer_demo", "type": "episodes"},
    )
    # A path-mapping payload is the W&B artifact contract: the tree at
    # ``path`` is uploaded recursively. Artifacts are step-less in the
    # W&B integration; the local log stores the mapping as a manifest.
    metrics.artifact(
        {
            "path": str(results_dir),
            "name": f"viewer-demo-{run_name}",
            "type": "viewer-demo-run",
        },
        step=0,
        format="json",
        async_mode=False,
    )
