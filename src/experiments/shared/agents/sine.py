r"""Launcher for sinusoidal control agents in FlowGames experiments."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import portal
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.types import FlowGamesAction
from flowgames.utils import POLLING_TIME_S, flag_to_bool

# How long to wait between re-polls while no fresh clock tick has
# arrived. A wait granularity, not a rate: it bounds tick latency, it
# paces nothing. Derived from the tick rate rather than fixed, so the
# jitter it adds stays a fraction of a tick instead of growing with the
# rate -- and so two ticks can never land between polls, which would
# lose one to the freshness protocol. Capped and floored because each
# poll is an RPC round-trip, not a local spin: polling far faster loads
# the environment's RPC server and adds more jitter than it removes.
MAX_TICK_WAIT_S: float = 0.002
TICK_WAIT_FRACTION: float = 0.1
MIN_TICK_WAIT_S: float = 0.0002

# Nudge for the command-slot division: a tick that lands exactly on a
# slot boundary must count as that slot, and binary floats put such a
# tick a few ULPs either side of it.
_SLOT_EPS: float = 1e-9


def tick_wait_for(tick_hz: float) -> float:
    """Poll granularity for an agent gated on a ``tick_hz`` clock.

    Args:
        tick_hz: The environment clock's tick rate, or ``0`` when the
            agent does not know it (then the cap applies).

    Returns:
        A wait bounded to a fraction of the tick period, capped so a
        slow clock does not idle and floored so a fast one does not
        flood the RPC server.
    """
    if tick_hz <= 0.0:
        return MAX_TICK_WAIT_S
    return max(
        MIN_TICK_WAIT_S, min(MAX_TICK_WAIT_S, TICK_WAIT_FRACTION / tick_hz)
    )


@dataclass(frozen=True)
class _SineConfig:
    """Validated sine-agent settings used by the control loop."""

    agent_id: str
    action_topic: str
    motor_ids: list[int]
    amplitudes: list[float]
    frequencies: list[float]
    biases: list[float]
    period: float
    clock_topic: str | None
    tick_wait_s: float


def _parse_sine_config(config: dict[str, Any]) -> _SineConfig:
    """Validate and normalize a sine-agent configuration.

    Args:
        config: Raw sine-agent configuration values.

    Returns:
        The validated settings consumed by the sine control loop.

    Raises:
        ValueError: If per-actuator values have inconsistent lengths or an
            amplitude and bias exceed the normalized command range.
    """
    n_actuators = int(config.get("n_actuators", 1))
    motor_ids_param = config.get("motor_ids")
    if motor_ids_param is None:
        motor_ids = list(range(n_actuators))
    else:
        motor_ids = [int(motor_id) for motor_id in motor_ids_param]
        if len(motor_ids) != n_actuators:
            raise ValueError(
                f"Parameter 'motor_ids' length ({len(motor_ids)}) "
                f"does not match n_actuators ({n_actuators})"
            )

    amplitudes = _as_list(config.get("amp", 0.5), n_actuators, "amp")
    frequencies = _as_list(config.get("freq_hz", 1.0), n_actuators, "freq_hz")
    biases = _as_list(config.get("bias", 0.0), n_actuators, "bias")
    for index, (bias, amplitude) in enumerate(zip(biases, amplitudes)):
        if bias + abs(amplitude) > 1.0 or bias - abs(amplitude) < -1.0:
            raise ValueError(
                f"Actuator {index}: invalid amplitude/bias: bias={bias}, "
                f"amp={amplitude}. Constraint: abs(bias) + abs(amp) <= 1.0"
            )

    command_hz = float(config.get("command_hz", 0.0))
    clock_topic = config.get("clock_topic")
    return _SineConfig(
        agent_id=str(config["agent_id"]),
        action_topic=str(config["action_topic"]),
        motor_ids=motor_ids,
        amplitudes=amplitudes,
        frequencies=frequencies,
        biases=biases,
        period=1.0 / command_hz if command_hz > 0.0 else 0.0,
        clock_topic=str(clock_topic) if clock_topic is not None else None,
        tick_wait_s=float(
            config.get(
                "tick_wait_s",
                tick_wait_for(float(config.get("tick_hz", 0.0))),
            )
        ),
    )


def _wait_until_ready(
    client: Any,
    agent_id: str,
    episode_terminated: bool,
) -> tuple[bool, bool]:
    """Poll observations until ready or the run ends.

    Args:
        client: Portal client used to request agent observations.
        agent_id: Identifier passed to the observation RPC.
        episode_terminated: Whether an episode boundary has already been seen.

    Returns:
        A pair containing the run-done flag and updated episode-boundary flag.

    Raises:
        RuntimeError: If the environment returns no observation feedback.
    """
    while True:
        feedback = client.get_obs(agent_id).result()
        if feedback is None:
            raise RuntimeError(f"Agent '{agent_id}' received None feedback")
        if flag_to_bool(feedback.get("run_done", False)):
            return True, episode_terminated
        if flag_to_bool(feedback.get("episode_done", False)):
            episode_terminated = True
        if flag_to_bool(feedback.get("ready", False)):
            return False, episode_terminated
        time.sleep(POLLING_TIME_S)


def _pace(next_tick: float | None, period: float) -> float | None:
    """Wait for the next steady-rate command deadline.

    Args:
        next_tick: Existing monotonic deadline, or ``None`` before the first
            paced command.
        period: Desired interval between command deadlines in seconds. A
            non-positive value disables pacing.

    Returns:
        The following command deadline, or the unchanged value when pacing is
        disabled.
    """
    if period <= 0.0:
        return next_tick
    now = time.perf_counter()
    if next_tick is None:
        next_tick = now
    elif now < next_tick:
        time.sleep(next_tick - now)
    return max(next_tick + period, time.perf_counter())


def _sine_commands(settings: _SineConfig, elapsed_s: float) -> list[float]:
    """Compute one command value per configured actuator.

    Args:
        settings: Validated amplitudes, biases, and frequencies.
        elapsed_s: Time since the current episode started, in seconds.

    Returns:
        One normalized command value per configured actuator.
    """
    commands: list[float] = []
    for bias, amplitude, frequency_hz in zip(
        settings.biases,
        settings.amplitudes,
        settings.frequencies,
    ):
        phase_value = (
            amplitude
            if frequency_hz == 0.0
            else amplitude * math.sin(2.0 * math.pi * frequency_hz * elapsed_s)
        )
        commands.append(float(bias + phase_value))
    return commands


def _publish_commands(
    client: Any, settings: _SineConfig, elapsed_s: float
) -> None:
    """Publish the sine commands sampled at ``elapsed_s``.

    Args:
        client: Portal client used to submit the action RPC.
        settings: Validated settings naming the motors and action topic.
        elapsed_s: Time the sine is sampled at, in seconds.
    """
    commands = _sine_commands(settings, elapsed_s)
    action_value = {
        str(settings.motor_ids[i]): value for i, value in enumerate(commands)
    }
    action = FlowGamesAction(
        agent_id=settings.agent_id,
        actions={settings.action_topic: action_value},
    )
    client.perform_action(action.to_dict()).result()


def _run_clock_paced(client: Any, settings: _SineConfig) -> int:
    """Gate on the environment clock; act at ``command_hz``.

    The clock gates the loop: a step needs a complete delivery (the clock
    topic fresh since the last step), and anything else -- partial
    deliveries between ticks, not-ready during episode transitions -- is
    waited out at ``tick_wait_s``. That is what stops an agent with no
    sensor requirements from spinning at RPC speed (issue #146).

    Acting is separate. With ``command_hz`` unset the agent acts on every
    tick, as before. Set, it acts only once ``1 / command_hz`` of
    *simulated* time has passed since its last action, so the control
    rate is decoupled from the clock's time resolution and its episode
    budget. Ticks in between are consumed and skipped; the actuator holds
    its last command, which is the zero-order hold a real controller has.

    The decision uses the published simulated time, never the wall clock,
    so a run stays reproducible from phase 0.

    Args:
        client: Portal client used for the observation and action RPCs.
        settings: Validated settings with a non-``None`` ``clock_topic``.

    Returns:
        Exit code 0 when the environment reports the run done.

    Raises:
        RuntimeError: If the environment returns no observation feedback.
    """
    assert (
        settings.clock_topic is not None
    ), "clock-paced loop requires a clock_topic"
    period = settings.period  # 0.0 => act on every tick
    epoch: float | None = None
    last_slot: int | None = None
    while True:
        feedback = client.get_obs(settings.agent_id).result()
        if feedback is None:
            raise RuntimeError(
                f"Agent '{settings.agent_id}' received None feedback"
            )
        if flag_to_bool(feedback.get("run_done", False)):
            return 0

        obs = feedback.get("observation") or {}
        if not (
            flag_to_bool(feedback.get("ready", False))
            and flag_to_bool(feedback.get("complete", False))
            and settings.clock_topic in obs
        ):
            time.sleep(settings.tick_wait_s)
            continue

        now = float(obs[settings.clock_topic])
        # An episode restarts the clock at 0, so a time before the epoch
        # is a new episode: re-anchor and act from phase 0 again.
        if epoch is None or now < epoch:
            epoch, last_slot = now, None
        if period > 0.0:
            # Derive the slot from the grid rather than from the last
            # action. Anchoring on the last action accumulates the
            # comparison's floating-point error, which both drops actions
            # at a slot boundary and shifts every later one off the grid.
            slot = int((now - epoch) / period + _SLOT_EPS)
            if slot == last_slot:
                continue
            last_slot = slot
        _publish_commands(client, settings, now)


def _run_wall_clock(client: Any, settings: _SineConfig) -> int:
    """Free-run on wall-clock time, optionally limited to ``command_hz``.

    Args:
        client: Portal client used for the observation and action RPCs.
        settings: Validated settings; ``period`` paces the loop (0 = as
            fast as the RPC allows).

    Returns:
        Exit code 0 when the environment reports the run done.
    """
    # Anchor the sine phase to the first ready observation of each episode.
    # The reset / torque-reference window before an episode starts is
    # jitter-dependent, so this keeps every episode reproducible from phase 0.
    t_start: float | None = None
    episode_terminated = True  # The first ready observation starts episode 0.
    next_tick: float | None = None

    while True:
        run_done, episode_terminated = _wait_until_ready(
            client, settings.agent_id, episode_terminated
        )
        if run_done:
            return 0

        # Consume the episode boundary exactly once, on its first ready obs.
        if episode_terminated or t_start is None:
            t_start = time.perf_counter()
            next_tick = None  # Reset the rate schedule across episodes.
            episode_terminated = False

        # Rate limit: pace commands to ``command_hz`` on a steady tick schedule,
        # then sample the sine at the (post-wait) tick time.
        next_tick = _pace(next_tick, settings.period)

        _publish_commands(client, settings, time.perf_counter() - t_start)


def launch_sine_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    _: TinyNetworkConfig,
) -> int:
    r"""Launch a sinusoidal agent.

    Generates sinusoidal commands, one per actuator:

    .. math::

        u_i(t) = \text{bias}_i + \text{amp}_i \cdot
                 \sin(2\pi \cdot \text{freq\_hz}_i \cdot t)

    Parameters can be scalars (broadcast to all actuators) or lists
    (per-actuator).

    The time base ``t`` depends on the configuration:

    - With ``clock_topic`` set, the agent steps once per fresh tick of
      that environment-produced topic and samples the sine at the
      published simulated time. The environment's clock rate paces the
      whole loop, so the agent cannot exhaust the episode step budget by
      polling faster (issue #146).
    - Without ``clock_topic``, the agent free-runs on wall-clock time
      anchored to the first ready observation of each episode, at most
      at ``command_hz`` commands per second (0 = unlimited).

    Args:
        config: Agent config dictionary.
        agents_config: AgentsConfig instance.
        _: TinyNetworkConfig (unused).

    Returns:
        Exit code (0 = clean exit, non-zero = error).

    Raises:
        ValueError: If parameters are invalid or mismatched.
    """
    settings = _parse_sine_config(config)

    client = portal.Client(
        f"127.0.0.1:{agents_config.env_agent_rpc_port}",
        name=f"sine-agent-{settings.agent_id}",
        logging=False,
        maxinflight=1,  # Ensure the agent sends only one request at a time.
    )

    if settings.clock_topic is not None:
        return _run_clock_paced(client, settings)
    return _run_wall_clock(client, settings)


def _as_list(param: Any, n: int, name: str) -> list[float]:
    """Broadcast a scalar to ``n`` values, or validate a list of len ``n``.

    Args:
        param: Scalar value or per-actuator sequence to normalize.
        n: Required number of output values.
        name: Configuration field name used in validation errors.

    Returns:
        A float value for each actuator.

    Raises:
        ValueError: If a supplied sequence does not contain exactly ``n``
            values or a value cannot be converted to ``float``.
    """
    if isinstance(param, (list, tuple)):
        values = [float(x) for x in param]
        if len(values) != n:
            raise ValueError(
                f"Parameter '{name}' list length ({len(values)}) "
                f"does not match n_actuators ({n})"
            )
        return values
    return [float(param)] * n
