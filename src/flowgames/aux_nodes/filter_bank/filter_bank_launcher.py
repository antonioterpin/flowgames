"""Launcher for the FilterBankPublisher node.

Tutorial / how to configure publishing
--------------------------------------

This launcher runs a FilterBankPublisher that:
- receives raw values on its input topic,
- applies a stateful filter function on every incoming sample,
- publishes filtered values either at a fixed rate or event-driven.

Important behavior:
- The filter is advanced for each incoming sample in ``on_input``.
- If ``sampling_hz > 0``, publishing is timer-based at that rate.
- Timer mode drops missed slots after a stall and resumes one period after
    completion; it never replays a catch-up burst.
- If ``sampling_hz`` is omitted or ``0``, publishing happens immediately
    inside ``on_input`` (no timer-based sampling).
- On ``start_episode``, the node calls ``filter_fn(None)`` to bootstrap an
    initial value and publishes it at episode start.
- Filter reset is explicit: the environment must send
  ``FlowGamesCmd(command="reset_filter_bank")`` on the node command topic.

Config keys used by this launcher
---------------------------------

Required:
  - name (str):
      TinyROS node name.
  - info_topic (str):
      Topic used for lifecycle/status messages
      (ready / fatal / terminated).
  - output_topic (str):
      Topic where filtered values are published.
  - first_episode_number (int):
      Initial episode number used by ComponentNode lifecycle handling.

Optional:
  - sampling_hz (float | int):
      Publish rate in Hz. Use ``sampling_hz > 0`` for timer-based publishing.
      If omitted or ``0``, publishing is event-driven in ``on_input``.
  - publish (bool):
      If True, publish filtered output values. Default: True.
  - log (bool):
      If True, log input values (event-based) and output values.
      Output logging follows sampling mode. Default: True.

Runtime parameter:
  - filter_fn_factory (callable):
      Factory returning a callable stateful filter instance.
      The returned callable is invoked as ``filter(value) -> filtered_value``.
      It must also handle ``value=None`` and return the initial bootstrap value
      for episode start.

Example configuration
---------------------
config = {
    "name": "flowgames.aux.filter_bank",
    "info_topic": "/info",
    "output_topic": "/filter/torque",
    "sampling_hz": 100.0,
    "first_episode_number": 0,
}

Event-driven example (no sampling)
----------------------------------
config = {
    "name": "flowgames.aux.filter_bank",
    "info_topic": "/info",
    "output_topic": "/filter/filtered_action",
    "first_episode_number": 0,
}

Example factory
---------------
def build_filter():
    alpha = 0.2
    y = None

    def ema(x):
        nonlocal y
        y = x if y is None else alpha * x + (1.0 - alpha) * y
        return y

    return ema
"""

from __future__ import annotations

import time
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.aux_nodes.filter_bank.publisher import (
    FilterBankPublisher,
    FilterFnFactory,
)
from flowgames.aux_nodes.filter_bank.utils import input_checks
from flowgames.environment.types import FlowGamesInfo
from flowgames.logging import (
    create_component_loggers,
    get_loggers,
    set_loggers,
)
from flowgames.utils import (
    POLLING_TIME_S,
    advance_periodic_deadline,
    align_to_period_grid,
)

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


def launch_filter_bank(
    config: dict[str, Any],
    _: AgentsConfig,
    network_config: TinyNetworkConfig,
    *,
    filter_fn_factory: FilterFnFactory,
) -> None:
    """Launch a filter bank publisher.

    Args:
        config: Node configuration dictionary.
        _: AgentsConfig (unused).
        network_config: TinyROS network configuration.
        filter_fn_factory:
            Factory that returns a callable filter instance for this node.

    Notes:
        - Filter reset is command-driven, not automatic on episode boundaries.
        - ``sampling_hz > 0`` enables timer-based publishing.
        - A late timer publishes once, drops missed slots, and re-anchors.
        - Missing/zero ``sampling_hz`` enables publish-on-input mode.
    """
    input_checks(config, network_config, filter_fn_factory)

    name = str(config["name"])
    info_topic = str(config["info_topic"])
    should_publish = bool(config.get("publish", True))
    should_log = bool(config.get("log", True))
    if not should_publish and not should_log:
        raise ValueError(
            "Invalid filter bank config: both publish and log are "
            "disabled. Enable at least one."
        )

    run_start_time = config.get("run_start_time")
    global summary_logger, episodic_logger
    _summary_logger, _episodic_logger = create_component_loggers(
        name=name,
        first_episode_number=config["first_episode_number"],
        run_start_time=run_start_time,
    )
    set_loggers(_summary_logger, _episodic_logger)
    summary_logger, episodic_logger = get_loggers()
    assert (
        summary_logger is not None
    ), "summary_logger is None in filter_bank_launcher"
    assert (
        episodic_logger is not None
    ), "episodic_logger is None in filter_bank_launcher"

    if run_start_time is None:
        summary_logger.warning(
            f"Missing 'run_start_time' in config for node '{name}'. "
            "Defaulting to current time.perf_counter()."
        )

    sampling_hz = float(config.get("sampling_hz", 0.0))
    timer_mode = sampling_hz > 0.0
    period = 1.0 / sampling_hz if timer_mode else 0.0

    summary_logger.info(
        f"Launching FilterBankPublisher node '{name}' with "
        f"timer_mode={timer_mode}, sampling_hz={sampling_hz}, "
        f"publish={should_publish}, log={should_log}."
    )

    publisher = FilterBankPublisher(
        name=name,
        network_config=network_config,
        config=config,
        filter_fn_factory=filter_fn_factory,
        publish_on_input=(not timer_mode and should_publish),
    )

    publisher.ready()

    # Synchronize initial publish time with run_start_time. In event-driven
    # mode period is 0, so there is no grid to align to -- the helper leaves the
    # anchor unchanged (a naive `while next_sample < now: next_sample += period`
    # loop would spin forever on a zero-length step; see issue #36).
    now = time.perf_counter()
    anchor = run_start_time if run_start_time is not None else now
    next_publish = align_to_period_grid(anchor, now, period)

    try:
        with gg.GracefulShutdown() as g:
            while not publisher.is_stopping and not g.stop:
                now = time.perf_counter()

                if timer_mode and now >= next_publish:
                    publisher.publish_output()
                    next_publish = advance_periodic_deadline(
                        deadline=next_publish,
                        period=period,
                        completed_at=time.perf_counter(),
                    )

                time.sleep(POLLING_TIME_S)
    except Exception as e:
        assert (
            summary_logger is not None
        ), "summary_logger is None in filter_bank_launcher exception handler"
        summary_logger.error(f"Exception in filter bank launcher: {e}")
        for future in publisher.publish(
            info_topic,
            FlowGamesInfo(
                node_id=name,
                state="fatal",
                error_message=str(e),
            ).to_dict(),
        ):
            future.result()
    finally:
        assert (
            summary_logger is not None
        ), "summary_logger is None in filter_bank_launcher finally block"
        if not publisher.is_stopping:
            try:
                publisher.stop()
            except Exception as e:
                summary_logger.error(
                    f"Error while stopping filter bank node '{publisher.name}': error:{e}"
                )
        for future in publisher.publish(
            info_topic,
            FlowGamesInfo(node_id=name, state="terminated").to_dict(),
        ):
            future.result()
        summary_logger.info("Filter bank node has been stopped.")
        gg.finish()
