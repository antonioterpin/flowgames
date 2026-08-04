"""Bounded, observable TinyROS publishing for FlowGames nodes.

TinyROS calls Portal inline.  Once Portal reaches ``maxinflight``, its
``Client.call`` waits without a deadline, allowing one slow subscriber to
stall a real-time producer and every subscriber after it.  This module keeps
that wait off producer threads and gives each subscription an independent,
bounded dispatcher.
"""

from __future__ import annotations

import concurrent.futures
import queue
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import goggles as gg
import portal
from tinyros import TinyNetworkConfig, TinyNode

_clock = time.perf_counter

LATEST_QUEUE_CAPACITY = 1
RELIABLE_QUEUE_CAPACITY = 16
TRANSPORT_LOG_INTERVAL_S = 1.0
TRANSPORT_WARNING_INTERVAL_S = 5.0
TRANSPORT_WORKER_JOIN_TIMEOUT_S = 1.0
LIFECYCLE_DELIVERY_TIMEOUT_S = 2.0


class PublishCoalescedError(RuntimeError):
    """Raised on a delivery future replaced by a newer hot-topic value."""


class TransportClosedError(RuntimeError):
    """Raised when delivery cannot continue because the node is closing."""


class TransportQueueFullError(RuntimeError):
    """Raised when a reliable topic has exhausted its bounded queue."""


@dataclass(frozen=True)
class DeliveryWaitResult:
    """Outcome of waiting for a fan-out publish under one shared deadline."""

    completed: int
    failed: int
    timed_out: int
    results: tuple[Any, ...]


@dataclass(frozen=True)
class _Envelope:
    """One queued subscriber delivery and its caller-visible future."""

    message: Any
    future: concurrent.futures.Future[Any]


def wait_for_delivery(
    futures: Iterable[Any],
    *,
    timeout_s: float,
    logger: Any | None,
    context: str,
) -> DeliveryWaitResult:
    """Wait for fan-out delivery using one deadline, not one per future.

    Args:
        futures: Objects exposing ``result(timeout=...)``.
        timeout_s: Total budget shared by the complete fan-out.
        logger: Goggles logger used for failures and timeout visibility.
        context: Human-readable description included in diagnostics.

    Returns:
        Counts and successful callback results in input order.
    """
    pending = list(futures)
    deadline = _clock() + max(0.0, timeout_s)
    completed = 0
    failed = 0
    timed_out = 0
    results: list[Any] = []

    for future in pending:
        remaining = max(0.0, deadline - _clock())
        try:
            results.append(future.result(timeout=remaining))
        except TimeoutError:
            timed_out += 1
        except Exception as error:
            failed += 1
            if logger is not None:
                logger.warning(
                    f"Delivery failed for {context}: "
                    f"{type(error).__name__}: {error}"
                )

    completed = len(results)
    if timed_out > 0 and logger is not None:
        logger.warning(
            f"Delivery timed out for {context}: {timed_out} unfinished "
            f"subscriber(s) after {timeout_s:.3f}s."
        )

    return DeliveryWaitResult(
        completed=completed,
        failed=failed,
        timed_out=timed_out,
        results=tuple(results),
    )


class _SubscriberDispatcher:
    """Serial delivery worker dedicated to exactly one subscription."""

    def __init__(
        self,
        *,
        topic: str,
        subscriber: str,
        callback_name: str,
        client: portal.Client,
        reliable: bool,
        logger: Any,
    ) -> None:
        self.topic = topic
        self.subscriber = subscriber
        self.callback_name = callback_name
        self.key = f"{topic}->{subscriber}.{callback_name}"
        self._client = client
        self._reliable = reliable
        capacity = (
            RELIABLE_QUEUE_CAPACITY if reliable else LATEST_QUEUE_CAPACITY
        )
        self._queue: queue.Queue[_Envelope] = queue.Queue(maxsize=capacity)
        self._logger = logger
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last_warning_at = float("-inf")
        self._backpressure_started_at: float | None = None

        self._attempted_total = 0
        self._dispatched_total = 0
        self._completed_total = 0
        self._dropped_total = 0
        self._coalesced_total = 0
        self._failed_total = 0
        self._in_flight_depth = 0
        self._backpressure_count_total = 0
        self._backpressure_s_total = 0.0

        self._worker = threading.Thread(
            target=self._run,
            name=f"flowgames-transport-{subscriber}-{callback_name}",
            daemon=True,
        )
        self._worker.start()

    def submit(
        self, message: Any
    ) -> tuple[concurrent.futures.Future[Any], bool]:
        """Enqueue without waiting for Portal or a subscriber callback."""
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        envelope = _Envelope(message=message, future=future)
        evicted: _Envelope | None = None
        error: Exception | None = None
        warn = False
        backpressure_started = False

        with self._lock:
            self._attempted_total += 1
            if self._stop.is_set():
                self._failed_total += 1
                error = TransportClosedError(
                    f"Transport is closed for {self.key}"
                )
            else:
                try:
                    self._queue.put_nowait(envelope)
                except queue.Full:
                    backpressure_started, warn = (
                        self._start_backpressure_locked()
                    )
                    if self._reliable:
                        self._dropped_total += 1
                        error = TransportQueueFullError(
                            f"Reliable transport queue is full for {self.key}"
                        )
                    else:
                        try:
                            evicted = self._queue.get_nowait()
                        except queue.Empty:
                            # The worker restored capacity between the failed
                            # put and this replacement attempt.
                            self._queue.put_nowait(envelope)
                        else:
                            self._queue.task_done()
                            self._dropped_total += 1
                            self._coalesced_total += 1
                            self._queue.put_nowait(envelope)

        if error is not None:
            future.set_exception(error)
        if evicted is not None:
            evicted.future.set_exception(
                PublishCoalescedError(
                    f"Newer value replaced pending delivery for {self.key}"
                )
            )
        if warn:
            self._logger.warning(
                f"Transport backpressure for {self.key}; "
                f"policy={'bounded-reliable' if self._reliable else 'latest-value'}."
            )
        return future, backpressure_started

    def _start_backpressure_locked(self) -> tuple[bool, bool]:
        """Begin pressure; return ``(new episode, warning due)``."""
        now = _clock()
        started = False
        if self._backpressure_started_at is None:
            self._backpressure_started_at = now
            self._backpressure_count_total += 1
            started = True
        if now - self._last_warning_at < TRANSPORT_WARNING_INTERVAL_S:
            return started, False
        self._last_warning_at = now
        return started, True

    def _end_backpressure_locked(self) -> None:
        """Close the active backpressure episode when capacity returns."""
        if self._backpressure_started_at is None:
            return
        self._backpressure_s_total += _clock() - self._backpressure_started_at
        self._backpressure_started_at = None

    def _run(self) -> None:
        """Dispatch queued messages and resolve their proxy futures."""
        while not self._stop.is_set():
            try:
                envelope = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if self._stop.is_set():
                self._drop_on_shutdown(envelope)
                continue

            with self._lock:
                self._end_backpressure_locked()
                self._dispatched_total += 1
                self._in_flight_depth = 1

            try:
                callback = getattr(self._client, self.callback_name)
                remote_future = callback(envelope.message)
                result = remote_future.result()
            except Exception as error:
                with self._lock:
                    self._failed_total += 1
                if not envelope.future.done():
                    envelope.future.set_exception(error)
                self._warn_failure(error)
            else:
                with self._lock:
                    self._completed_total += 1
                if not envelope.future.done():
                    envelope.future.set_result(result)
            finally:
                with self._lock:
                    self._in_flight_depth = 0
                self._queue.task_done()

    def _warn_failure(self, error: Exception) -> None:
        """Rate-limit subscriber failures while keeping counters exact."""
        now = _clock()
        with self._lock:
            if now - self._last_warning_at < TRANSPORT_WARNING_INTERVAL_S:
                return
            self._last_warning_at = now
        self._logger.warning(
            f"Transport delivery failed for {self.key}: "
            f"{type(error).__name__}: {error}"
        )

    def _drop_on_shutdown(self, envelope: _Envelope) -> None:
        """Resolve one item removed after shutdown was requested."""
        with self._lock:
            self._dropped_total += 1
        if not envelope.future.done():
            envelope.future.set_exception(
                TransportClosedError(
                    f"Transport closed before delivery for {self.key}"
                )
            )
        self._queue.task_done()

    def stop(self) -> None:
        """Reject queued work; closing Portal releases any in-flight RPC."""
        dropped: list[_Envelope] = []
        with self._lock:
            self._stop.set()
            while True:
                try:
                    envelope = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._queue.task_done()
                self._dropped_total += 1
                dropped.append(envelope)
            self._end_backpressure_locked()
        for envelope in dropped:
            if not envelope.future.done():
                envelope.future.set_exception(
                    TransportClosedError(
                        f"Transport closed before delivery for {self.key}"
                    )
                )

    def join(self, timeout_s: float) -> None:
        """Wait at most ``timeout_s`` for this daemon worker."""
        self._worker.join(timeout=max(0.0, timeout_s))

    def is_alive(self) -> bool:
        """Return whether the dispatcher worker remains active."""
        return self._worker.is_alive()

    def snapshot(self) -> dict[str, int | float]:
        """Return an atomic health snapshot, including active pressure time."""
        with self._lock:
            backpressure_s = self._backpressure_s_total
            if self._backpressure_started_at is not None:
                backpressure_s += _clock() - self._backpressure_started_at
            return {
                "attempted_total": self._attempted_total,
                "dispatched_total": self._dispatched_total,
                "completed_total": self._completed_total,
                "dropped_total": self._dropped_total,
                "coalesced_total": self._coalesced_total,
                "failed_total": self._failed_total,
                "in_flight_depth": self._in_flight_depth,
                "queue_depth": self._queue.qsize(),
                "backpressure_count_total": self._backpressure_count_total,
                "backpressure_s_total": backpressure_s,
            }


class _TransportManager:
    """Own all per-subscription dispatchers and Goggles health emission."""

    def __init__(
        self,
        *,
        node_name: str,
        targets: dict[str, list[tuple[str, str, str]]],
        clients: dict[str, portal.Client],
        reliable_topics: set[str],
        logger: Any,
    ) -> None:
        self._node_name = node_name
        self._logger = logger
        self._started_at = _clock()
        self._last_log_at = float("-inf")
        self._log_step = 0
        self._log_lock = threading.Lock()
        self._dispatchers: dict[str, list[_SubscriberDispatcher]] = {}

        for topic, topic_targets in targets.items():
            self._dispatchers[topic] = [
                _SubscriberDispatcher(
                    topic=topic,
                    subscriber=subscriber,
                    callback_name=callback_name,
                    client=clients[client_key],
                    reliable=topic in reliable_topics,
                    logger=logger,
                )
                for client_key, subscriber, callback_name in topic_targets
            ]

    def publish(
        self, topic: str, message: Any
    ) -> list[concurrent.futures.Future[Any]]:
        """Fan out by bounded enqueue only, then periodically log health."""
        dispatchers = self._dispatchers.get(topic)
        if dispatchers is None:
            self._logger.warning(
                f"{self._node_name}: No subscribers for topic '{topic}'"
            )
            return []
        submissions = [dispatcher.submit(message) for dispatcher in dispatchers]
        futures = [future for future, _started in submissions]
        self.log_health(force=any(started for _future, started in submissions))
        return futures

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        """Return per-topic/per-subscriber delivery health."""
        return {
            dispatcher.key: dispatcher.snapshot()
            for dispatchers in self._dispatchers.values()
            for dispatcher in dispatchers
        }

    def log_health(self, *, force: bool) -> None:
        """Emit periodic or forced transport metrics directly via Goggles."""
        with self._log_lock:
            now = _clock()
            if not force and now - self._last_log_at < TRANSPORT_LOG_INTERVAL_S:
                return
            self._last_log_at = now
            for key, values in self.snapshot().items():
                self._logger.dictionary(
                    name=f"{self._node_name}/transport/{key}",
                    data=values,
                    step=self._log_step,
                    custom_step={"time": now - self._started_at},
                )
            self._log_step += 1

    def stop(self) -> None:
        """Stop accepting work and reject all queued deliveries."""
        for dispatchers in self._dispatchers.values():
            for dispatcher in dispatchers:
                dispatcher.stop()

    def join(self, timeout_s: float) -> None:
        """Join every worker under one total deadline."""
        deadline = _clock() + max(0.0, timeout_s)
        for dispatchers in self._dispatchers.values():
            for dispatcher in dispatchers:
                dispatcher.join(deadline - _clock())

    def workers_alive(self) -> bool:
        """Return whether any dispatcher has not stopped."""
        return any(
            dispatcher.is_alive()
            for dispatchers in self._dispatchers.values()
            for dispatcher in dispatchers
        )


class FlowGamesNode(TinyNode):
    """TinyROS node with isolated, bounded, observable publishing."""

    def __init__(
        self,
        *,
        name: str,
        network_config: TinyNetworkConfig,
        reliable_topics: Iterable[str] = (),
    ) -> None:
        """Initialize a node and its per-subscription dispatchers.

        Args:
            name: Node name present in ``network_config``.
            network_config: TinyROS network topology.
            reliable_topics: Ordered control/lifecycle topics that must not
                use latest-value coalescing.
        """
        self._reliable_topics = set(reliable_topics)
        self._transport_targets: dict[str, list[tuple[str, str, str]]] = {}
        self._transport_shutdown = False
        self.transport_logger = gg.get_logger(
            f"flowgames.transport.{name}",
            scope=f"flowgames.transport.{name}",
            with_metrics=True,
            config_wandb={"node_id": name, "type": "transport"},
        )
        super().__init__(name=name, network_config=network_config)
        self._transport = _TransportManager(
            node_name=name,
            targets=self._transport_targets,
            clients=self.clients,
            reliable_topics=self._reliable_topics,
            logger=self.transport_logger,
        )

    def _setup_publishing(self) -> None:
        """Give every topic/subscriber pair its own one-in-flight client."""
        published_topics = self.network_config.get_publishers_for_node(
            self.name
        )
        for topic_name, subscriptions in published_topics.items():
            self.topic_calls[topic_name] = []
            self._transport_targets[topic_name] = []
            for index, subscription in enumerate(subscriptions):
                subscriber = self.network_config.get_node_by_name(
                    subscription.actor
                )
                address = f"{subscriber.host}:{subscriber.port}"
                client_key = (
                    f"{address}|{topic_name}|{subscription.actor}|"
                    f"{subscription.cb_name}|{index}"
                )
                self.clients[client_key] = portal.Client(
                    address,
                    name=(
                        f"{self.name} -> {subscription.actor} "
                        f"[{topic_name}]"
                    ),
                    maxinflight=1,
                )
                self.topic_calls[topic_name].append(
                    (client_key, subscription.cb_name)
                )
                self._transport_targets[topic_name].append(
                    (
                        client_key,
                        subscription.actor,
                        subscription.cb_name,
                    )
                )

    def publish(
        self, topic: str, message: Any
    ) -> list[concurrent.futures.Future[Any]]:
        """Publish by bounded enqueue, isolated for every subscriber."""
        return self._transport.publish(topic, message)

    def transport_health_snapshot(
        self,
    ) -> dict[str, dict[str, int | float]]:
        """Return exact delivery health for diagnostics and tests."""
        return self._transport.snapshot()

    def log_transport_health(self, *, force: bool = True) -> None:
        """Flush the current transport health through Goggles."""
        self._transport.log_health(force=force)

    def transport_workers_alive(self) -> bool:
        """Return whether any per-subscriber dispatcher is still alive."""
        return self._transport.workers_alive()

    def shutdown(self) -> None:
        """Close transport idempotently and under bounded worker joins."""
        if self._transport_shutdown:
            return
        self._transport_shutdown = True
        transport = getattr(self, "_transport", None)
        if transport is not None:
            transport.stop()
        try:
            super().shutdown()
        finally:
            if transport is not None:
                transport.join(TRANSPORT_WORKER_JOIN_TIMEOUT_S)
                transport.log_health(force=True)
