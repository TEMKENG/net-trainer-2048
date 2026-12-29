"""WebSocket event broadcast hub for live sessions and experiment sweeps (9.5, 9.6)."""

from __future__ import annotations

import asyncio
import collections
import threading
from typing import Any

from fastapi import WebSocket

from nettrainer.core.messages import EventSequencer, is_critical_event

QUEUE_SOFT_LIMIT = 256


class EventQueue(asyncio.Queue):  # type: ignore[type-arg]
    """Unbounded asyncio queue that sheds the *oldest* non-critical events (FR-WS-04).

    When more than ``limit`` coalescable events (``move``/``sweep_progress``) are
    waiting for a slow client, the oldest of them is discarded. Critical events
    (``game_over``, ``record``, ``error``, ...) are never dropped or reordered.
    """

    def __init__(self, limit: int = QUEUE_SOFT_LIMIT) -> None:
        """Initialize the queue with a soft cap on queued coalescable events."""
        self.limit = limit
        self.dropped = 0
        self._coalescable = 0
        super().__init__(maxsize=0)

    def _init(self, maxsize: int) -> None:
        """Initialize the backing deque for FIFO ordering with selective shedding."""
        self._queue: collections.deque[dict[str, Any]] = collections.deque()

    def _get(self) -> dict[str, Any]:
        """Pop the oldest event and decrement the coalescable count when applicable."""
        item = self._queue.popleft()
        if not is_critical_event(item):
            self._coalescable -= 1
        return item

    def _put(self, item: dict[str, Any]) -> None:
        """Append ``item``, dropping the oldest non-critical event when over ``limit``."""
        self._queue.append(item)
        if is_critical_event(item):
            return
        self._coalescable += 1
        if self._coalescable <= self.limit:
            return
        # Too many waiting moves: shed the oldest one, keep everything else in order.
        for idx, queued in enumerate(self._queue):
            if not is_critical_event(queued):
                del self._queue[idx]
                self._coalescable -= 1
                self.dropped += 1
                return


Subscription = tuple[asyncio.AbstractEventLoop, EventQueue]


class StreamHub:
    """Thread-safe pub/sub hub bridging background training threads to FastAPI WebSockets."""

    def __init__(self) -> None:
        """Initialize empty channel subscriber sets and per-channel sequencers."""
        self._lock = threading.Lock()
        self._channels: dict[str, set[Subscription]] = {}
        self._sequencers: dict[str, EventSequencer] = {}

    def _sequencer(self, channel: str) -> EventSequencer:
        """Return or create the monotonic sequencer for ``channel``."""
        with self._lock:
            seq = self._sequencers.get(channel)
            if seq is None:
                seq = self._sequencers[channel] = EventSequencer()
            return seq

    def subscribe(self, channel: str, limit: int = QUEUE_SOFT_LIMIT) -> Subscription:
        """Register a new WebSocket queue on ``channel``."""
        loop = asyncio.get_running_loop()
        q = EventQueue(limit)
        with self._lock:
            self._channels.setdefault(channel, set()).add((loop, q))
        return loop, q

    def unsubscribe(self, channel: str, sub: Subscription) -> None:
        """Remove a WebSocket queue from ``channel``."""
        with self._lock:
            subs = self._channels.get(channel)
            if subs:
                subs.discard(sub)
                if not subs:
                    self._channels.pop(channel, None)

    def stamp(self, channel: str, event: dict[str, Any]) -> dict[str, Any]:
        """Stamp a strictly increasing per-channel ``seq`` onto a copy of ``event``."""
        stamped = dict(event)
        self._sequencer(channel).stamp(stamped)
        return stamped

    def publish(self, channel: str, event: dict[str, Any]) -> None:
        """Push an event to all subscribers without blocking the calling thread (9.6).

        Every event receives a monotonic per-channel ``seq``. Slow clients lose the
        oldest ``move`` events first; critical events are never dropped (FR-WS-04).
        """
        stamped = self.stamp(channel, event)
        with self._lock:
            subs = list(self._channels.get(channel, ()))

        for loop, q in subs:
            if loop.is_closed():
                continue
            loop.call_soon_threadsafe(q.put_nowait, stamped)


async def stream_websocket(
    websocket: WebSocket,
    hub: StreamHub,
    channel: str,
    initial_snapshot: dict[str, Any] | None = None,
) -> None:
    """Accept a WebSocket, send initial snapshot (FR-WS-02), and forward events."""
    await websocket.accept()
    # Stamp the snapshot before subscribing so every later event has a larger seq.
    snapshot = hub.stamp(channel, initial_snapshot) if initial_snapshot is not None else None
    sub = hub.subscribe(channel)
    _, q = sub
    try:
        if snapshot is not None:
            await websocket.send_json(snapshot)
        while True:
            event = await q.get()
            await websocket.send_json(event)
    except Exception:
        pass
    finally:
        hub.unsubscribe(channel, sub)


EventHub = StreamHub
stream_channel = stream_websocket
