"""WebSocket event broadcast hub for live sessions and experiment sweeps (9.5, 9.6)."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from fastapi import WebSocket


class StreamHub:
    """Thread-safe pub/sub hub bridging background training threads to FastAPI WebSockets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._channels: dict[
            str, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]
        ] = {}

    def subscribe(
        self, channel: str
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]:
        """Register a new WebSocket queue on ``channel``."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._channels.setdefault(channel, set()).add((loop, q))
        return loop, q

    def unsubscribe(
        self,
        channel: str,
        sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]],
    ) -> None:
        """Remove a WebSocket queue from ``channel``."""
        with self._lock:
            subs = self._channels.get(channel)
            if subs:
                subs.discard(sub)
                if not subs:
                    self._channels.pop(channel, None)

    def publish(self, channel: str, event: dict[str, Any]) -> None:
        """Push an event to all subscribers without blocking the calling thread (9.6).

        Critical events (FR-WS-04) never drop; if a slow client's queue is full,
        oldest ``move`` events are discarded to make room.
        """
        with self._lock:
            subs = list(self._channels.get(channel, ()))

        for loop, q in subs:
            if loop.is_closed():
                continue

            def _put(
                queue_ref: asyncio.Queue[dict[str, Any]] = q, payload: dict[str, Any] = event
            ) -> None:
                try:
                    queue_ref.put_nowait(payload)
                except asyncio.QueueFull:
                    if payload.get("type") == "move":
                        return
                    try:
                        queue_ref.get_nowait()
                        queue_ref.put_nowait(payload)
                    except Exception:
                        pass

            loop.call_soon_threadsafe(_put)


async def stream_websocket(
    websocket: WebSocket,
    hub: StreamHub,
    channel: str,
    initial_snapshot: dict[str, Any] | None = None,
) -> None:
    """Accept a WebSocket, send initial snapshot (FR-WS-02), and forward events."""
    await websocket.accept()
    sub = hub.subscribe(channel)
    _, q = sub
    try:
        if initial_snapshot is not None:
            await websocket.send_json(initial_snapshot)
        while True:
            event = await q.get()
            await websocket.send_json(event)
    except Exception:
        pass
    finally:
        hub.unsubscribe(channel, sub)


EventHub = StreamHub
stream_channel = stream_websocket
