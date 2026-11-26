"""Cross-layer event contract tests (FR-WS-04, ordering, seq, backend parity)."""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any

import pytest

from nettrainer.core.messages import (
    COALESCABLE_EVENT_TYPES,
    CRITICAL_EVENT_TYPES,
    EVENT_TYPES,
    EventSequencer,
    is_critical_event,
)


def test_every_event_type_is_classified() -> None:
    assert set(EVENT_TYPES) == CRITICAL_EVENT_TYPES | COALESCABLE_EVENT_TYPES
    assert not (CRITICAL_EVENT_TYPES & COALESCABLE_EVENT_TYPES)
    assert is_critical_event({"type": "game_over"})
    assert not is_critical_event({"type": "move"})


def test_sequencer_is_strictly_monotonic_across_threads() -> None:
    seq = EventSequencer()
    seen: list[int] = []
    lock = threading.Lock()

    def work() -> None:
        for _ in range(500):
            n = seq.stamp({"type": "move", "seq": 0})["seq"]
            with lock:
                seen.append(n)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(seen) == list(range(1, 2001))


def test_every_event_type_has_a_backend_signal() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from nettrainer.gui.backend import EVENT_SIGNALS, TrainerBackend

    assert set(EVENT_SIGNALS) == set(EVENT_TYPES)
    for name in EVENT_SIGNALS.values():
        assert hasattr(TrainerBackend, name)


def test_stream_hub_never_drops_critical_events_and_keeps_order() -> None:
    pytest.importorskip("fastapi")
    from nettrainer.service.stream import StreamHub

    async def scenario() -> list[dict[str, Any]]:
        hub = StreamHub()
        _, q = hub.subscribe("s", limit=8)
        for i in range(100):
            hub.publish("s", {"type": "move", "i": i})
            if i % 10 == 9:
                hub.publish("s", {"type": "game_over", "i": i})
        hub.publish("s", {"type": "error", "code": "X"})
        await asyncio.sleep(0.05)  # let call_soon_threadsafe callbacks run
        out = []
        while not q.empty():
            out.append(q.get_nowait())
        return out

    out = asyncio.run(scenario())
    types = [e["type"] for e in out]
    assert types.count("game_over") == 10
    assert types[-1] == "error"
    seqs = [e["seq"] for e in out]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    # Newest moves survive; oldest were shed.
    moves = [e["i"] for e in out if e["type"] == "move"]
    assert moves and moves[-1] == 99
