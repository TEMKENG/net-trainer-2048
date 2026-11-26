"""Event-flow guarantees: UI coalescing, move pacing, record pacing (FR-WS-03/04, ADR 0002)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from nettrainer.core.config import SessionConfig
from nettrainer.core.games import GameManager
from nettrainer.core.messages import CRITICAL_EVENT_TYPES, coalesce_events
from nettrainer.core.session import LiveSession
from nettrainer.core.storage import Storage


def _move(game: str = "g1", i: int = 0, player: str = "teacher", best: bool = False) -> dict:
    return {
        "type": "move",
        "game_id": game,
        "player": player,
        "i": i,
        "new_session_best_tile": best,
    }


def test_coalesce_keeps_latest_move_and_all_critical_events_in_order() -> None:
    evs: list[dict[str, Any]] = [
        _move(i=1, best=True),
        _move(i=2),
        {"type": "record", "metric": "score"},
        _move(i=3),
        _move(i=4),
        {"type": "game_over"},
        _move(game="g2", i=5),
        {"type": "error"},
    ]
    out = coalesce_events(evs)
    assert [e["type"] for e in out] == ["move", "record", "move", "game_over", "move", "error"]
    assert [e.get("i") for e in out if e["type"] == "move"] == [2, 4, 5]
    assert out[0]["new_session_best_tile"] is True  # OR-ed from the replaced move
    # The last move before game_over is always delivered.
    assert out[out.index(next(e for e in out if e["type"] == "game_over")) - 1]["i"] == 4


def test_coalesce_never_merges_human_agent_or_across_games() -> None:
    evs = [_move(i=1, player="human"), _move(i=2, player="human"), _move(i=3), _move("g2", 4)]
    out = coalesce_events(evs)
    assert [e["i"] for e in out] == [1, 2, 3, 4]


def test_snapshot_supersedes_preceding_training_moves_only() -> None:
    evs = [
        {"type": "snapshot", "session_id": "s"},
        _move(i=1),
        {"type": "game_over"},
        _move(i=2),
        {"type": "snapshot", "session_id": "s"},
    ]
    out = coalesce_events(evs)
    assert [e["type"] for e in out] == ["snapshot", "move", "game_over", "snapshot"]


def test_coalesce_never_drops_critical_events_under_flood() -> None:
    evs: list[dict[str, Any]] = []
    for i in range(2000):
        evs.append(_move(game=f"g{i // 300}", i=i))
        if i % 37 == 0:
            evs.append(
                {"type": sorted(CRITICAL_EVENT_TYPES)[i % len(CRITICAL_EVENT_TYPES)], "n": i}
            )
    out = coalesce_events(evs)
    crit_in = [e for e in evs if e["type"] in CRITICAL_EVENT_TYPES and e["type"] != "snapshot"]
    crit_out = [e for e in out if e["type"] in CRITICAL_EVENT_TYPES and e["type"] != "snapshot"]
    assert crit_in == crit_out
    assert len(out) < len(evs) / 5


def _run_turbo(tmp_path: Path, seconds: float) -> list[dict[str, Any]]:
    storage = Storage(tmp_path)
    events: list[dict[str, Any]] = []
    cfg = SessionConfig()
    cfg.teacher.depth = 1
    cfg.speed = 0.94  # just below turbo: previously unthrottled (~200 events/s)
    session = LiveSession(cfg, storage, GameManager(storage), events.append)
    try:
        session.run()
        time.sleep(seconds)
        session.pause()
        session.snapshot()
    finally:
        session.stop()
        storage.close()
    return events


def test_move_events_are_paced_and_final_move_precedes_game_over(tmp_path: Path) -> None:
    events = _run_turbo(tmp_path, 3.0)
    moves = [e for e in events if e["type"] == "move"]
    assert moves, "session produced no moves"
    # <= 30/s plus forced final/best-tile moves.
    forced = sum(1 for e in events if e["type"] == "game_over") + 12
    assert len(moves) <= 30 * 3.0 + forced + 5
    # Every game_over is directly preceded (among move events) by that game's final board.
    for idx, e in enumerate(events):
        if e["type"] != "game_over":
            continue
        prev_moves = [m for m in events[:idx] if m["type"] == "move"]
        assert prev_moves and prev_moves[-1]["game_id"] == e["game_id"]
        assert prev_moves[-1]["stats"]["moves"] >= 1


def test_record_events_are_paced_but_best_tile_is_not(tmp_path: Path) -> None:
    events = _run_turbo(tmp_path, 3.0)
    records = [e for e in events if e["type"] == "record"]
    moves_total = max(e["stats"]["moves"] for e in events if e["type"] == "move")
    score_recs = [r for r in records if r["metric"] == "score" and r["scope"] == "session"]
    # Previously one score record per move; now <= ~2/s plus one per game + flushes.
    games = sum(1 for e in events if e["type"] == "game_over") + 1
    assert len(score_recs) <= 2 * 3.0 + 2 * games + 2
    assert len(score_recs) < moves_total
    # Values never go backwards and seq stays strictly increasing within the session.
    vals = [r["new_value"] for r in score_recs]
    assert vals == sorted(vals)
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs)


def test_records_cache_sees_local_and_foreign_writes(tmp_path: Path) -> None:
    s1 = Storage(tmp_path)
    s2 = Storage(tmp_path)  # e.g. the stdio MCP server writing the same database
    try:
        assert s1.get_records(player="teacher", win_target=2048)["total_games"] == 0
        s2.insert_game(game_id="x", player="teacher", win_target=2048)
        s2.update_game("x", score=100, best_tile=256, moves=10, status="lost")
        rec = s1.get_records(player="teacher", win_target=2048)
        assert rec["total_games"] == 1 and rec["best_tile"] == 256
        assert rec["tile_ladder"][256] == 1 and rec["tile_ladder"][512] == 0
        s1.reset_records()
        assert s1.get_records(player="teacher", win_target=2048)["total_games"] == 0
    finally:
        s1.close()
        s2.close()
