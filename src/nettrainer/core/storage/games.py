"""Game, move, record, and tile-ladder SQLite queries."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from nettrainer.core.storage.schema import TILE_LADDER_VALUES, utc_now_iso

if TYPE_CHECKING:
    import threading


class GameStorageMixin:
    """Persistence helpers for games, moves, records, and tile ladders."""

    if TYPE_CHECKING:
        _lock: threading.RLock
        _conn: sqlite3.Connection
        _records_cache: dict[tuple[Any, ...], dict[str, Any]]
        _records_cache_version: int

        def _data_version(self) -> int: ...
        def _run_write(self, fn: Any) -> Any: ...

    def create_game(
        self,
        *,
        game_id: str,
        player: str,
        seed: int,
        win_target: int,
        best_tile: int,
        session_id: str | None = None,
        run_id: str | None = None,
        agent_name: str | None = None,
        teacher: str | None = None,
        started_at: str | None = None,
    ) -> None:
        """Insert a new game row when a game starts (ARC-10)."""
        ts = started_at or utc_now_iso()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO games (
                    id, session_id, run_id, started_at, ended_at, player,
                    agent_name, teacher, seed, win_target, status, score,
                    best_tile, moves, assisted, invalid_attempts, best_agreement
                ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, 'playing', 0, ?, 0, 0, 0, NULL)
                """,
                (
                    game_id,
                    session_id,
                    run_id,
                    ts,
                    player,
                    agent_name,
                    teacher,
                    seed,
                    win_target,
                    best_tile,
                ),
            )

        self._run_write(_op)

    def append_game_moves(
        self,
        game_id: str,
        moves: list[tuple[int, int, int, int | None, int | None, str | None]],
        *,
        score: int,
        best_tile: int,
        move_count: int,
        invalid_attempts: int = 0,
        assisted: bool = False,
        best_agreement: float | None = None,
    ) -> None:
        """Atomically persist a batch of moves and update the parent game progress."""

        def _op(conn: sqlite3.Connection) -> None:
            if moves:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO game_moves
                        (game_id, n, direction, gain, spawn_cell, spawn_value, note)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(game_id, n, d, g, sc, sv, note) for n, d, g, sc, sv, note in moves],
                )
            conn.execute(
                """
                UPDATE games
                SET score = ?, best_tile = ?, moves = ?, invalid_attempts = ?,
                    assisted = ?, best_agreement = COALESCE(?, best_agreement)
                WHERE id = ?
                """,
                (
                    score,
                    best_tile,
                    move_count,
                    invalid_attempts,
                    1 if assisted else 0,
                    best_agreement,
                    game_id,
                ),
            )

        self._run_write(_op)

    def finish_game(
        self,
        game_id: str,
        *,
        status: str,
        score: int,
        best_tile: int,
        moves: int,
        invalid_attempts: int = 0,
        assisted: bool = False,
        best_agreement: float | None = None,
        ended_at: str | None = None,
    ) -> None:
        """Mark a game as won, lost, or abandoned."""
        ts = ended_at or utc_now_iso()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE games
                SET status = ?, score = ?, best_tile = ?, moves = ?,
                    invalid_attempts = ?, assisted = ?,
                    best_agreement = COALESCE(?, best_agreement),
                    ended_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    score,
                    best_tile,
                    moves,
                    invalid_attempts,
                    1 if assisted else 0,
                    best_agreement,
                    ts,
                    game_id,
                ),
            )

        self._run_write(_op)

    def get_game(self, game_id: str) -> dict[str, Any] | None:
        """Return a single game row as a dictionary, or None if not found."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_game_moves(self, game_id: str) -> list[dict[str, Any]]:
        """Return all persisted moves for a game ordered by move number."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM game_moves WHERE game_id = ? ORDER BY n ASC",
                (game_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_games(
        self,
        *,
        status: str | None = None,
        player: str | None = None,
        agent_name: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List stored games newest first with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if player:
            clauses.append("player = ?")
            params.append(player)
        if agent_name:
            clauses.append("agent_name = ?")
            params.append(agent_name)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM games {where} ORDER BY started_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def abandon_stale_games(self, max_age_hours: int = 24) -> int:
        """Mark playing games older than ``max_age_hours`` as abandoned (FR-AGT-13)."""
        cutoff = (datetime.now(UTC) - timedelta(hours=max_age_hours)).isoformat()
        now = utc_now_iso()

        def _op(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                UPDATE games
                SET status = 'abandoned', ended_at = ?
                WHERE status = 'playing' AND started_at < ?
                """,
                (now, cutoff),
            )
            return cur.rowcount

        return int(self._run_write(_op))

    def get_records(
        self,
        *,
        player: str,
        win_target: int,
        agent_name: str | None = None,
        assisted: bool | None = False,
    ) -> dict[str, Any]:
        """Compute all-time records and tile ladder for one player and win target (4.6)."""
        clauses = ["player = ?", "win_target = ?"]
        params: list[Any] = [player, win_target]
        if agent_name is not None:
            clauses.append("agent_name = ?")
            params.append(agent_name)
        if assisted is not None:
            clauses.append("assisted = ?")
            params.append(1 if assisted else 0)
        where = " AND ".join(clauses)

        ladder_tiles = [t for t in TILE_LADDER_VALUES if t <= win_target]
        cache_key = (player, win_target, agent_name, assisted)
        ladder_cols = "".join(
            f", COALESCE(SUM(best_tile >= {int(t)}), 0) AS ladder_{int(t)}" for t in ladder_tiles
        )

        with self._lock:
            version = self._data_version()
            if version != self._records_cache_version:
                self._records_cache.clear()
                self._records_cache_version = version
            cached = self._records_cache.get(cache_key)
            if cached is not None:
                return {**cached, "tile_ladder": dict(cached["tile_ladder"])}

            row = self._conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_games,
                    COALESCE(MAX(score), 0) AS best_score,
                    COALESCE(MAX(best_tile), 0) AS best_tile,
                    COALESCE(MAX(moves), 0) AS longest_game,
                    COALESCE(MAX(best_agreement), 0.0) AS best_agreement{ladder_cols}
                FROM games
                WHERE {where}
                """,
                params,
            ).fetchone()
            ladder: dict[int, int] = {
                t: (int(row[f"ladder_{int(t)}"]) if row else 0) for t in ladder_tiles
            }
            result = self._records_result(player, agent_name, win_target, assisted, row, ladder)
            self._records_cache[cache_key] = result
            return {**result, "tile_ladder": dict(ladder)}

    @staticmethod
    def _records_result(
        player: str,
        agent_name: str | None,
        win_target: int,
        assisted: bool | None,
        row: Any,
        ladder: dict[int, int],
    ) -> dict[str, Any]:
        """Format an aggregate ``games`` SQL row and tile ladder into a records dict."""
        return {
            "player": player,
            "agent_name": agent_name,
            "win_target": win_target,
            "assisted": assisted,
            "total_games": int(row["total_games"]) if row else 0,
            "best_score": int(row["best_score"]) if row else 0,
            "best_tile": int(row["best_tile"]) if row else 0,
            "longest_game": int(row["longest_game"]) if row else 0,
            "best_agreement": float(row["best_agreement"]) if row else 0.0,
            "tile_ladder": ladder,
        }

    def get_all_records(
        self,
        *,
        player: str | None = None,
        win_target: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return grouped records per (player, agent_name, win_target, assisted)."""
        clauses: list[str] = []
        params: list[Any] = []
        if player:
            clauses.append("player = ?")
            params.append(player)
        if win_target is not None:
            clauses.append("win_target = ?")
            params.append(win_target)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            groups = self._conn.execute(
                f"""
                SELECT DISTINCT player, agent_name, win_target, assisted
                FROM games
                {where}
                ORDER BY player, agent_name, win_target, assisted
                """,
                params,
            ).fetchall()

        return [
            self.get_records(
                player=str(g["player"]),
                win_target=int(g["win_target"]),
                agent_name=g["agent_name"],
                assisted=bool(g["assisted"]),
            )
            for g in groups
        ]

    def reset_records(self) -> None:
        """Delete all stored games and moves (FR-REC-09)."""

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM game_moves")
            conn.execute("DELETE FROM games")

        self._run_write(_op)

    def insert_game(
        self,
        *,
        game_id: str,
        session_id: str | None = None,
        run_id: str | None = None,
        player: str = "teacher",
        agent_name: str | None = None,
        teacher: str | None = None,
        seed: int = 0,
        win_target: int = 32768,
        status: str = "playing",
        score: int = 0,
        best_tile: int = 0,
        moves: int = 0,
        assisted: bool = False,
        invalid_attempts: int = 0,
        best_agreement: float | None = None,
    ) -> None:
        """Compatibility alias forwarding to :meth:`create_game`."""
        self.create_game(
            game_id=game_id,
            player=player,
            seed=seed,
            win_target=win_target,
            session_id=session_id,
            run_id=run_id,
            agent_name=agent_name,
            teacher=teacher,
            best_tile=best_tile,
        )

    def update_game(
        self,
        game_id: str,
        *,
        status: str | None = None,
        score: int | None = None,
        best_tile: int | None = None,
        moves: int | None = None,
        assisted: bool | None = None,
        invalid_attempts: int | None = None,
        best_agreement: float | None = None,
        ended_at: str | None = None,
    ) -> None:
        """Update only the non-None columns on a ``games`` row."""
        fields: list[str] = []
        params: list[Any] = []
        for col, val in (
            ("status", status),
            ("score", score),
            ("best_tile", best_tile),
            ("moves", moves),
            ("invalid_attempts", invalid_attempts),
            ("best_agreement", best_agreement),
            ("ended_at", ended_at),
        ):
            if val is not None:
                fields.append(f"{col} = ?")
                params.append(val)
        if assisted is not None:
            fields.append("assisted = ?")
            params.append(1 if assisted else 0)
        if not fields:
            return
        params.append(game_id)

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(f"UPDATE games SET {', '.join(fields)} WHERE id = ?", params)

        self._run_write(_op)

    def insert_game_moves(
        self,
        rows: list[tuple[str, int, int, int, int | None, int | None, str | None]],
    ) -> None:
        """Bulk-upsert pre-formatted move tuples into ``game_moves``."""
        if not rows:
            return

        def _op(conn: sqlite3.Connection) -> None:
            conn.executemany(
                """
                INSERT OR REPLACE INTO game_moves
                    (game_id, n, direction, gain, spawn_cell, spawn_value, note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        self._run_write(_op)

    def get_records_grouped(
        self,
        *,
        player: str | None = None,
        win_target: int | None = None,
    ) -> list[dict[str, Any]]:
        """Compatibility alias forwarding to :meth:`get_all_records`."""
        return self.get_all_records(player=player, win_target=win_target)
