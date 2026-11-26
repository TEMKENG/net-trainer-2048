"""SQLite persistence and data-folder file management (D-06, ARC-07).

Only this module touches the SQLite database and the data directory.
Uses WAL mode and a 5-second busy timeout so worker, service, and stdio MCP
processes can share the database safely.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sweeps (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  space_json TEXT NOT NULL,
  status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  sweep_id TEXT NOT NULL REFERENCES sweeps(id),
  config_json TEXT NOT NULL,
  threads INTEGER NOT NULL,
  status TEXT NOT NULL,
  val_acc REAL,
  val_loss REAL,
  score_mean REAL,
  best_tile INTEGER,
  wins INTEGER,
  seconds REAL,
  model_path TEXT
);
CREATE TABLE IF NOT EXISTS epochs (
  run_id TEXT NOT NULL REFERENCES runs(id),
  epoch INTEGER NOT NULL,
  train_loss REAL,
  val_loss REAL,
  val_acc REAL,
  PRIMARY KEY (run_id, epoch)
);
CREATE TABLE IF NOT EXISTS games (
  id TEXT PRIMARY KEY,
  session_id TEXT,
  run_id TEXT REFERENCES runs(id),
  started_at TEXT NOT NULL,
  ended_at TEXT,
  player TEXT NOT NULL,
  agent_name TEXT,
  teacher TEXT,
  seed INTEGER NOT NULL,
  win_target INTEGER NOT NULL,
  status TEXT NOT NULL,
  score INTEGER NOT NULL,
  best_tile INTEGER NOT NULL,
  moves INTEGER NOT NULL,
  assisted INTEGER NOT NULL DEFAULT 0,
  invalid_attempts INTEGER NOT NULL DEFAULT 0,
  best_agreement REAL
);
CREATE TABLE IF NOT EXISTS game_moves (
  game_id TEXT NOT NULL REFERENCES games(id),
  n INTEGER NOT NULL,
  direction INTEGER NOT NULL,
  gain INTEGER NOT NULL,
  spawn_cell INTEGER,
  spawn_value INTEGER,
  note TEXT,
  PRIMARY KEY (game_id, n)
);
CREATE INDEX IF NOT EXISTS idx_games_player_target ON games(player, win_target, status);
CREATE INDEX IF NOT EXISTS idx_games_agent ON games(agent_name, win_target, assisted);
CREATE INDEX IF NOT EXISTS idx_runs_sweep ON runs(sweep_id);
"""

TILE_LADDER_VALUES: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


class StorageBusyError(RuntimeError):
    """Raised when SQLite remains locked past the 5-second busy timeout (3.8)."""


class Storage:
    """SQLite and filesystem storage manager for 2048 Net Trainer.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     s = Storage(Path(d))
        ...     s.close()
    """

    def __init__(self, data_dir: Path | str, in_memory: bool = False) -> None:
        self.data_dir = Path(data_dir)
        self.in_memory = in_memory
        self._lock = threading.RLock()
        self.writable = True
        # Cache for get_records(): valid until a local write or a commit by another
        # connection (detected via PRAGMA data_version). Keeps records off the hot path.
        self._records_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._records_cache_version: int = -1

        if not in_memory:
            try:
                self.data_dir.mkdir(parents=True, exist_ok=True)
                (self.data_dir / "models").mkdir(exist_ok=True)
                (self.data_dir / "data").mkdir(exist_ok=True)
                (self.data_dir / "logs").mkdir(exist_ok=True)
                db_target = str(self.data_dir / "nettrainer.sqlite")
            except OSError:
                self.writable = False
                self.in_memory = True
                db_target = ":memory:"
        else:
            db_target = ":memory:"

        self._conn = sqlite3.connect(db_target, timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def model_path(self, run_id: str) -> Path:
        """Return the file path for a saved model checkpoint."""
        return self.data_dir / "models" / f"{run_id}.pt"

    def dataset_path(
        self, teacher: str, depth: int, samples: int, seed: int, win_target: int
    ) -> Path:
        """Return the cache file path for a generated teacher dataset."""
        return self.data_dir / "data" / f"{teacher}-{depth}-{samples}-{seed}-{win_target}.npz"

    def exam_path(self, teacher: str, depth: int, size: int, seed: int, version: int) -> Path:
        """Return the cache file path for a Learning Lens exam set."""
        return self.data_dir / "data" / f"exam-v{version}-{teacher}-{depth}-{size}-{seed}.npz"

    def logs_dir(self) -> Path:
        """Return the structured JSON log folder path."""
        return self.data_dir / "logs"

    def _data_version(self) -> int:
        row = self._conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row else 0

    def _run_write(self, fn: Any) -> Any:
        with self._lock:
            self._records_cache.clear()
            try:
                result = fn(self._conn)
                self._conn.commit()
                return result
            except sqlite3.OperationalError as exc:
                self._conn.rollback()
                if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                    raise StorageBusyError("SQLite database is busy") from exc
                raise
            except Exception:
                self._conn.rollback()
                raise

    # ── Games & Moves ────────────────────────────────────────────────────────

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

    # ── Records & Tile Ladder ────────────────────────────────────────────────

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

            # Single aggregate query (was 1 + one COUNT per ladder tile).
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

        out: list[dict[str, Any]] = []
        for g in groups:
            out.append(
                self.get_records(
                    player=str(g["player"]),
                    win_target=int(g["win_target"]),
                    agent_name=g["agent_name"],
                    assisted=bool(g["assisted"]),
                )
            )
        return out

    def reset_records(self) -> None:
        """Delete all stored games and moves (FR-REC-09)."""

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM game_moves")
            conn.execute("DELETE FROM games")

        self._run_write(_op)

    # ── Sweeps, Runs, Epochs ─────────────────────────────────────────────────

    def create_sweep(self, sweep_id: str, space: dict[str, Any], status: str = "running") -> None:
        """Insert a new sweep record."""
        now = utc_now_iso()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO sweeps (id, created_at, space_json, status) VALUES (?, ?, ?, ?)",
                (sweep_id, now, json.dumps(space), status),
            )

        self._run_write(_op)

    def update_sweep_status(self, sweep_id: str, status: str) -> None:
        """Update a sweep's status."""

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute("UPDATE sweeps SET status = ? WHERE id = ?", (status, sweep_id))

        self._run_write(_op)

    def save_run(
        self,
        *,
        run_id: str,
        sweep_id: str,
        config: dict[str, Any],
        threads: int,
        status: str,
        val_acc: float | None,
        val_loss: float | None,
        score_mean: float | None,
        best_tile: int,
        wins: int,
        seconds: float,
        model_path: str | None,
        epochs: list[dict[str, Any]],
    ) -> None:
        """Atomically save a finished run and all its epoch metrics."""

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    id, sweep_id, config_json, threads, status, val_acc,
                    val_loss, score_mean, best_tile, wins, seconds, model_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    sweep_id,
                    json.dumps(config),
                    threads,
                    status,
                    val_acc,
                    val_loss,
                    score_mean,
                    best_tile,
                    wins,
                    seconds,
                    model_path,
                ),
            )
            if epochs:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO epochs (run_id, epoch, train_loss, val_loss, val_acc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            int(ep["epoch"]),
                            ep.get("train_loss"),
                            ep.get("val_loss"),
                            ep.get("val_acc"),
                        )
                        for ep in epochs
                    ],
                )

        self._run_write(_op)

    def get_sweep(self, sweep_id: str) -> dict[str, Any] | None:
        """Load a sweep along with its runs and epoch histories."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM sweeps WHERE id = ?", (sweep_id,)).fetchone()
            if row is None:
                return None
            sweep = dict(row)
            sweep["space"] = json.loads(sweep["space_json"])
            runs = self._conn.execute(
                "SELECT * FROM runs WHERE sweep_id = ? ORDER BY rowid ASC",
                (sweep_id,),
            ).fetchall()
            run_list: list[dict[str, Any]] = []
            for r in runs:
                rd = dict(r)
                rd["config"] = json.loads(rd["config_json"])
                ep_rows = self._conn.execute(
                    "SELECT epoch, train_loss, val_loss, val_acc FROM epochs "
                    "WHERE run_id = ? ORDER BY epoch ASC",
                    (rd["id"],),
                ).fetchall()
                rd["epochs"] = [dict(e) for e in ep_rows]
                run_list.append(rd)
            sweep["runs"] = run_list
            return sweep

    def list_sweeps(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored sweeps newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sweeps ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["space"] = json.loads(d["space_json"])
                out.append(d)
            return out

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Return a single run row with parsed config and epochs."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            rd = dict(row)
            rd["config"] = json.loads(rd["config_json"])
            ep_rows = self._conn.execute(
                "SELECT epoch, train_loss, val_loss, val_acc FROM epochs "
                "WHERE run_id = ? ORDER BY epoch ASC",
                (run_id,),
            ).fetchall()
            rd["epochs"] = [dict(e) for e in ep_rows]
            return rd

    # ---- Compatibility helpers ---------------------------------------------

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
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if score is not None:
            fields.append("score = ?")
            params.append(score)
        if best_tile is not None:
            fields.append("best_tile = ?")
            params.append(best_tile)
        if moves is not None:
            fields.append("moves = ?")
            params.append(moves)
        if assisted is not None:
            fields.append("assisted = ?")
            params.append(1 if assisted else 0)
        if invalid_attempts is not None:
            fields.append("invalid_attempts = ?")
            params.append(invalid_attempts)
        if best_agreement is not None:
            fields.append("best_agreement = ?")
            params.append(best_agreement)
        if ended_at is not None:
            fields.append("ended_at = ?")
            params.append(ended_at)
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

    def get_runs_for_sweep(self, sweep_id: str) -> list[dict[str, Any]]:
        sweep = self.get_sweep(sweep_id)
        return list(sweep["runs"]) if sweep is not None else []

    def get_records_grouped(
        self,
        *,
        player: str | None = None,
        win_target: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.get_all_records(player=player, win_target=win_target)
