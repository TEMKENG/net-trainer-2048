"""SQLite schema, connection setup, and core ``StorageBase`` utilities."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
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


class StorageBase:
    """Connection lifecycle, WAL configuration, path helpers, and write helper."""

    def __init__(self, data_dir: Path | str, in_memory: bool = False) -> None:
        """Open the SQLite database (WAL mode) and create data subdirectories if writable."""
        self.data_dir = Path(data_dir)
        self.in_memory = in_memory
        self._lock = threading.RLock()
        self.writable = True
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
        """Read ``PRAGMA data_version`` to detect commits made by other connections."""
        row = self._conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row else 0

    def _run_write(self, fn: Any) -> Any:
        """Execute a transactional write, invalidating the records cache and mapping lock errors."""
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
