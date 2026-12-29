"""Sweep, run, and epoch SQLite queries."""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING, Any

from nettrainer.core.storage.schema import utc_now_iso

if TYPE_CHECKING:
    import threading


class SweepStorageMixin:
    """Persistence helpers for hyperparameter sweeps, runs, and epoch metrics."""

    if TYPE_CHECKING:
        _lock: threading.RLock
        _conn: sqlite3.Connection

        def _run_write(self, fn: Any) -> Any: ...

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

    def get_runs_for_sweep(self, sweep_id: str) -> list[dict[str, Any]]:
        """Compatibility helper returning the ``runs`` list for ``sweep_id``."""
        sweep = self.get_sweep(sweep_id)
        return list(sweep["runs"]) if sweep is not None else []
