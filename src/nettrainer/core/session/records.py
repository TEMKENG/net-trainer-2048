"""Record tracking, pacing, and snapshot building for ``LiveSession``."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from nettrainer.core.engine import board_to_list
from nettrainer.core.games import GameManager, GameRecord
from nettrainer.core.messages import (
    BestTileTriple,
    DecisionPath,
    GameOverEvent,
    RecordEvent,
    RecordSummary,
    SnapshotEvent,
)
from nettrainer.core.storage import Storage

if TYPE_CHECKING:
    from nettrainer.core.config import SessionConfig
    from nettrainer.core.lens import LensController
    from nettrainer.core.model import Net2048, PredictionResult
    from nettrainer.core.training import ReplayBuffer

EventCallback = Callable[[dict[str, Any]], None]

# ADR 0002: repeated session/all-time score, length and agreement records at most 2/s.
RECORD_MIN_INTERVAL = 0.5


class RecordMixin:
    """Mixin handling sequence numbers, record pacing, tile ladders, and snapshots."""

    if TYPE_CHECKING:
        session_id: str
        config: SessionConfig
        storage: Storage
        game_manager: GameManager
        _emit_raw: EventCallback
        _seq: int
        _running: bool
        _paused_for_sweep: bool
        _train_queue: deque[tuple[int, int]]
        _record_game_id: str | None
        _record_last_emit: dict[tuple[str, str], float]
        _record_pending: dict[tuple[str, str], RecordEvent]
        model: Net2048
        buffer: ReplayBuffer
        _agreement_window: deque[int]
        _total_moves: int
        _total_games: int
        _last_loss: float
        _last_prediction: PredictionResult | None
        _last_teacher_move: int | None
        _last_agree: bool | None
        _session_best_score: int
        _session_best_tile: int
        _session_longest_game: int
        _session_best_agreement: float
        _session_tile_ladder: dict[int, int]
        current_game: GameRecord | None
        _teaching_agent_name: str | None
        lens: LensController

    def _next_seq(self) -> int:
        """Increment and return the session-local event sequence counter."""
        self._seq += 1
        return self._seq

    def _emit(self, model_obj: Any) -> None:
        """Serialize and emit an event, flushing paced records before snapshot or game-over."""
        if isinstance(model_obj, (GameOverEvent, SnapshotEvent)):
            # Latest paced record values always precede game_over / snapshot.
            self._flush_pending_records()
        data = model_obj.model_dump()
        data["seq"] = self._next_seq()
        self._emit_raw(data)
        if isinstance(model_obj, SnapshotEvent) and getattr(self, "lens", None) is not None:
            # Clients (re)connecting from a snapshot also get the current Lens state.
            self._emit(self.lens.snapshot_event())

    def _emit_record(self, evt: RecordEvent, game_id: str) -> None:
        """Emit a record event, pacing rapidly repeating score/length/agreement records.

        ``best_tile`` records are rare and always immediate. For the other metrics the
        first record of each game is immediate; later improvements in the same game are
        coalesced to at most one event per ``RECORD_MIN_INTERVAL`` and flushed before
        ``game_over``/``snapshot`` so the final value is never lost (ADR 0002).
        """
        if evt.metric == "best_tile":
            self._emit(evt)
            return
        if game_id != self._record_game_id:
            self._flush_pending_records()
            self._record_game_id = game_id
            self._record_last_emit.clear()
        key = (evt.scope, evt.metric)
        now = time.monotonic()
        last = self._record_last_emit.get(key)
        if last is None or now - last >= RECORD_MIN_INTERVAL:
            pending = self._record_pending.pop(key, None)
            if pending is not None:
                evt = evt.model_copy(update={"old_value": pending.old_value})
            self._record_last_emit[key] = now
            self._emit(evt)
            return
        pending = self._record_pending.get(key)
        if pending is not None:
            evt = evt.model_copy(update={"old_value": pending.old_value})
        self._record_pending[key] = evt

    def _flush_pending_records(self) -> None:
        """Emit all deferred record updates immediately and stamp their last-emit timestamps."""
        if not self._record_pending:
            return
        pending = list(self._record_pending.items())
        self._record_pending.clear()
        now = time.monotonic()
        for key, evt in pending:
            self._record_last_emit[key] = now
            data = evt.model_dump()
            data["seq"] = self._next_seq()
            self._emit_raw(data)

    def _active_player(self) -> str:
        """Return the effective player label (``human``, ``agent``, or configured player)."""
        if self.config.teacher.kind == "human":
            return "human"
        if self.config.teacher.kind == "agent":
            return "agent"
        return self.config.player

    def _current_agreement(self) -> float:
        """Mean agreement over the rolling window (0.0 before any moves)."""
        if not self._agreement_window:
            return 0.0
        return sum(self._agreement_window) / len(self._agreement_window)

    def _build_record_summary(self, agent_name: str | None = None) -> RecordSummary:
        """Combine in-memory session records with SQLite all-time records into one summary."""
        player = self._active_player()
        target = self.config.game.win_target
        all_time = self.storage.get_records(
            player=player,
            win_target=target,
            agent_name=agent_name if player == "agent" else None,
            assisted=False,
        )
        return RecordSummary(
            player=player,
            win_target=target,
            session_score=self._session_best_score,
            session_best_tile=self._session_best_tile,
            session_longest_game=self._session_longest_game,
            session_best_agreement=self._session_best_agreement,
            all_time_score=max(int(all_time["best_score"]), self._session_best_score),
            all_time_best_tile=max(int(all_time["best_tile"]), self._session_best_tile),
            all_time_longest_game=max(int(all_time["longest_game"]), self._session_longest_game),
            all_time_best_agreement=max(
                float(all_time["best_agreement"]), self._session_best_agreement
            ),
            tile_ladder=dict(self._session_tile_ladder),
            total_games=self._total_games,
        )

    def _start_new_internal_game(self) -> None:
        """Start the next internal game (or wait when the teacher is an external AI agent)."""
        if self.config.teacher.kind == "agent":
            # In agent-teacher mode, wait for an agent to call start_game(teach_network=True)
            self.current_game = None
            self._last_prediction = None
            return
        player = self._active_player()
        teacher_label = (
            self.config.teacher.kind
            if self.config.teacher.kind in {"corner", "score", "space", "playouts"}
            else None
        )
        self.current_game = self.game_manager.start_game(
            player=player,
            win_target=self.config.game.win_target,
            teacher=teacher_label,
            session_id=self.session_id,
            store_moves=(player == "human"),
            enforce_limit=False,
        )
        # Precompute prediction for the initial board (FR-HUM-06)
        self._last_prediction = self.model.predict(self.current_game.board)

    def _check_and_emit_records(
        self,
        game: GameRecord,
        agreement: float,
    ) -> bool:
        """Check session and all-time records immediately after a move (FR-REC-04)."""
        player = game.player
        target = game.win_target
        all_time = self.storage.get_records(
            player=player,
            win_target=target,
            agent_name=game.agent_name if player == "agent" else None,
            assisted=game.assisted,
        )
        new_session_tile = False

        # Score
        if game.score > self._session_best_score:
            old = self._session_best_score
            self._session_best_score = game.score
            self._emit_record(
                RecordEvent(
                    scope="session",
                    metric="score",
                    old_value=float(old),
                    new_value=float(game.score),
                    player=player,
                    win_target=target,
                ),
                game.game_id,
            )
            if game.score > int(all_time["best_score"]):
                self._emit_record(
                    RecordEvent(
                        scope="all_time",
                        metric="score",
                        old_value=float(all_time["best_score"]),
                        new_value=float(game.score),
                        player=player,
                        win_target=target,
                    ),
                    game.game_id,
                )

        # Best tile
        bt = game.best_tile
        if bt > self._session_best_tile:
            old_bt = self._session_best_tile
            self._session_best_tile = bt
            new_session_tile = old_bt > 0
            self._emit_record(
                RecordEvent(
                    scope="session",
                    metric="best_tile",
                    old_value=float(old_bt),
                    new_value=float(bt),
                    player=player,
                    win_target=target,
                ),
                game.game_id,
            )
            if bt > int(all_time["best_tile"]):
                self._emit_record(
                    RecordEvent(
                        scope="all_time",
                        metric="best_tile",
                        old_value=float(all_time["best_tile"]),
                        new_value=float(bt),
                        player=player,
                        win_target=target,
                    ),
                    game.game_id,
                )

        # Longest game
        if game.moves > self._session_longest_game:
            old_m = self._session_longest_game
            self._session_longest_game = game.moves
            self._emit_record(
                RecordEvent(
                    scope="session",
                    metric="longest_game",
                    old_value=float(old_m),
                    new_value=float(game.moves),
                    player=player,
                    win_target=target,
                ),
                game.game_id,
            )

        # Agreement (only meaningful after at least 20 moves)
        if len(self._agreement_window) >= 20 and agreement > self._session_best_agreement:
            old_a = self._session_best_agreement
            self._session_best_agreement = agreement
            game.best_agreement = agreement
            self._emit_record(
                RecordEvent(
                    scope="session",
                    metric="agreement",
                    old_value=old_a,
                    new_value=agreement,
                    player=player,
                    win_target=target,
                ),
                game.game_id,
            )

        return new_session_tile

    def _record_finished_game_ladder(self, game: GameRecord) -> None:
        """Increment total games and update tile-ladder counters for a finished game."""
        self._total_games += 1
        bt = game.best_tile
        for tile in self._session_tile_ladder:
            if bt >= tile:
                self._session_tile_ladder[tile] += 1

    def _build_snapshot_locked(self) -> SnapshotEvent:
        """Assemble a full ``SnapshotEvent`` from the session thread's current state."""
        board_list = (
            board_to_list(self.current_game.board) if self.current_game is not None else [0] * 16
        )
        pred = self._last_prediction
        recs = self._build_record_summary(self._teaching_agent_name)
        game_bt = self.current_game.best_tile if self.current_game is not None else 0
        stats = MoveStats_from_session(self, game_bt, recs)
        return SnapshotEvent(
            session_id=self.session_id,
            running=self._running,
            paused_for_sweep=self._paused_for_sweep,
            config=self.config.model_dump(),
            board=board_list,
            valid=pred.valid if pred else [False] * 4,
            probs=pred.probs if pred else [0.25] * 4,
            net_move=pred.net_move if pred else 0,
            teacher_move=self._last_teacher_move,
            agree=self._last_agree,
            activations=pred.activations if pred else [],
            path=DecisionPath(
                nodes=pred.path_nodes if pred else [],
                edges=pred.path_edges if pred else [],
            ),
            loss=self._last_loss,
            stats=stats,
            records=recs,
            hidden_sizes=list(self.model.hidden),
        )


def MoveStats_from_session(session: RecordMixin, game_bt: int, recs: RecordSummary) -> Any:
    """Build ``MoveStats`` from the session's current counters."""
    from nettrainer.core.messages import MoveStats

    return MoveStats(
        score=session.current_game.score if session.current_game is not None else 0,
        moves=session._total_moves,
        agreement=session._current_agreement(),
        games=session._total_games,
        queue=len(session._train_queue),
        buffer_size=len(session.buffer),
        best_tile=BestTileTriple(
            game=game_bt,
            session=recs.session_best_tile,
            all_time=recs.all_time_best_tile,
        ),
        tile_ladder=dict(session._session_tile_ladder),
    )
