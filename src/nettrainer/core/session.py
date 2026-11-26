"""Live training session manager (section 4.4, 3.5.2-3.5.4, ARC-03).

One dedicated session thread owns the live game, neural network, optimizer,
replay buffer, and statistics. All external callers (UI pipe, REST API, MCP
teaching endpoint) send commands through a thread-safe queue.
"""

from __future__ import annotations

import argparse
import queue
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nettrainer.core.config import SessionConfig
from nettrainer.core.engine import (
    DIRECTION_NAMES,
    NAME_TO_DIRECTION,
    board_to_list,
    valid_directions,
)
from nettrainer.core.games import GameError, GameManager, GameRecord
from nettrainer.core.lens import LensController
from nettrainer.core.messages import (
    BestTileTriple,
    DecisionPath,
    ErrorEvent,
    GameOverEvent,
    MoveEvent,
    MoveStats,
    RecordEvent,
    RecordSummary,
    SnapshotEvent,
)
from nettrainer.core.model import Net2048, PredictionResult
from nettrainer.core.storage import TILE_LADDER_VALUES, Storage
from nettrainer.core.teacher import choose_move
from nettrainer.core.training import (
    ReplayBuffer,
    create_optimizer,
    seed_all,
    set_cpu_threads,
    train_batch,
)

EventCallback = Callable[[dict[str, Any]], None]


# FR-WS-03: at most 30 move events per second at every speed.
MOVE_EVENT_MIN_INTERVAL = 1.0 / 30.0
# ADR 0002: repeated session/all-time score, length and agreement records at most 2/s.
RECORD_MIN_INTERVAL = 0.5


class LiveSession:
    """Single-threaded live training session supporting heuristic, human, and agent teachers."""

    def __init__(
        self,
        config: SessionConfig,
        storage: Storage,
        game_manager: GameManager,
        emit: EventCallback,
        *,
        session_id: str | None = None,
    ) -> None:
        self.session_id = session_id or f"s_{secrets.token_hex(6)}"
        self.config = config.model_copy(deep=True)
        self.storage = storage
        self.game_manager = game_manager
        self._emit_raw = emit

        self._seq = 0
        self._running = False
        self._paused_for_sweep = False
        self._closed = False
        self._cmd_queue: queue.Queue[
            tuple[str, dict[str, Any], threading.Event | None, dict[str, Any] | None]
        ] = queue.Queue()
        self._train_queue: deque[tuple[int, int]] = deque()
        self._last_move_emit = 0.0
        # Record-event pacing (ADR 0002): first record per metric and game is sent at
        # once, further improvements at most every RECORD_MIN_INTERVAL seconds.
        self._record_game_id: str | None = None
        self._record_last_emit: dict[tuple[str, str], float] = {}
        self._record_pending: dict[tuple[str, str], RecordEvent] = {}

        set_cpu_threads(self.config.train.effective_threads())
        seed_all(self.config.train.seed)

        self.model = Net2048(hidden=self.config.net.hidden, seed=self.config.train.seed)
        self.optimizer = create_optimizer(
            self.model,
            kind=self.config.train.optimizer,
            lr=self.config.train.lr,
        )
        self.buffer = ReplayBuffer(
            capacity=self.config.train.buffer_size,
            deduplicate=self.config.train.deduplicate_buffer,
            augment_symmetries=self.config.train.augment_symmetries,
            seed=self.config.train.seed,
        )

        # Rolling agreement over last 100 moves (FR-LIV-10)
        self._agreement_window: deque[int] = deque(maxlen=100)
        self._total_moves = 0
        self._total_games = 0
        self._last_loss = 0.0
        self._last_prediction: PredictionResult | None = None
        self._last_teacher_move: int | None = None
        self._last_agree: bool | None = None

        # Session records & tile ladder
        self._session_best_score = 0
        self._session_best_tile = 0
        self._session_longest_game = 0
        self._session_best_agreement = 0.0
        self._session_tile_ladder: dict[int, int] = {
            t: 0 for t in TILE_LADDER_VALUES if t <= self.config.game.win_target
        }

        self.current_game: GameRecord | None = None
        self._teaching_game_id: str | None = None
        self._teaching_agent_name: str | None = None

        # Learning Lens (regret-aware evaluation, docs/learning-lens.md)
        self.lens = LensController(self.config.lens, storage, self._emit)
        self.lens.set_reference(self.config.teacher.kind, self.config.teacher.depth)

        self._start_new_internal_game()
        self._thread = threading.Thread(
            target=self._loop,
            name=f"session-{self.session_id}",
            daemon=True,
        )
        self._thread.start()

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _emit(self, model_obj: Any) -> None:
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
        if self.config.teacher.kind == "human":
            return "human"
        if self.config.teacher.kind == "agent":
            return "agent"
        return self.config.player

    def _current_agreement(self) -> float:
        if not self._agreement_window:
            return 0.0
        return sum(self._agreement_window) / len(self._agreement_window)

    def _build_record_summary(self, agent_name: str | None = None) -> RecordSummary:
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
        self._total_games += 1
        bt = game.best_tile
        for tile in self._session_tile_ladder:
            if bt >= tile:
                self._session_tile_ladder[tile] += 1

    def _build_snapshot_locked(self) -> SnapshotEvent:
        board_list = (
            board_to_list(self.current_game.board) if self.current_game is not None else [0] * 16
        )
        pred = self._last_prediction
        recs = self._build_record_summary(self._teaching_agent_name)
        game_bt = self.current_game.best_tile if self.current_game is not None else 0
        stats = MoveStats(
            score=self.current_game.score if self.current_game is not None else 0,
            moves=self._total_moves,
            agreement=self._current_agreement(),
            games=self._total_games,
            queue=len(self._train_queue),
            buffer_size=len(self.buffer),
            best_tile=BestTileTriple(
                game=game_bt,
                session=recs.session_best_tile,
                all_time=recs.all_time_best_tile,
            ),
            tile_ladder=dict(self._session_tile_ladder),
        )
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

    # ── Public Thread-Safe API ───────────────────────────────────────────────

    def _send(
        self, cmd: str, payload: dict[str, Any] | None = None, wait: bool = False
    ) -> dict[str, Any]:
        done = threading.Event() if wait else None
        out: dict[str, Any] = {}
        self._cmd_queue.put((cmd, payload or {}, done, out if wait else None))
        if done is not None:
            done.wait(timeout=10.0)
            if "error" in out:
                raise out["error"]
        return out

    def snapshot(self) -> dict[str, Any]:
        """Return a fresh snapshot dictionary of the live session."""
        res = self._send("snapshot", wait=True)
        return dict(res["snapshot"])

    def emit_snapshot(self) -> None:
        """Ask the session thread to emit a SnapshotEvent."""
        self._send("emit_snapshot")

    def run(self) -> None:
        self._send("run")

    def pause(self, *, for_sweep: bool = False) -> None:
        self._send("pause", {"for_sweep": for_sweep})

    def resume_after_sweep(self) -> None:
        self._send("resume_after_sweep")

    def step(self, move: int | None = None) -> None:
        self._send("step", {"move": move})

    def update(self, changes: dict[str, Any]) -> None:
        self._send("update", changes)

    def load_model(self, model_path: str | Path) -> None:
        self._send("load_model", {"path": str(model_path)}, wait=True)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.lens.close()
            self._send("close")
            self._thread.join(timeout=3.0)

    stop = close
    get_snapshot = snapshot
    start = run

    def set_paused_for_sweep(self, paused: bool) -> None:
        if paused:
            self.pause(for_sweep=True)
        else:
            self.resume_after_sweep()

    def reset_records(self) -> None:
        self.storage.reset_records()
        self.emit_snapshot()

    def start_teaching_game(
        self, *, win_target: int, seed: int | None, agent_name: str
    ) -> dict[str, Any]:
        try:
            state = self.start_agent_teaching(
                win_target=win_target, seed=seed, agent_name=agent_name
            )
            return {"ok": True, "state": state}
        except GameError as exc:
            return {"ok": False, "error": exc.code, **exc.params}

    def agent_make_move(
        self, *, game_id: str, direction: int, note: str | None = None
    ) -> dict[str, Any]:
        try:
            res = self.agent_move(game_id, DIRECTION_NAMES[direction], note=note)
            return {"ok": True, **res}
        except GameError as exc:
            return {"ok": False, "error": exc.code, **exc.params}

    def end_teaching_game(self, game_id: str) -> dict[str, Any]:
        try:
            state = self.end_agent_teaching(game_id)
            return {"ok": True, "state": state}
        except GameError as exc:
            return {"ok": False, "error": exc.code}

    def get_teaching_game_state(self, game_id: str) -> dict[str, Any] | None:
        if not self.is_teaching_game(game_id):
            return None
        return self.game_manager.get_state_dict(game_id)

    def preview_teaching_game(self, game_id: str) -> dict[str, Any] | None:
        if not self.is_teaching_game(game_id):
            return None
        res = self.game_manager.preview_moves(game_id)
        return dict(res["previews"])

    def hint_teaching_game(
        self, game_id: str, heuristic: str, look_ahead: int
    ) -> dict[str, Any] | None:
        if not self.is_teaching_game(game_id):
            return None
        res = self.game_manager.get_hint(game_id, heuristic=heuristic, look_ahead=look_ahead)
        return dict(res) if isinstance(res, dict) else None

    # ── MCP Teaching Bridge (called from MCP HTTP thread) ────────────────────

    def start_agent_teaching(
        self,
        *,
        win_target: int | None = None,
        seed: int | None = None,
        agent_name: str = "agent",
    ) -> dict[str, Any]:
        """Start an agent teaching game if teacher is set to AI agent (FR-AGT-05/06)."""
        res = self._send(
            "agent_start",
            {"win_target": win_target, "seed": seed, "agent_name": agent_name},
            wait=True,
        )
        return dict(res["state"])

    def agent_move(
        self,
        game_id: str,
        direction: str,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Play one move in an active agent teaching game (3.5.4)."""
        res = self._send(
            "agent_move",
            {"game_id": game_id, "direction": direction, "note": note},
            wait=True,
        )
        return dict(res["result"])

    def is_teaching_game(self, game_id: str) -> bool:
        return self._teaching_game_id == game_id

    def end_agent_teaching(self, game_id: str) -> dict[str, Any]:
        res = self._send("agent_end", {"game_id": game_id}, wait=True)
        return dict(res["state"])

    # ── Session Thread Loop ──────────────────────────────────────────────────

    def _drain_one_queued_training(self) -> None:
        if not self._train_queue:
            return
        board, label = self._train_queue.popleft()
        self.buffer.add(board, label)
        total_loss = 0.0
        steps = self.config.train.steps_per_move
        for _ in range(steps):
            boards, labels = self.buffer.sample(self.config.train.batch_size)
            total_loss += train_batch(self.model, self.optimizer, boards, labels)
        self._last_loss = total_loss / max(1, steps)
        self.lens.maybe_evaluate(
            self.model, self.buffer.boards(), self._total_moves, time.monotonic()
        )

    def _do_heuristic_step(self, force_emit: bool = False) -> None:
        if self.current_game is None or self.current_game.status != "playing":
            self._start_new_internal_game()
        game = self.current_game
        if game is None:
            return

        prev_board = game.board
        # Step 1: Network predicts (4.4)
        pred = self.model.predict(prev_board)

        # Step 2: Teacher names correct move
        decision = choose_move(
            prev_board,
            heuristic=self.config.teacher.kind,
            depth=self.config.teacher.depth,
        )
        teacher_move = decision.best_move
        if teacher_move < 0:
            return

        # Agreement computed BEFORE training (FR-LIV-01)
        agree = pred.net_move == teacher_move
        lens_info = self.lens.observe_move(
            decision.values, pred.valid, pred.net_move, teacher_move, agree
        )
        self._agreement_window.append(1 if agree else 0)
        self._total_moves += 1
        self._last_teacher_move = teacher_move
        self._last_agree = agree

        # Step 3: Add sample to buffer
        self.buffer.add(prev_board, teacher_move)

        # Step 4: Train S steps of B samples
        steps = self.config.train.steps_per_move
        total_loss = 0.0
        for _ in range(steps):
            boards, labels = self.buffer.sample(self.config.train.batch_size)
            total_loss += train_batch(self.model, self.optimizer, boards, labels)
        self._last_loss = total_loss / max(1, steps)

        # Step 5: Play the chosen player's move (FR-LIV-04)
        played_move = teacher_move if self.config.player == "teacher" else pred.net_move
        if played_move not in valid_directions(prev_board):
            played_move = teacher_move

        _, res = self.game_manager.apply_move(game.game_id, played_move)
        agreement = self._current_agreement()
        new_session_tile = self._check_and_emit_records(game, agreement)

        # Rate-limit move events to 30/s at every speed (FR-WS-03). The final move of a
        # game and moves reaching a new best tile are always sent, so the UI never
        # shows a stale board next to game_over.
        now = time.monotonic()
        should_emit = (
            force_emit
            or game.status != "playing"
            or new_session_tile
            or (now - self._last_move_emit) >= MOVE_EVENT_MIN_INTERVAL
        )

        if should_emit:
            self._last_move_emit = now
            recs = self._build_record_summary()
            teacher_path = None
            if not agree:
                tn, te = self.model.trace_path_for(pred.activations, teacher_move)
                teacher_path = DecisionPath(nodes=tn, edges=te)
            self._emit(
                MoveEvent(
                    player=game.player,
                    game_id=game.game_id,
                    board=board_to_list(game.board),
                    prev_board=board_to_list(prev_board),
                    valid=pred.valid,
                    probs=pred.probs,
                    net_move=pred.net_move,
                    teacher_move=teacher_move,
                    played_move=played_move,
                    agree=agree,
                    gain=res.gain,
                    spawned_cell=res.spawn_cell,
                    spawned_value=res.spawn_value,
                    activations=pred.activations,
                    path=DecisionPath(nodes=pred.path_nodes, edges=pred.path_edges),
                    teacher_path=teacher_path,
                    loss=self._last_loss,
                    stats=MoveStats(
                        score=game.score,
                        moves=self._total_moves,
                        agreement=agreement,
                        games=self._total_games,
                        queue=len(self._train_queue),
                        buffer_size=len(self.buffer),
                        best_tile=BestTileTriple(
                            game=game.best_tile,
                            session=recs.session_best_tile,
                            all_time=recs.all_time_best_tile,
                        ),
                        tile_ladder=dict(self._session_tile_ladder),
                    ),
                    records=recs,
                    new_session_best_tile=new_session_tile,
                    lens=lens_info,
                )
            )

        self._last_prediction = pred
        self.lens.maybe_evaluate(
            self.model, self.buffer.boards(), self._total_moves, time.monotonic()
        )

        if game.status != "playing":
            self._record_finished_game_ladder(game)
            self._emit(
                GameOverEvent(
                    game_id=game.game_id,
                    status=game.status,  # type: ignore[arg-type]
                    score=game.score,
                    best_tile=game.best_tile,
                    moves=game.moves,
                    player=game.player,
                )
            )
            self._start_new_internal_game()

    def _do_human_step(self, move: int) -> None:
        """Execute one human move with zero training delay (3.5.3, FR-HUM-06)."""
        if self.current_game is None or self.current_game.status != "playing":
            self._start_new_internal_game()
        game = self.current_game
        if game is None:
            return

        prev_board = game.board
        pred = self._last_prediction or self.model.predict(prev_board)

        try:
            _, res = self.game_manager.apply_move(game.game_id, move)
        except GameError as exc:
            self._emit(ErrorEvent(code=exc.code, params=exc.params))
            return

        agree = pred.net_move == move
        self._agreement_window.append(1 if agree else 0)
        self._total_moves += 1
        self._last_teacher_move = move
        self._last_agree = agree

        # Queue training in background so human never waits (FR-HUM-06)
        self._train_queue.append((prev_board, move))

        agreement = self._current_agreement()
        new_session_tile = self._check_and_emit_records(game, agreement)
        recs = self._build_record_summary()
        teacher_path = None
        if not agree:
            tn, te = self.model.trace_path_for(pred.activations, move)
            teacher_path = DecisionPath(nodes=tn, edges=te)

        self._emit(
            MoveEvent(
                player="human",
                game_id=game.game_id,
                board=board_to_list(game.board),
                prev_board=board_to_list(prev_board),
                valid=pred.valid,
                probs=pred.probs,
                net_move=pred.net_move,
                teacher_move=move,
                played_move=move,
                agree=agree,
                gain=res.gain,
                spawned_cell=res.spawn_cell,
                spawned_value=res.spawn_value,
                activations=pred.activations,
                path=DecisionPath(nodes=pred.path_nodes, edges=pred.path_edges),
                teacher_path=teacher_path,
                loss=self._last_loss,
                stats=MoveStats(
                    score=game.score,
                    moves=self._total_moves,
                    agreement=agreement,
                    games=self._total_games,
                    queue=len(self._train_queue),
                    buffer_size=len(self.buffer),
                    best_tile=BestTileTriple(
                        game=game.best_tile,
                        session=recs.session_best_tile,
                        all_time=recs.all_time_best_tile,
                    ),
                    tile_ladder=dict(self._session_tile_ladder),
                ),
                records=recs,
                new_session_best_tile=new_session_tile,
            )
        )

        if game.status != "playing":
            self._record_finished_game_ladder(game)
            self._emit(
                GameOverEvent(
                    game_id=game.game_id,
                    status=game.status,  # type: ignore[arg-type]
                    score=game.score,
                    best_tile=game.best_tile,
                    moves=game.moves,
                    player="human",
                )
            )
            self._start_new_internal_game()
        else:
            # Precompute prediction for the next board immediately (3.5.3)
            self._last_prediction = self.model.predict(game.board)

    def _handle_command(
        self,
        cmd: str,
        payload: dict[str, Any],
        done: threading.Event | None,
        out: dict[str, Any] | None,
    ) -> bool:
        """Process one queued command. Returns False when the thread should exit."""
        try:
            if cmd == "close":
                if self.current_game is not None and self.current_game.status == "playing":
                    self.game_manager.end_game(self.current_game.game_id)
                return False

            if cmd == "snapshot":
                if out is not None:
                    out["snapshot"] = self._build_snapshot_locked().model_dump()

            elif cmd == "emit_snapshot":
                self._emit(self._build_snapshot_locked())

            elif cmd == "run":
                self._paused_for_sweep = False
                self._running = True

            elif cmd == "pause":
                self._running = False
                if payload.get("for_sweep"):
                    self._paused_for_sweep = True
                self._emit(self._build_snapshot_locked())

            elif cmd == "resume_after_sweep":
                self._paused_for_sweep = False
                self._emit(self._build_snapshot_locked())

            elif cmd == "step":
                move = payload.get("move")
                if self.config.teacher.kind == "human":
                    if move is not None:
                        self._do_human_step(int(move))
                elif self.config.teacher.kind in {"corner", "score", "space", "playouts"}:
                    self._do_heuristic_step(force_emit=True)

            elif cmd == "update":
                self._apply_update(payload)

            elif cmd == "load_model":
                model, _extra = Net2048.load_checkpoint(payload["path"])
                self.model = model
                self.config.net.hidden = list(model.hidden)
                self.optimizer = create_optimizer(
                    self.model,
                    kind=self.config.train.optimizer,
                    lr=self.config.train.lr,
                )
                if self.current_game is not None:
                    self._last_prediction = self.model.predict(self.current_game.board)
                self._emit(self._build_snapshot_locked())

            elif cmd == "agent_start":
                if self.config.teacher.kind != "agent":
                    raise GameError(
                        "TEACHING_OFF",
                        "Teaching is off because the user has not selected AI agent as teacher. "
                        "You can still start a free game with teach_network=false.",
                    )
                if self._teaching_game_id is not None:
                    raise GameError(
                        "TEACHING_BUSY",
                        f"Agent '{self._teaching_agent_name}' is already teaching.",
                        {"agent": self._teaching_agent_name},
                    )
                agent_name = str(payload.get("agent_name") or "agent")
                game = self.game_manager.start_game(
                    player="agent",
                    win_target=payload.get("win_target") or self.config.game.win_target,
                    seed=payload.get("seed"),
                    agent_name=agent_name,
                    session_id=self.session_id,
                    teaching=True,
                    store_moves=True,
                )
                self.current_game = game
                self._teaching_game_id = game.game_id
                self._teaching_agent_name = agent_name
                self._last_prediction = self.model.predict(game.board)
                self._emit(self._build_snapshot_locked())
                if out is not None:
                    out["state"] = game.to_mcp_state()

            elif cmd == "agent_move":
                gid = str(payload["game_id"])
                direction = str(payload["direction"])
                note = payload.get("note")
                if gid != self._teaching_game_id or self.current_game is None:
                    raise GameError(
                        "UNKNOWN_GAME",
                        f"Game '{gid}' is not the active teaching game.",
                    )
                game = self.current_game
                prev_board = game.board
                pred = self._last_prediction or self.model.predict(prev_board)
                dir_idx = NAME_TO_DIRECTION.get(direction.lower(), -1)
                _, res = self.game_manager.apply_move(gid, direction, note=note)
                agree = pred.net_move == dir_idx
                self._agreement_window.append(1 if agree else 0)
                self._total_moves += 1
                self._last_teacher_move = dir_idx
                self._last_agree = agree
                self._train_queue.append((prev_board, dir_idx))

                agreement = self._current_agreement()
                new_session_tile = self._check_and_emit_records(game, agreement)
                recs = self._build_record_summary(game.agent_name)
                teacher_path = None
                if not agree:
                    tn, te = self.model.trace_path_for(pred.activations, dir_idx)
                    teacher_path = DecisionPath(nodes=tn, edges=te)

                self._emit(
                    MoveEvent(
                        player="agent",
                        game_id=game.game_id,
                        agent_name=game.agent_name,
                        note=note,
                        board=board_to_list(game.board),
                        prev_board=board_to_list(prev_board),
                        valid=pred.valid,
                        probs=pred.probs,
                        net_move=pred.net_move,
                        teacher_move=dir_idx,
                        played_move=dir_idx,
                        agree=agree,
                        gain=res.gain,
                        spawned_cell=res.spawn_cell,
                        spawned_value=res.spawn_value,
                        activations=pred.activations,
                        path=DecisionPath(nodes=pred.path_nodes, edges=pred.path_edges),
                        teacher_path=teacher_path,
                        loss=self._last_loss,
                        stats=MoveStats(
                            score=game.score,
                            moves=self._total_moves,
                            agreement=agreement,
                            games=self._total_games,
                            queue=len(self._train_queue),
                            buffer_size=len(self.buffer),
                            best_tile=BestTileTriple(
                                game=game.best_tile,
                                session=recs.session_best_tile,
                                all_time=recs.all_time_best_tile,
                            ),
                            tile_ladder=dict(self._session_tile_ladder),
                        ),
                        records=recs,
                        new_session_best_tile=new_session_tile,
                    )
                )

                spawned = (
                    {
                        "row": res.spawn_cell // 4,
                        "col": res.spawn_cell % 4,
                        "value": res.spawn_value,
                    }
                    if res.spawn_cell is not None
                    else None
                )
                result_dict = {
                    "moved": True,
                    "direction": DIRECTION_NAMES[dir_idx],
                    "gain": res.gain,
                    "spawned": spawned,
                    "state": game.to_mcp_state(),
                    "network": {
                        "predicted": DIRECTION_NAMES[pred.net_move],
                        "probabilities": {
                            DIRECTION_NAMES[i]: round(pred.probs[i], 4) for i in range(4)
                        },
                        "agreed": agree,
                    },
                }

                if game.status != "playing":
                    self._record_finished_game_ladder(game)
                    self._emit(
                        GameOverEvent(
                            game_id=game.game_id,
                            status=game.status,  # type: ignore[arg-type]
                            score=game.score,
                            best_tile=game.best_tile,
                            moves=game.moves,
                            player="agent",
                        )
                    )
                    self._teaching_game_id = None
                    self._teaching_agent_name = None
                    self.current_game = None
                    self._last_prediction = None
                else:
                    self._last_prediction = self.model.predict(game.board)

                if out is not None:
                    out["result"] = result_dict

            elif cmd == "agent_end":
                gid = str(payload["game_id"])
                state = self.game_manager.end_game(gid)
                if gid == self._teaching_game_id:
                    self._teaching_game_id = None
                    self._teaching_agent_name = None
                    self.current_game = None
                    self._last_prediction = None
                if out is not None:
                    out["state"] = state

        except Exception as exc:
            if out is not None:
                out["error"] = exc
            else:
                self._emit(ErrorEvent(code="INTERNAL_ERROR", params={"detail": str(exc)}))
        finally:
            if done is not None:
                done.set()
        return True

    def _apply_update(self, changes: dict[str, Any]) -> None:
        if "teacher_kind" in changes and "teacher" not in changes:
            # The desktop UI historically sent ``teacher_kind``; accept both spellings
            # (previously the UI's teacher selector had no effect at all).
            changes = {**changes, "teacher": changes["teacher_kind"]}
        old_teacher = self.config.teacher.kind
        old_hidden = list(self.config.net.hidden)

        if "batch_size" in changes:
            self.config.train.batch_size = int(changes["batch_size"])
        if "steps_per_move" in changes:
            self.config.train.steps_per_move = int(changes["steps_per_move"])
        if "buffer_size" in changes:
            new_cap = int(changes["buffer_size"])
            self.config.train.buffer_size = new_cap
            self.buffer.set_capacity(new_cap)
        if "deduplicate_buffer" in changes:
            val = bool(changes["deduplicate_buffer"])
            self.config.train.deduplicate_buffer = val
            self.buffer.deduplicate = val
        if "augment_symmetries" in changes:
            val = bool(changes["augment_symmetries"])
            self.config.train.augment_symmetries = val
            self.buffer.augment_symmetries = val
        if "lr" in changes or "optimizer" in changes:
            if "lr" in changes:
                self.config.train.lr = float(changes["lr"])
            if "optimizer" in changes:
                self.config.train.optimizer = changes["optimizer"]
            self.optimizer = create_optimizer(
                self.model,
                kind=self.config.train.optimizer,
                lr=self.config.train.lr,
            )
        if "depth" in changes:
            self.config.teacher.depth = int(changes["depth"])
            self.lens.reset_live()
            self.lens.set_reference(self.config.teacher.kind, self.config.teacher.depth)
        if "lens_enabled" in changes:
            self.config.lens.enabled = bool(changes["lens_enabled"])
            self.lens.set_reference(self.config.teacher.kind, self.config.teacher.depth)
        if "player" in changes:
            self.config.player = changes["player"]
        if "speed" in changes:
            self.config.speed = max(0.0, min(1.0, float(changes["speed"])))
        if "show_human_prediction" in changes:
            self.config.show_human_prediction = bool(changes["show_human_prediction"])
        if "win_target" in changes:
            self.config.game.win_target = changes["win_target"]
            self._session_tile_ladder = {
                t: 0 for t in TILE_LADDER_VALUES if t <= self.config.game.win_target
            }
        if "threads" in changes and changes["threads"] is not None:
            self.config.train.threads = int(changes["threads"])
            set_cpu_threads(self.config.train.effective_threads())

        if "teacher" in changes:
            new_teacher = changes["teacher"]
            if new_teacher != old_teacher:
                self.config.teacher.kind = new_teacher
                # FR-LIV-08: changing teacher or heuristic empties buffer, weights stay
                self.buffer.clear()
                self._train_queue.clear()
                # Agreement against the old teacher says nothing about the new one.
                self._agreement_window.clear()
                self.lens.reset_live()
                self.lens.set_reference(new_teacher, self.config.teacher.depth)
                if self.current_game is not None and self.current_game.status == "playing":
                    self.game_manager.end_game(self.current_game.game_id)
                    self._teaching_game_id = None
                    self._teaching_agent_name = None
                if new_teacher in {"human", "agent"}:
                    self._running = False
                self._start_new_internal_game()

        if "hidden" in changes:
            new_hidden = [int(x) for x in changes["hidden"]]
            if new_hidden != old_hidden or changes.get("rebuild"):
                self.config.net.hidden = new_hidden
                seed_all(self.config.train.seed)
                self.model = Net2048(hidden=new_hidden, seed=self.config.train.seed)
                self.optimizer = create_optimizer(
                    self.model,
                    kind=self.config.train.optimizer,
                    lr=self.config.train.lr,
                )
                self.buffer.clear()
                self._train_queue.clear()
                self._agreement_window.clear()
                self.lens.reset_live()
                self.lens.reset_exam_history()
                self._total_moves = 0
                self._total_games = 0
                self._session_best_score = 0
                self._session_best_tile = 0
                self._session_longest_game = 0
                self._session_best_agreement = 0.0
                if self.current_game is not None and self.current_game.status == "playing":
                    self.game_manager.end_game(self.current_game.game_id)
                self._start_new_internal_game()

        self._emit(self._build_snapshot_locked())

    def _loop(self) -> None:
        while True:
            # Drain all pending commands first so UI/human/agent commands get top priority
            try:
                while True:
                    cmd, payload, done, out = self._cmd_queue.get_nowait()
                    if not self._handle_command(cmd, payload, done, out):
                        return
            except queue.Empty:
                pass

            # Drain queued background training (from human or agent moves)
            if self._train_queue:
                self._drain_one_queued_training()
                continue

            # Continuous heuristic training step
            if self._running and self.config.teacher.kind in {
                "corner",
                "score",
                "space",
                "playouts",
            }:
                self._do_heuristic_step()
                # Speed delay: 0.0 = ~0.8s/move, 0.5 = ~0.15s/move, >=0.95 = turbo (0 delay)
                if self.config.speed < 0.95:
                    delay = max(0.005, ((1.0 - self.config.speed) ** 2) * 0.8)
                    time.sleep(delay)
                continue

            # Idle: wait for next command
            try:
                cmd, payload, done, out = self._cmd_queue.get(timeout=0.05)
                if not self._handle_command(cmd, payload, done, out):
                    return
            except queue.Empty:
                pass


def cli_main(argv: list[str] | None = None) -> int:
    """Command-line entry point to run live training without the GUI (M2 milestone)."""
    parser = argparse.ArgumentParser(
        description="Run 2048 Net Trainer live session in the terminal."
    )
    parser.add_argument("--moves", type=int, default=500, help="Number of moves to train")
    parser.add_argument(
        "--teacher", default="corner", choices=["corner", "score", "space", "playouts"]
    )
    parser.add_argument("--depth", type=int, default=2, help="Teacher look-ahead (1..10)")
    parser.add_argument("--lr", type=float, default=0.003, help="Learning rate")
    parser.add_argument("--optimizer", default="adam", choices=["sgd", "momentum", "adam", "adamw"])
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    cfg = SessionConfig()
    cfg.teacher.kind = args.teacher
    cfg.teacher.depth = args.depth
    cfg.train.lr = args.lr
    cfg.train.optimizer = args.optimizer
    cfg.train.seed = args.seed
    cfg.speed = 1.0

    storage = Storage(Path("."), in_memory=True)
    gm = GameManager(storage)
    last_stats: dict[str, Any] = {}

    def _on_evt(evt: dict[str, Any]) -> None:
        if evt.get("type") == "move":
            last_stats.update(evt.get("stats", {}))

    session = LiveSession(cfg, storage, gm, _on_evt)
    try:
        for i in range(1, args.moves + 1):
            session._do_heuristic_step(force_emit=(i % 100 == 0 or i == args.moves))
            if i % 100 == 0 or i == args.moves:
                print(
                    f"move={i:4d} agreement={last_stats.get('agreement', 0.0):.1%} "
                    f"best_tile={last_stats.get('best_tile', {}).get('session', 0)}"
                )
    finally:
        session.close()
        storage.close()
    return 0
