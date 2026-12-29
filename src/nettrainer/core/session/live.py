"""Live training session manager (section 4.4, 3.5.2-3.5.4, ARC-03).

One dedicated session thread owns the live game, neural network, optimizer,
replay buffer, and statistics. All external callers (UI pipe, REST API, MCP
teaching endpoint) send commands through a thread-safe queue.
"""

from __future__ import annotations

import queue
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from nettrainer.core.buffer import ReplayBuffer
from nettrainer.core.config import SessionConfig
from nettrainer.core.engine import board_to_list, valid_directions
from nettrainer.core.fast_model import FastBootModel, PredictionResult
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
)
from nettrainer.core.session.records import (
    RECORD_MIN_INTERVAL,
    EventCallback,
    RecordMixin,
)
from nettrainer.core.session.teaching import TeachingMixin
from nettrainer.core.storage import TILE_LADDER_VALUES, Storage
from nettrainer.core.teacher import choose_move

# FR-WS-03: at most 30 move events per second at every speed.
MOVE_EVENT_MIN_INTERVAL = 1.0 / 30.0
__all__ = ["MOVE_EVENT_MIN_INTERVAL", "RECORD_MIN_INTERVAL", "EventCallback", "LiveSession"]


class LiveSession(RecordMixin, TeachingMixin):
    """Single-threaded live training session supporting heuristic, human, and agent teachers."""

    def __init__(
        self,
        config: SessionConfig,
        storage: Storage,
        game_manager: GameManager,
        emit: EventCallback,
        *,
        session_id: str | None = None,
        defer_torch: bool = False,
    ) -> None:
        """Initialize the model, buffer, Lens, and start the dedicated session thread."""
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

        self._torch_mod: dict[str, Any] | None = None
        self._torch_ready = threading.Event()
        self._torch_attached = False
        self._torch_error: str | None = None
        self._torch_error_reported = False
        self._warmed_model: Any = None
        self._warmed_optimizer: Any = None
        self._warmed_hidden: list[int] | None = None
        self._optimizer: Any = None

        if defer_torch:
            self.model: Any = FastBootModel(
                hidden=self.config.net.hidden, seed=self.config.train.seed
            )
        else:
            rt = self._load_torch_runtime()
            rt["set_cpu_threads"](self.config.train.effective_threads())
            rt["seed_all"](self.config.train.seed)
            self.model = rt["Net2048"](hidden=self.config.net.hidden, seed=self.config.train.seed)
            self._torch_attached = True
            self._torch_ready.set()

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
        if defer_torch:
            threading.Thread(
                target=self._warmup_torch,
                name=f"torch-warmup-{self.session_id}",
                daemon=True,
            ).start()

    def _load_torch_runtime(self) -> dict[str, Any]:
        """Lazily import PyTorch model and training helpers once per session."""
        if self._torch_mod is None:
            from nettrainer.core.model import Net2048
            from nettrainer.core.training import (
                create_optimizer,
                seed_all,
                set_cpu_threads,
                train_batch,
            )

            self._torch_mod = {
                "Net2048": Net2048,
                "create_optimizer": create_optimizer,
                "seed_all": seed_all,
                "set_cpu_threads": set_cpu_threads,
                "train_batch": train_batch,
            }
        return self._torch_mod

    def _warmup_torch(self) -> None:
        """Import PyTorch and pre-warm the model and optimizer off the session thread."""
        if self._closed:
            return
        try:
            rt = self._load_torch_runtime()
            rt["set_cpu_threads"](self.config.train.effective_threads())
            rt["seed_all"](self.config.train.seed)
            hidden = list(self.config.net.hidden)
            model = rt["Net2048"](hidden=hidden, seed=self.config.train.seed)
            opt = rt["create_optimizer"](
                model,
                kind=self.config.train.optimizer,
                lr=self.config.train.lr,
            )
            self._warmed_model = model
            self._warmed_optimizer = opt
            self._warmed_hidden = hidden
        except Exception as exc:
            self._torch_error = str(exc)
        finally:
            self._torch_ready.set()

    def _attach_torch_if_ready(self) -> bool:
        """Swap in the pre-warmed PyTorch model and optimizer once ready."""
        if self._torch_attached:
            return True
        if not self._torch_ready.is_set():
            return False
        if self._torch_error is not None:
            if not self._torch_error_reported:
                self._torch_error_reported = True
                self._emit(
                    ErrorEvent(
                        code="INTERNAL_ERROR",
                        params={"detail": f"PyTorch unavailable: {self._torch_error}"},
                    )
                )
            return False
        try:
            rt = self._load_torch_runtime()
            if self._warmed_model is not None and self._warmed_hidden == list(
                self.config.net.hidden
            ):
                self.model = self._warmed_model
                self._optimizer = self._warmed_optimizer
            else:
                rt["seed_all"](self.config.train.seed)
                self.model = rt["Net2048"](
                    hidden=self.config.net.hidden, seed=self.config.train.seed
                )
                self._optimizer = None
        except Exception as exc:
            self._torch_error = str(exc)
            if not self._torch_error_reported:
                self._torch_error_reported = True
                self._emit(
                    ErrorEvent(
                        code="INTERNAL_ERROR",
                        params={"detail": f"PyTorch unavailable: {self._torch_error}"},
                    )
                )
            return False
        self._warmed_model = None
        self._warmed_optimizer = None
        self._torch_attached = True
        return True

    @property
    def optimizer(self) -> Any:
        """Lazily initialize the PyTorch optimizer on first training access."""
        if self._optimizer is None:
            rt = self._load_torch_runtime()
            self._optimizer = rt["create_optimizer"](
                self.model,
                kind=self.config.train.optimizer,
                lr=self.config.train.lr,
            )
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value: Any) -> None:
        """Replace or clear (when set to None) the cached PyTorch optimizer."""
        self._optimizer = value

    # ── Public Thread-Safe API ───────────────────────────────────────────────

    def _send(
        self, cmd: str, payload: dict[str, Any] | None = None, wait: bool = False
    ) -> dict[str, Any]:
        """Enqueue a command for the session thread and optionally wait up to 10 s for a reply."""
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
        """Start continuous heuristic training on the session thread."""
        self._send("run")

    def pause(self, *, for_sweep: bool = False) -> None:
        """Pause continuous training, optionally marking the pause as sweep-triggered."""
        self._send("pause", {"for_sweep": for_sweep})

    def resume_after_sweep(self) -> None:
        """Clear the sweep-pause flag and emit a fresh snapshot."""
        self._send("resume_after_sweep")

    def step(self, move: int | None = None) -> None:
        """Execute a single heuristic step or the specified human ``move``."""
        self._send("step", {"move": move})

    def update(self, changes: dict[str, Any]) -> None:
        """Apply live configuration updates on the session thread."""
        self._send("update", changes)

    def load_model(self, model_path: str | Path) -> None:
        """Synchronously load model weights from ``model_path`` into the session."""
        self._send("load_model", {"path": str(model_path)}, wait=True)

    def close(self) -> None:
        """Stop the Lens and session thread cleanly, joining up to 3 seconds."""
        if not self._closed:
            self._closed = True
            self.lens.close()
            self._send("close")
            self._thread.join(timeout=3.0)

    stop = close
    get_snapshot = snapshot
    start = run

    def set_paused_for_sweep(self, paused: bool) -> None:
        """Toggle the sweep-induced pause state."""
        if paused:
            self.pause(for_sweep=True)
        else:
            self.resume_after_sweep()

    def reset_records(self) -> None:
        """Clear all stored game records and emit a refreshed snapshot."""
        self.storage.reset_records()
        self.emit_snapshot()

    # ── Session Thread Loop ──────────────────────────────────────────────────

    def _drain_one_queued_training(self) -> None:
        """Train on one queued human or agent sample and trigger periodic Lens checks."""
        if not self._train_queue:
            return
        board, label = self._train_queue.popleft()
        self.buffer.add(board, label)
        if not self._attach_torch_if_ready():
            return
        rt = self._load_torch_runtime()
        total_loss = 0.0
        steps = self.config.train.steps_per_move
        for _ in range(steps):
            boards, labels = self.buffer.sample(self.config.train.batch_size)
            total_loss += rt["train_batch"](self.model, self.optimizer, boards, labels)
        self._last_loss = total_loss / max(1, steps)
        self.lens.maybe_evaluate(
            self.model, self.buffer.boards(), self._total_moves, time.monotonic()
        )

    def _do_heuristic_step(self, force_emit: bool = False) -> None:
        """Run one predict-teach-train-move cycle with rate-limited ``MoveEvent`` emission."""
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

        # Step 4: Train S steps of B samples (skipped until background torch warmup completes)
        if self._attach_torch_if_ready():
            rt = self._load_torch_runtime()
            steps = self.config.train.steps_per_move
            total_loss = 0.0
            for _ in range(steps):
                boards, labels = self.buffer.sample(self.config.train.batch_size)
                total_loss += rt["train_batch"](self.model, self.optimizer, boards, labels)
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
        if self._torch_attached:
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
                self._torch_ready.wait(timeout=30.0)
                rt = self._load_torch_runtime()
                model, _extra = rt["Net2048"].load_checkpoint(payload["path"])
                self.model = model
                self._torch_attached = True
                self.config.net.hidden = list(model.hidden)
                self._optimizer = None
                if self.current_game is not None:
                    self._last_prediction = self.model.predict(self.current_game.board)
                self._emit(self._build_snapshot_locked())

            elif cmd == "agent_start":
                self._handle_agent_start(payload, out)

            elif cmd == "agent_move":
                self._handle_agent_move(payload, out)

            elif cmd == "agent_end":
                self._handle_agent_end(payload, out)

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
        """Apply runtime config changes, resetting buffer/model state when semantics require it."""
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
            self._optimizer = None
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
            if self._torch_attached:
                self._load_torch_runtime()["set_cpu_threads"](self.config.train.effective_threads())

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
                if self._torch_attached:
                    rt = self._load_torch_runtime()
                    rt["seed_all"](self.config.train.seed)
                    self.model = rt["Net2048"](hidden=new_hidden, seed=self.config.train.seed)
                else:
                    self.model = FastBootModel(hidden=new_hidden, seed=self.config.train.seed)
                self._optimizer = None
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
        """Main session loop prioritizing commands, then queued training, then live stepping."""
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
