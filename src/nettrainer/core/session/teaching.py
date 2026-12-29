"""MCP agent-teaching bridge and command handlers for ``LiveSession``."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

from nettrainer.core.engine import DIRECTION_NAMES, NAME_TO_DIRECTION, board_to_list
from nettrainer.core.games import GameError, GameManager, GameRecord
from nettrainer.core.messages import (
    BestTileTriple,
    DecisionPath,
    GameOverEvent,
    MoveEvent,
    MoveStats,
    RecordSummary,
    SnapshotEvent,
)

if TYPE_CHECKING:
    from nettrainer.core.config import SessionConfig
    from nettrainer.core.model import Net2048, PredictionResult
    from nettrainer.core.training import ReplayBuffer


class TeachingMixin:
    """Mixin implementing MCP agent-teaching games on ``LiveSession``."""

    if TYPE_CHECKING:
        session_id: str
        config: SessionConfig
        game_manager: GameManager
        model: Net2048
        buffer: ReplayBuffer
        current_game: GameRecord | None
        _teaching_game_id: str | None
        _teaching_agent_name: str | None
        _last_prediction: PredictionResult | None
        _agreement_window: deque[int]
        _total_moves: int
        _total_games: int
        _last_teacher_move: int | None
        _last_agree: bool | None
        _last_loss: float
        _train_queue: deque[tuple[int, int]]
        _session_tile_ladder: dict[int, int]

        def _send(
            self, cmd: str, payload: dict[str, Any] | None = None, wait: bool = False
        ) -> dict[str, Any]: ...
        def _emit(self, model_obj: Any) -> None: ...
        def _build_snapshot_locked(self) -> SnapshotEvent: ...
        def _current_agreement(self) -> float: ...
        def _check_and_emit_records(self, game: GameRecord, agreement: float) -> bool: ...
        def _build_record_summary(self, agent_name: str | None = None) -> RecordSummary: ...
        def _record_finished_game_ladder(self, game: GameRecord) -> None: ...

    def start_teaching_game(
        self, *, win_target: int, seed: int | None, agent_name: str
    ) -> dict[str, Any]:
        """MCP-facing wrapper to start a teaching game, returning ``{ok, state|error}``."""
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
        """MCP-facing wrapper to play one integer-indexed move in a teaching game."""
        try:
            res = self.agent_move(game_id, DIRECTION_NAMES[direction], note=note)
            return {"ok": True, **res}
        except GameError as exc:
            return {"ok": False, "error": exc.code, **exc.params}

    def end_teaching_game(self, game_id: str) -> dict[str, Any]:
        """MCP-facing wrapper to end a teaching game, returning ``{ok, state|error}``."""
        try:
            state = self.end_agent_teaching(game_id)
            return {"ok": True, "state": state}
        except GameError as exc:
            return {"ok": False, "error": exc.code}

    def get_teaching_game_state(self, game_id: str) -> dict[str, Any] | None:
        """Return state for ``game_id`` if it is the active teaching game, else None."""
        if not self.is_teaching_game(game_id):
            return None
        return self.game_manager.get_state_dict(game_id)

    def preview_teaching_game(self, game_id: str) -> dict[str, Any] | None:
        """Preview all four moves for the active teaching game, or None if not teaching."""
        if not self.is_teaching_game(game_id):
            return None
        res = self.game_manager.preview_moves(game_id)
        return dict(res["previews"])

    def hint_teaching_game(
        self, game_id: str, heuristic: str, look_ahead: int
    ) -> dict[str, Any] | None:
        """Request a teacher hint for the active teaching game, or None if not teaching."""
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
        """Return True when ``game_id`` matches the currently active teaching game."""
        return self._teaching_game_id == game_id

    def end_agent_teaching(self, game_id: str) -> dict[str, Any]:
        """Synchronously end the active agent teaching game on the session thread."""
        res = self._send("agent_end", {"game_id": game_id}, wait=True)
        return dict(res["state"])

    # ── Session-thread handlers ──────────────────────────────────────────────

    def _handle_agent_start(self, payload: dict[str, Any], out: dict[str, Any] | None) -> None:
        """Start an agent-taught game if enabled and no other agent is currently teaching."""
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

    def _handle_agent_move(self, payload: dict[str, Any], out: dict[str, Any] | None) -> None:
        """Apply an agent move, queue training, emit move/game-over events, and populate ``out``."""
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
                "probabilities": {DIRECTION_NAMES[i]: round(pred.probs[i], 4) for i in range(4)},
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

    def _handle_agent_end(self, payload: dict[str, Any], out: dict[str, Any] | None) -> None:
        """End ``game_id`` and clear teaching state if it was the active teaching game."""
        gid = str(payload["game_id"])
        state = self.game_manager.end_game(gid)
        if gid == self._teaching_game_id:
            self._teaching_game_id = None
            self._teaching_agent_name = None
            self.current_game = None
            self._last_prediction = None
        if out is not None:
            out["state"] = state
