"""Game lifecycle management, game IDs, records, replay, and free agent games.

Implements section 4.1.7, 4.6, 9.9.3, and ARC-10.
"""

from __future__ import annotations

import random
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from nettrainer.core.engine import (
    DIRECTION_NAMES,
    NAME_TO_DIRECTION,
    VALID_WIN_TARGETS,
    best_tile,
    board_to_grid,
    board_to_list,
    board_to_text,
    count_empty,
    move_board,
    new_game_board,
    step_board,
    valid_moves_mask,
)
from nettrainer.core.storage import Storage, utc_now_iso
from nettrainer.core.teacher import choose_move as teacher_best_move

RULES_MARKDOWN = """# 2048 Game Rules

## Board and directions
The board has 4 rows and 4 columns. Row 0 is at the top, row 3 is at the bottom.
Column 0 is on the left, column 3 is on the right.
In a flat list of 16 values, cell `(r, c)` has index `4*r + c`.
Empty cells hold `0`; tiles hold powers of two from `2` up to `32768`.

Directions:
- `up` (0): tiles move toward row 0
- `down` (1): tiles move toward row 3
- `left` (2): tiles move toward column 0
- `right` (3): tiles move toward column 3

## Start
A new game starts with an empty board and spawns two tiles (`2` with p=0.9, `4` with p=0.1 on a uniform empty cell). Score and move count start at 0.

## Move and merge rules
Each line is read from the side tiles move toward:
1. Drop empty cells.
2. Walk from the front. If two adjacent tiles are equal, merge them into one tile of double value and advance past both.
3. Write the result from the front and fill the rest with empty cells.
A tile merges at most once per move. A move is valid only if at least one cell changes.

Examples (moving `left`, `.` is empty):
- `2 2 . .` -> `4 . . .` (gain 4)
- `2 2 2 .` -> `4 2 . .` (gain 4)
- `2 2 2 2` -> `4 4 . .` (gain 8)
- `4 4 8 .` -> `8 8 . .` (gain 8)
- `2 . 2 4` -> `4 4 . .` (gain 4)
- `. . . 2` -> `2 . . .` (gain 0)
- `2 4 8 16` -> `2 4 8 16` (invalid on its own)

## Score and end of game
- Move gain = sum of tiles created by merging. Sliding and new tiles add nothing.
- After a valid move:
  1. If a tile reaches `win_target` (2048, 4096, 8192, 16384, or 32768), the game ends as `won` and no new tile spawns.
  2. Otherwise one new tile spawns (`2` with 90%, `4` with 10%).
  3. If no valid move remains, the game ends as `lost`.
"""


class GameError(RuntimeError):
    """Structured domain error carrying an MCP/UI error code (9.9.5)."""

    def __init__(self, code: str, message: str, params: dict[str, Any] | None = None) -> None:
        """Create a structured error with a stable ``code`` and optional template ``params``."""
        super().__init__(message)
        self.code = code
        self.message = message
        self.params = params or {}


def generate_game_id() -> str:
    """Generate a random game ID with at least 60 bits of entropy (9.9.3)."""
    return f"g_{secrets.token_hex(8)}"


@dataclass
class GameInstance:
    """In-memory state of an active or finished 2048 game."""

    game_id: str
    seed: int
    win_target: int
    player: str
    agent_name: str | None
    teacher: str | None
    session_id: str | None
    run_id: str | None
    teaching: bool
    record_moves: bool
    rng: random.Random = field(repr=False)
    board: int = 0
    score: int = 0
    moves: int = 0
    best_tile: int = 0
    status: str = "playing"
    assisted: bool = False
    invalid_attempts: int = 0
    best_agreement: float | None = None
    last_activity: float = field(default_factory=time.monotonic)
    _pending_moves: list[tuple[str, int, int, int, int | None, int | None, str | None]] = field(
        default_factory=list, repr=False
    )
    _last_flush: float = field(default_factory=time.monotonic, repr=False)

    def state_dict(self) -> dict[str, Any]:
        """Return the MCP / API state dictionary (section 9.9.3)."""
        mask = valid_moves_mask(self.board)
        valid_names = (
            [DIRECTION_NAMES[i] for i in range(4) if mask[i]] if self.status == "playing" else []
        )
        return {
            "game_id": self.game_id,
            "status": self.status,
            "win_target": self.win_target,
            "board": board_to_grid(self.board),
            "board_text": board_to_text(self.board),
            "score": self.score,
            "moves": self.moves,
            "best_tile": self.best_tile,
            "empty_cells": count_empty(self.board),
            "valid_moves": valid_names,
            "assisted": self.assisted,
            "teaching": self.teaching,
        }

    def to_mcp_state(self) -> dict[str, Any]:
        """Alias for ``state_dict``."""
        return self.state_dict()


def replay_game(
    seed: int,
    moves: list[dict[str, Any]],
    win_target: int = 32768,
) -> tuple[int, int, str]:
    """Replay a game from its seed and stored moves (FR-ENG-13)."""
    rng = random.Random(seed)
    board = new_game_board(rng)
    score = 0
    status = "playing"
    for mv in moves:
        res = step_board(board, int(mv["direction"]), rng, win_target=win_target)
        if not res.valid:
            raise ValueError(f"Stored move {mv['n']} was invalid during replay")
        if mv.get("spawn_cell") is not None and res.spawn_cell != mv["spawn_cell"]:
            raise ValueError(f"Replay spawn_cell mismatch at move {mv['n']}")
        if mv.get("spawn_value") is not None and res.spawn_value != mv["spawn_value"]:
            raise ValueError(f"Replay spawn_value mismatch at move {mv['n']}")
        board = res.board
        score += res.gain
        status = res.status
    return board, score, status


class GameManager:
    """Creates, tracks, persists, and queries 2048 games (ARC-10, FR-AGT-13)."""

    def __init__(
        self,
        storage: Storage,
        max_open_games: int = 16,
        default_win_target: int = 32768,
        hints_allowed: bool = True,
        hints_enabled: bool | None = None,
    ) -> None:
        """Initialize the game manager with open-game limit and hint policy."""
        self.storage = storage
        self.max_open_games = max_open_games
        self.default_win_target = default_win_target
        self.hints_allowed = hints_enabled if hints_enabled is not None else hints_allowed
        self._open_games: dict[str, GameInstance] = {}
        self._lock = threading.RLock()

    def create_game(
        self,
        *,
        player: str,
        win_target: int | None = None,
        seed: int | None = None,
        agent_name: str | None = None,
        teacher: str | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
        teaching: bool = False,
        record_moves: bool | None = None,
        track_open: bool = False,
    ) -> GameInstance:
        """Start a new game, persist its initial row, and return the ``GameInstance``."""
        target = win_target if win_target is not None else self.default_win_target
        if target not in VALID_WIN_TARGETS:
            raise GameError(
                "BAD_ARGUMENT",
                f"win_target must be one of {list(VALID_WIN_TARGETS)}.",
            )
        with self._lock:
            self.cleanup_stale_open_games()
            if track_open and len(self._open_games) >= self.max_open_games:
                open_ids = list(self._open_games.keys())
                raise GameError(
                    "TOO_MANY_GAMES",
                    f"{self.max_open_games} games are already open ({', '.join(open_ids)}). "
                    "Call end_game to close one first.",
                    {"open_games": open_ids},
                )

            actual_seed = seed if seed is not None else secrets.randbits(31)
            rng = random.Random(actual_seed)
            board = new_game_board(rng)
            gid = generate_game_id()
            bt = best_tile(board)
            should_record = (
                record_moves if record_moves is not None else player in ("human", "agent")
            )

            game = GameInstance(
                game_id=gid,
                seed=actual_seed,
                win_target=target,
                player=player,
                agent_name=agent_name,
                teacher=teacher,
                session_id=session_id,
                run_id=run_id,
                teaching=teaching,
                record_moves=should_record,
                rng=rng,
                board=board,
                best_tile=bt,
            )
            self.storage.insert_game(
                game_id=gid,
                session_id=session_id,
                run_id=run_id,
                player=player,
                agent_name=agent_name,
                teacher=teacher,
                seed=actual_seed,
                win_target=target,
                status="playing",
                score=0,
                best_tile=bt,
                moves=0,
            )
            self._open_games[gid] = game
            return game

    def start_game(
        self,
        *,
        player: str = "agent",
        win_target: int | None = None,
        seed: int | None = None,
        agent_name: str | None = None,
        teacher: str | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
        teaching: bool = False,
        store_moves: bool | None = None,
        enforce_limit: bool = True,
    ) -> GameInstance:
        """Start a game (tracked when ``enforce_limit=True``)."""
        return self.create_game(
            player=player,
            win_target=win_target,
            seed=seed,
            agent_name=agent_name,
            teacher=teacher,
            session_id=session_id,
            run_id=run_id,
            teaching=teaching,
            record_moves=store_moves if store_moves is not None else True,
            track_open=enforce_limit,
        )

    def get_open_game(self, game_id: str) -> GameInstance | None:
        """Return the active in-memory ``GameInstance`` for ``game_id``, or None."""
        with self._lock:
            return self._open_games.get(game_id)

    def list_open_games(self) -> list[GameInstance]:
        """Evict stale games and return all currently open ``GameInstance`` objects."""
        with self._lock:
            self.cleanup_stale_open_games()
            return list(self._open_games.values())

    def get_state_dict(self, game_id: str) -> dict[str, Any]:
        """Return MCP state dict for an open game or raise ``UNKNOWN_GAME``."""
        game = self.get_open_game(game_id)
        if game is not None:
            return game.state_dict()
        stored = self.storage.get_game(game_id)
        if stored is not None:
            return {
                "game_id": game_id,
                "status": stored["status"],
                "win_target": int(stored["win_target"]),
                "board": [[0, 0, 0, 0] for _ in range(4)],
                "board_text": "",
                "score": int(stored["score"]),
                "moves": int(stored["moves"]),
                "best_tile": int(stored["best_tile"]),
                "empty_cells": 0,
                "valid_moves": [],
                "assisted": bool(stored["assisted"]),
                "teaching": False,
            }
        raise GameError(
            "UNKNOWN_GAME",
            f"No game with id '{game_id}'. Call list_games or start_game.",
        )

    def apply_move(
        self,
        game_or_id: GameInstance | str,
        direction: int | str,
        note: str | None = None,
        best_agreement: float | None = None,
    ) -> Any:
        """Apply one move.

        When called with a ``GameInstance``, returns ``StepResult``.
        When called with a ``game_id`` string (from MCP), raises ``GameError`` on
        unknown/finished/invalid moves and returns ``(GameInstance, StepResult)``.
        """
        by_id = isinstance(game_or_id, str)
        if isinstance(direction, str):
            d_key = direction.lower()
            if d_key not in NAME_TO_DIRECTION:
                raise GameError("BAD_ARGUMENT", "direction must be up, down, left, or right.")
            d_int = NAME_TO_DIRECTION[d_key]
        else:
            d_int = int(direction)

        if note is not None and len(note) > 280:
            raise GameError("BAD_ARGUMENT", "note must be at most 280 characters.")

        with self._lock:
            if isinstance(game_or_id, str):
                found = self._open_games.get(game_or_id)
                if found is None:
                    stored = self.storage.get_game(game_or_id)
                    if stored is not None and stored["status"] != "playing":
                        raise GameError(
                            "GAME_OVER",
                            f"Game {game_or_id} has ended ({stored['status']}). Call start_game for a new game.",
                        )
                    raise GameError(
                        "UNKNOWN_GAME",
                        f"No game with id '{game_or_id}'. Call list_games or start_game.",
                    )
                game = found
            else:
                game = game_or_id

            if game.status != "playing":
                raise GameError(
                    "GAME_OVER",
                    f"Game {game.game_id} has ended ({game.status}). Call start_game for a new game.",
                )

            res = step_board(game.board, d_int, game.rng, win_target=game.win_target)
            game.last_activity = time.monotonic()

            if not res.valid:
                game.invalid_attempts += 1
                self.storage.update_game(
                    game.game_id,
                    invalid_attempts=game.invalid_attempts,
                )
                if by_id:
                    valid = game.state_dict()["valid_moves"]
                    raise GameError(
                        "INVALID_MOVE",
                        f"Direction '{DIRECTION_NAMES[d_int]}' does not change the board. "
                        f"Valid moves: {', '.join(valid)}.",
                        {"valid_moves": valid},
                    )
                return res

            game.board = res.board
            game.score += res.gain
            game.moves += 1
            game.best_tile = max(game.best_tile, res.best_tile)
            game.status = res.status
            if best_agreement is not None and (
                game.best_agreement is None or best_agreement > game.best_agreement
            ):
                game.best_agreement = best_agreement

            clean_note = note[:280] if note is not None else None
            if game.record_moves:
                game._pending_moves.append(
                    (
                        game.game_id,
                        game.moves,
                        d_int,
                        res.gain,
                        res.spawn_cell,
                        res.spawn_value,
                        clean_note,
                    )
                )

            now = time.monotonic()
            ended = game.status != "playing"
            if ended or (now - game._last_flush >= 2.0):
                self.flush_game(game, ended=ended)
            if ended:
                self._open_games.pop(game.game_id, None)
            return (game, res) if by_id else res

    def flush_game(self, game: GameInstance, ended: bool = False) -> None:
        """Persist buffered moves and current game metadata to SQLite."""
        with self._lock:
            if game._pending_moves:
                self.storage.insert_game_moves(game._pending_moves)
                game._pending_moves.clear()
            game._last_flush = time.monotonic()
            self.storage.update_game(
                game.game_id,
                status=game.status,
                score=game.score,
                best_tile=game.best_tile,
                moves=game.moves,
                assisted=game.assisted,
                invalid_attempts=game.invalid_attempts,
                best_agreement=game.best_agreement,
                ended_at=utc_now_iso() if ended else None,
            )

    def flush_all(self) -> None:
        """Flush buffered moves and metadata for every open game to SQLite."""
        with self._lock:
            for g in list(self._open_games.values()):
                self.flush_game(g, ended=False)

    def abandon_game(self, game: GameInstance) -> None:
        """Mark a playing game abandoned, flush its final state, and drop it from open games."""
        with self._lock:
            if game.status == "playing":
                game.status = "abandoned"
                self.flush_game(game, ended=True)
            self._open_games.pop(game.game_id, None)

    def end_game(self, game_id: str) -> dict[str, Any]:
        """Abandon an open game by ID (idempotent for already ended games)."""
        with self._lock:
            game = self._open_games.get(game_id)
            if game is not None:
                self.abandon_game(game)
                return game.state_dict()
            return self.get_state_dict(game_id)

    def preview_moves(self, game_or_id: GameInstance | str) -> dict[str, Any]:
        """Preview all four directions without mutating the game (FR-AGT-11)."""
        by_id = isinstance(game_or_id, str)
        if isinstance(game_or_id, str):
            found = self.get_open_game(game_or_id)
            if found is None:
                raise GameError(
                    "UNKNOWN_GAME",
                    f"No active game with id '{game_or_id}'. Call list_games or start_game.",
                )
            game = found
        else:
            game = game_or_id

        previews: dict[str, dict[str, Any]] = {}
        for d, name in enumerate(DIRECTION_NAMES):
            nb, gain, valid = move_board(game.board, d)
            previews[name] = {
                "valid": valid,
                "board": board_to_grid(nb),
                "gain": gain,
                "empty_cells": count_empty(nb),
            }
        return {"game_id": game.game_id, "previews": previews} if by_id else previews

    def get_hint(
        self,
        game_or_id: GameInstance | str,
        heuristic: str = "corner",
        look_ahead: int = 3,
    ) -> Any:
        """Ask the teacher for a hint and mark the game as assisted (FR-AGT-10)."""
        if not self.hints_allowed:
            raise GameError(
                "HINTS_OFF",
                "Hints are disabled in settings; preview_moves is still allowed.",
            )
        if heuristic not in ("corner", "score", "space", "playouts"):
            raise GameError(
                "BAD_ARGUMENT",
                "heuristic must be one of: corner, score, space, playouts.",
            )
        if not (1 <= look_ahead <= 10):
            raise GameError("BAD_ARGUMENT", "look_ahead must be between 1 and 10.")

        by_id = isinstance(game_or_id, str)
        with self._lock:
            if isinstance(game_or_id, str):
                found = self.get_open_game(game_or_id)
                if found is None:
                    raise GameError(
                        "UNKNOWN_GAME",
                        f"No active game with id '{game_or_id}'. Call list_games or start_game.",
                    )
                game = found
            else:
                game = game_or_id
            if game.status != "playing":
                raise GameError(
                    "GAME_OVER",
                    f"Game {game.game_id} has ended ({game.status}). Start a new game.",
                )
            game.assisted = True
            self.storage.update_game(game.game_id, assisted=True)
            res = teacher_best_move(game.board, heuristic=heuristic, depth=look_ahead)
            if not by_id:
                return res
            return {
                "game_id": game.game_id,
                "best_move": DIRECTION_NAMES[res.best_move],
                "values": {DIRECTION_NAMES[i]: float(res.values[i]) for i in range(4)},
                "valid_moves": [DIRECTION_NAMES[i] for i in range(4) if res.valid_moves[i]],
                "assisted": True,
            }

    def cleanup_stale_open_games(self, timeout_seconds: float = 86400.0) -> int:
        """Abandon open games idle longer than ``timeout_seconds`` and return the count."""
        now = time.monotonic()
        stale = [g for g in self._open_games.values() if (now - g.last_activity) > timeout_seconds]
        for g in stale:
            self.abandon_game(g)
        return len(stale)

    def board_list(self, game: GameInstance) -> list[int]:
        """Unpack ``game.board`` into a flat 16-element list of tile values."""
        return board_to_list(game.board)


GameRecord = GameInstance
