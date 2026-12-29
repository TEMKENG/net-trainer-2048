"""Gameplay, preview, hint, and open-game MCP tool handlers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from nettrainer.core.engine import DIRECTION_NAMES, NAME_TO_DIRECTION, VALID_WIN_TARGETS
from nettrainer.mcpserver.schemas import GAME_RULES_TEXT, _tool_error, _tool_ok

if TYPE_CHECKING:
    from nettrainer.core.games import GameManager
    from nettrainer.core.storage import Storage
    from nettrainer.mcpserver.schemas import TeachingBridge


class GameToolsMixin:
    """MCP tool handlers for rules, starting/ending games, state, previews, moves, and hints."""

    if TYPE_CHECKING:
        storage: Storage
        games: GameManager
        teaching_bridge: TeachingBridge | None
        default_win_target: int
        hints_allowed: bool
        client_name: str

    def _tool_get_rules(self, _args: dict[str, Any]) -> dict[str, Any]:
        """Return normative 2048 rules, direction names, and valid win targets."""
        data = {
            "rules": GAME_RULES_TEXT,
            "directions": list(DIRECTION_NAMES),
            "win_targets": list(VALID_WIN_TARGETS),
        }
        return _tool_ok(data, GAME_RULES_TEXT)

    def _tool_start_game(self, args: dict[str, Any]) -> dict[str, Any]:
        """Create a free game or start a live teaching game via ``teaching_bridge``."""
        win_target = args.get("win_target", self.default_win_target)
        if win_target not in VALID_WIN_TARGETS:
            return _tool_error(
                "BAD_ARGUMENT", f"win_target must be one of {list(VALID_WIN_TARGETS)}."
            )
        seed = args.get("seed")
        if seed is not None and not isinstance(seed, int):
            return _tool_error("BAD_ARGUMENT", "seed must be an integer.")
        teach_network = bool(args.get("teach_network", False))
        agent_label = str(args.get("agent_label") or self.client_name)

        if teach_network:
            if self.teaching_bridge is None:
                return _tool_error(
                    "TEACHING_OFF",
                    "Teaching is not available on this server; start a free game with teach_network=false instead.",
                )
            res = self.teaching_bridge.start_teaching_game(
                win_target=win_target, seed=seed, agent_name=agent_label
            )
            if not res.get("ok"):
                err = str(res.get("error", "TEACHING_OFF"))
                if err == "TEACHING_BUSY":
                    other = res.get("agent_name", "another agent")
                    return _tool_error(
                        "TEACHING_BUSY",
                        f"Teaching is currently busy with {other}. Wait or start a free game.",
                    )
                return _tool_error(
                    "TEACHING_OFF",
                    "The user has not selected AI agent as teacher; a free game with teach_network=false is available.",
                )
            state = res["state"]
            return _tool_ok(
                state, f"Started teaching game {state['game_id']}.\n{state['board_text']}"
            )

        try:
            game = self.games.create_game(
                player="agent",
                win_target=win_target,
                seed=seed,
                agent_name=agent_label,
                teaching=False,
                record_moves=True,
                track_open=True,
            )
        except RuntimeError as exc:
            if getattr(exc, "code", None) == "TOO_MANY_GAMES" or str(exc) == "TOO_MANY_GAMES":
                open_ids = [g.game_id for g in self.games.list_open_games()]
                return _tool_error(
                    "TOO_MANY_GAMES",
                    f"16 games are already open ({', '.join(open_ids)}). Call end_game to close one first.",
                    {"open_games": open_ids},
                )
            raise
        state = game.state_dict()
        return _tool_ok(state, f"Started game {state['game_id']}.\n{state['board_text']}")

    def _tool_get_state(self, args: dict[str, Any]) -> dict[str, Any]:
        """Fetch current state for an active teaching or free game."""
        gid = str(args.get("game_id", ""))
        if self.teaching_bridge is not None:
            tstate = self.teaching_bridge.get_teaching_game_state(gid)
            if tstate is not None:
                return _tool_ok(tstate, f"Game {gid} ({tstate['status']}):\n{tstate['board_text']}")
        game = self.games.get_open_game(gid)
        if game is not None:
            state = game.state_dict()
            return _tool_ok(state, f"Game {gid} ({state['status']}):\n{state['board_text']}")
        return _tool_error(
            "UNKNOWN_GAME", f"No active game with id '{gid}'. Call list_games or start_game."
        )

    def _tool_preview_moves(self, args: dict[str, Any]) -> dict[str, Any]:
        """Preview board outcomes for each direction before a new tile spawns."""
        gid = str(args.get("game_id", ""))
        if self.teaching_bridge is not None:
            previews = self.teaching_bridge.preview_teaching_game(gid)
            if previews is not None:
                return _tool_ok({"game_id": gid, "previews": previews}, json.dumps(previews))
        game = self.games.get_open_game(gid)
        if game is None:
            return _tool_error(
                "UNKNOWN_GAME", f"No active game with id '{gid}'. Call list_games or start_game."
            )
        previews = self.games.preview_moves(game)
        return _tool_ok({"game_id": gid, "previews": previews}, json.dumps(previews))

    def _tool_make_move(self, args: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply one move on a teaching or free game."""
        gid = str(args.get("game_id", ""))
        dir_str = str(args.get("direction", "")).lower()
        if dir_str not in NAME_TO_DIRECTION:
            return _tool_error("BAD_ARGUMENT", "direction must be one of: up, down, left, right.")
        note = args.get("note")
        if note is not None:
            note = str(note)
            if len(note) > 280:
                return _tool_error("BAD_ARGUMENT", "note must be at most 280 characters.")
        direction = NAME_TO_DIRECTION[dir_str]

        if self.teaching_bridge is not None:
            tstate = self.teaching_bridge.get_teaching_game_state(gid)
            if tstate is not None:
                res = self.teaching_bridge.agent_make_move(
                    game_id=gid, direction=direction, note=note
                )
                if not res.get("ok"):
                    err = res.get("error", "INVALID_MOVE")
                    if err == "GAME_OVER":
                        return _tool_error(
                            "GAME_OVER",
                            f"Game {gid} has ended ({res.get('status')}). Call start_game to begin a new one.",
                        )
                    valid = res.get("valid_moves", [])
                    return _tool_error(
                        "INVALID_MOVE",
                        f"Direction '{dir_str}' does not change the board. Valid moves: {', '.join(valid)}.",
                        {"valid_moves": valid},
                    )
                payload = {k: v for k, v in res.items() if k != "ok"}
                st = payload["state"]
                return _tool_ok(
                    payload,
                    f"Moved {dir_str} (+{payload['gain']}). Score {st['score']}, status {st['status']}.\n{st['board_text']}",
                )

        game = self.games.get_open_game(gid)
        if game is None:
            stored = self.storage.get_game(gid)
            if stored is not None and stored["status"] != "playing":
                return _tool_error(
                    "GAME_OVER",
                    f"Game {gid} already ended with status '{stored['status']}'. Call start_game to start a new game.",
                )
            return _tool_error(
                "UNKNOWN_GAME", f"No game with id '{gid}'. Call list_games or start_game."
            )
        if game.status != "playing":
            return _tool_error(
                "GAME_OVER", f"Game {gid} has ended ({game.status}). Call start_game."
            )

        step_res = self.games.apply_move(game, direction, note=note)
        if not step_res.valid:
            valid = game.state_dict()["valid_moves"]
            return _tool_error(
                "INVALID_MOVE",
                f"Direction '{dir_str}' does not change the board. Valid moves: {', '.join(valid)}.",
                {"valid_moves": valid},
            )

        state = game.state_dict()
        payload = {
            "moved": True,
            "direction": dir_str,
            "gain": step_res.gain,
            "spawned": (
                {
                    "row": step_res.spawn_cell // 4,
                    "col": step_res.spawn_cell % 4,
                    "value": step_res.spawn_value,
                }
                if step_res.spawn_cell is not None
                else None
            ),
            "state": state,
        }
        return _tool_ok(
            payload,
            f"Moved {dir_str} (+{step_res.gain}). Score {state['score']}, status {state['status']}.\n{state['board_text']}",
        )

    def _tool_make_moves(self, args: dict[str, Any]) -> dict[str, Any]:
        """Apply a sequence of 1–50 moves, stopping on invalid move or game end."""
        gid = str(args.get("game_id", ""))
        directions = args.get("directions")
        if not isinstance(directions, list) or not (1 <= len(directions) <= 50):
            return _tool_error(
                "BAD_ARGUMENT", "directions must be a list of 1 to 50 direction names."
            )
        note = args.get("note")
        played: list[dict[str, Any]] = []
        stopped_reason: str | None = None
        last_state: dict[str, Any] | None = None

        for idx, d in enumerate(directions):
            res = self._tool_make_move(
                {"game_id": gid, "direction": d, "note": note if idx == 0 else None}
            )
            if res["isError"]:
                code = res["structuredContent"].get("error_code", "ERROR")
                if not played and code in ("UNKNOWN_GAME", "GAME_OVER", "BAD_ARGUMENT"):
                    return res
                stopped_reason = code
                break
            sc = res["structuredContent"]
            played.append(
                {"direction": sc["direction"], "gain": sc["gain"], "spawned": sc["spawned"]}
            )
            last_state = sc["state"]
            if last_state["status"] != "playing":
                stopped_reason = last_state["status"]
                break

        if last_state is None:
            st_res = self._tool_get_state({"game_id": gid})
            if st_res["isError"]:
                return st_res
            last_state = st_res["structuredContent"]

        data = {"played": played, "stopped_reason": stopped_reason, "state": last_state}
        return _tool_ok(
            data,
            f"Played {len(played)} move(s). Score {last_state['score']}, status {last_state['status']}.",
        )

    def _tool_get_hint(self, args: dict[str, Any]) -> dict[str, Any]:
        """Query the teacher heuristic and mark the game as assisted."""
        if not self.hints_allowed:
            return _tool_error(
                "HINTS_OFF", "Hints are disabled in settings; preview_moves is still available."
            )
        gid = str(args.get("game_id", ""))
        heuristic = str(args.get("heuristic", "corner"))
        if heuristic not in ("corner", "score", "space", "playouts"):
            return _tool_error(
                "BAD_ARGUMENT", "heuristic must be one of: corner, score, space, playouts."
            )
        look_ahead = args.get("look_ahead", 3)
        if not isinstance(look_ahead, int) or not (1 <= look_ahead <= 10):
            return _tool_error("BAD_ARGUMENT", "look_ahead must be an integer between 1 and 10.")

        if self.teaching_bridge is not None:
            thint = self.teaching_bridge.hint_teaching_game(gid, heuristic, look_ahead)
            if thint is not None:
                data = {"game_id": gid, "assisted": True, **thint}
                return _tool_ok(data, f"Hint: {data['best_move']} (game is now marked assisted).")

        game = self.games.get_open_game(gid)
        if game is None:
            return _tool_error(
                "UNKNOWN_GAME", f"No active game with id '{gid}'. Call list_games or start_game."
            )
        if game.status != "playing":
            return _tool_error(
                "GAME_OVER", f"Game {gid} has ended ({game.status}). Call start_game."
            )
        res = self.games.get_hint(game, heuristic=heuristic, look_ahead=look_ahead)
        data = {
            "game_id": gid,
            "best_move": DIRECTION_NAMES[res.best_move],
            "values": {DIRECTION_NAMES[i]: float(res.values[i]) for i in range(4)},
            "valid_moves": [DIRECTION_NAMES[i] for i in range(4) if res.valid_moves[i]],
            "assisted": True,
        }
        return _tool_ok(data, f"Hint: {data['best_move']} (game is now marked assisted).")

    def _tool_end_game(self, args: dict[str, Any]) -> dict[str, Any]:
        """Idempotently abandon an active game or return a finished game's summary."""
        gid = str(args.get("game_id", ""))
        if self.teaching_bridge is not None:
            res = self.teaching_bridge.end_teaching_game(gid)
            if res.get("ok"):
                state = res["state"]
                return _tool_ok(state, f"Game {gid} ended ({state['status']}).")

        game = self.games.get_open_game(gid)
        if game is not None:
            self.games.abandon_game(game)
            state = game.state_dict()
            return _tool_ok(state, f"Game {gid} ended ({state['status']}).")

        stored = self.storage.get_game(gid)
        if stored is not None:
            state = {
                "game_id": gid,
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
            return _tool_ok(state, f"Game {gid} is already {state['status']}.")

        return _tool_error(
            "UNKNOWN_GAME", f"No game with id '{gid}'. Call list_games or start_game."
        )
