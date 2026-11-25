"""MCP server tools, resources, prompt, and JSON-RPC dispatch (section 9.9).

Must never import PyTorch, PySide6, worker, service, or core training/session internals.
Teaching goes through the optional ``TeachingBridge`` protocol.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from nettrainer import __version__
from nettrainer.core.engine import (
    DIRECTION_NAMES,
    NAME_TO_DIRECTION,
    VALID_WIN_TARGETS,
)
from nettrainer.core.games import GameManager
from nettrainer.core.storage import Storage

SERVER_INSTRUCTIONS = (
    "This server plays 2048. Call `get_rules` once, then `start_game`. "
    "Pass the returned `game_id` to every other tool. Use `preview_moves` "
    "to see what each direction does before you move. Directions are `up`, "
    "`down`, `left`, `right`; row 0 is the top row."
)

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2026-07-28",
    "2025-11-25",
    "2025-06-18",
)

GAME_RULES_TEXT = """# 2048 Game Rules

## Board and coordinates
The board has 4 rows and 4 columns. Row 0 is at the top, row 3 is at the bottom.
Column 0 is on the left, column 3 is on the right.
In a flat list of 16 cells, `(row, col)` has index `4 * row + col`.
Empty cells hold `0`; tiles hold powers of two from `2` up to `32768`.

Directions:
- `up` (0): moves tiles toward row 0
- `down` (1): moves tiles toward row 3
- `left` (2): moves tiles toward column 0
- `right` (3): moves tiles toward column 3

## Start
A new game starts with an empty board and spawns two tiles (each is `2` with probability 0.9 or `4` with probability 0.1 on a uniform random empty cell). Score and move count start at 0.

## Move and merge rules
Each line (row for left/right, column for up/down) is read from the side tiles move toward:
1. Drop empty cells.
2. Walk from the front. If two adjacent tiles are equal, merge them into one tile of double value and advance past both.
3. Write the result from the front and pad with empty cells.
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
- Gain of a move = sum of tiles created by merging. Sliding and new tiles add nothing.
- After a valid move:
  1. If a tile reaches `win_target` (2048, 4096, 8192, 16384, or 32768), the game ends immediately as `won` (no new tile spawns).
  2. Otherwise one new tile spawns (`2` with 90%, `4` with 10%).
  3. If no valid move remains, the game ends as `lost`.
"""


class TeachingBridge(Protocol):
    """Interface passed by worker or service so MCP can drive a teaching game."""

    def start_teaching_game(
        self, *, win_target: int, seed: int | None, agent_name: str
    ) -> dict[str, Any]: ...

    def agent_make_move(
        self, *, game_id: str, direction: int, note: str | None = None
    ) -> dict[str, Any]: ...

    def end_teaching_game(self, game_id: str) -> dict[str, Any]: ...

    def get_teaching_game_state(self, game_id: str) -> dict[str, Any] | None: ...

    def preview_teaching_game(self, game_id: str) -> dict[str, Any] | None: ...

    def hint_teaching_game(
        self, game_id: str, heuristic: str, look_ahead: int
    ) -> dict[str, Any] | None: ...


_GAME_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "game_id": {"type": "string"},
        "status": {"type": "string", "enum": ["playing", "won", "lost", "abandoned"]},
        "win_target": {"type": "integer"},
        "board": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "integer"}},
        },
        "board_text": {"type": "string"},
        "score": {"type": "integer"},
        "moves": {"type": "integer"},
        "best_tile": {"type": "integer"},
        "empty_cells": {"type": "integer"},
        "valid_moves": {"type": "array", "items": {"type": "string"}},
        "assisted": {"type": "boolean"},
        "teaching": {"type": "boolean"},
    },
    "required": [
        "game_id",
        "status",
        "win_target",
        "board",
        "board_text",
        "score",
        "moves",
        "best_tile",
        "empty_cells",
        "valid_moves",
        "assisted",
        "teaching",
    ],
}

# Exact order of section 9.9.2 (MCP-08)
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_rules",
        "description": "Return the 2048 game rules, coordinate system, and merge examples.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "outputSchema": {
            "type": "object",
            "properties": {
                "rules": {"type": "string"},
                "directions": {"type": "array", "items": {"type": "string"}},
                "win_targets": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["rules", "directions", "win_targets"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "start_game",
        "description": "Start a new 2048 game and return its game_id and initial state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "win_target": {
                    "type": "integer",
                    "enum": [2048, 4096, 8192, 16384, 32768],
                },
                "seed": {"type": "integer"},
                "teach_network": {"type": "boolean", "default": False},
                "agent_label": {"type": "string"},
            },
            "additionalProperties": False,
        },
        "outputSchema": _GAME_STATE_SCHEMA,
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "get_state",
        "description": "Return the current state of a game by game_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"game_id": {"type": "string"}},
            "required": ["game_id"],
            "additionalProperties": False,
        },
        "outputSchema": _GAME_STATE_SCHEMA,
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "preview_moves",
        "description": "Preview what each direction would do before spawning a new tile.",
        "inputSchema": {
            "type": "object",
            "properties": {"game_id": {"type": "string"}},
            "required": ["game_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"type": "string"},
                "previews": {"type": "object"},
            },
            "required": ["game_id", "previews"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "make_move",
        "description": "Play one move (up, down, left, or right) in a game.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"type": "string"},
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "note": {"type": "string", "maxLength": 280},
            },
            "required": ["game_id", "direction"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "moved": {"type": "boolean"},
                "direction": {"type": "string"},
                "gain": {"type": "integer"},
                "spawned": {"type": ["object", "null"]},
                "state": _GAME_STATE_SCHEMA,
                "network": {"type": "object"},
            },
            "required": ["moved", "direction", "gain", "spawned", "state"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "make_moves",
        "description": "Play 1 to 50 moves in order, stopping on invalid move or game end.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"type": "string"},
                "directions": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["up", "down", "left", "right"]},
                    "minItems": 1,
                    "maxItems": 50,
                },
                "note": {"type": "string", "maxLength": 280},
            },
            "required": ["game_id", "directions"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "played": {"type": "array", "items": {"type": "object"}},
                "stopped_reason": {"type": ["string", "null"]},
                "state": _GAME_STATE_SCHEMA,
            },
            "required": ["played", "stopped_reason", "state"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "get_hint",
        "description": "Ask the teacher heuristic for the best move. Marks the game assisted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"type": "string"},
                "heuristic": {
                    "type": "string",
                    "enum": ["corner", "score", "space", "playouts"],
                    "default": "corner",
                },
                "look_ahead": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
            },
            "required": ["game_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"type": "string"},
                "best_move": {"type": "string"},
                "values": {"type": "object"},
                "valid_moves": {"type": "array", "items": {"type": "string"}},
                "assisted": {"type": "boolean"},
            },
            "required": ["game_id", "best_move", "values", "valid_moves", "assisted"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "end_game",
        "description": "Abandon an active game (idempotent).",
        "inputSchema": {
            "type": "object",
            "properties": {"game_id": {"type": "string"}},
            "required": ["game_id"],
            "additionalProperties": False,
        },
        "outputSchema": _GAME_STATE_SCHEMA,
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "list_games",
        "description": "List stored games newest first, optionally filtered by status or agent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["playing", "won", "lost", "abandoned"],
                },
                "agent": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"games": {"type": "array", "items": {"type": "object"}}},
            "required": ["games"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "get_records",
        "description": "Return best score, best tile, longest game, and tile ladder per player/agent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "player": {"type": "string"},
                "win_target": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"records": {"type": "array", "items": {"type": "object"}}},
            "required": ["records"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
]

RESOURCES_LIST: list[dict[str, Any]] = [
    {
        "uri": "nettrainer://rules",
        "name": "2048 Rules",
        "description": "Normative 2048 rules, coordinates, and examples.",
        "mimeType": "text/markdown",
    },
    {
        "uri": "nettrainer://records",
        "name": "2048 Records",
        "description": "Best score, best tile, longest game, and tile ladder per player and agent.",
        "mimeType": "application/json",
    },
]

RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "nettrainer://games/{game_id}",
        "name": "Game State",
        "description": "Current state of one 2048 game.",
        "mimeType": "application/json",
    }
]

PROMPTS_LIST: list[dict[str, Any]] = [
    {
        "name": "play_2048",
        "description": "Guide an AI agent to play a complete game of 2048 using nettrainer tools.",
        "arguments": [
            {
                "name": "win_target",
                "description": "Target winning tile (default 2048).",
                "required": False,
            },
            {
                "name": "teach",
                "description": "Whether to teach the live neural network (default false).",
                "required": False,
            },
        ],
    }
]


def _tool_ok(structured: dict[str, Any], text: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": structured,
        "isError": False,
    }


def _tool_error(code: str, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"error_code": code, "message": message}
    if extra:
        payload.update(extra)
    return {
        "content": [{"type": "text", "text": f"{code}: {message}"}],
        "structuredContent": payload,
        "isError": True,
    }


class NetTrainerMcpServer:
    """Protocol-agnostic MCP server handling tools, resources, prompts, and JSON-RPC 2.0."""

    def __init__(
        self,
        storage: Storage,
        game_manager: GameManager | None = None,
        *,
        teaching_bridge: TeachingBridge | None = None,
        default_win_target: int = 32768,
        hints_allowed: bool = True,
        max_open_games: int = 16,
    ) -> None:
        self.storage = storage
        self.games = (
            game_manager
            if game_manager is not None
            else GameManager(storage, max_open_games=max_open_games)
        )
        self.teaching_bridge = teaching_bridge
        self.default_win_target = default_win_target
        self.hints_allowed = hints_allowed
        self.client_name: str = "agent"

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request (supports 2026-07-28 and 2025-11-25)."""
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC request"},
            }

        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if req_id is None and method in ("notifications/initialized", "notifications/cancelled"):
            return None

        try:
            if method == "initialize":
                result = self._handle_initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                if not isinstance(name, str) or not isinstance(args, dict):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid tools/call parameters"},
                    }
                result = self.call_tool(name, args)
            elif method == "resources/list":
                result = {"resources": RESOURCES_LIST}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": RESOURCE_TEMPLATES}
            elif method == "resources/read":
                result = self.read_resource(str(params.get("uri", "")))
            elif method == "prompts/list":
                result = {"prompts": PROMPTS_LIST}
            elif method == "prompts/get":
                result = self.get_prompt(str(params.get("name", "")), params.get("arguments") or {})
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Missing parameter: {exc}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def _handle_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = str(params.get("protocolVersion", SUPPORTED_PROTOCOL_VERSIONS[0]))
        negotiated = (
            requested
            if requested in SUPPORTED_PROTOCOL_VERSIONS
            else SUPPORTED_PROTOCOL_VERSIONS[0]
        )
        client_info = params.get("clientInfo") or {}
        if isinstance(client_info, dict) and client_info.get("name"):
            self.client_name = str(client_info["name"])
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {"name": "net-trainer-2048", "version": __version__},
            "instructions": SERVER_INSTRUCTIONS,
        }

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "get_rules": self._tool_get_rules,
            "start_game": self._tool_start_game,
            "get_state": self._tool_get_state,
            "preview_moves": self._tool_preview_moves,
            "make_move": self._tool_make_move,
            "make_moves": self._tool_make_moves,
            "get_hint": self._tool_get_hint,
            "end_game": self._tool_end_game,
            "list_games": self._tool_list_games,
            "get_records": self._tool_get_records,
        }
        fn = handlers.get(name)
        if fn is None:
            return _tool_error("BAD_ARGUMENT", f"Unknown tool '{name}'. Call tools/list.")
        return fn(args)

    def _tool_get_rules(self, _args: dict[str, Any]) -> dict[str, Any]:
        data = {
            "rules": GAME_RULES_TEXT,
            "directions": list(DIRECTION_NAMES),
            "win_targets": list(VALID_WIN_TARGETS),
        }
        return _tool_ok(data, GAME_RULES_TEXT)

    def _tool_start_game(self, args: dict[str, Any]) -> dict[str, Any]:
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

    def _tool_list_games(self, args: dict[str, Any]) -> dict[str, Any]:
        status = args.get("status")
        agent = args.get("agent")
        limit = int(args.get("limit", 20))
        if not (1 <= limit <= 100):
            return _tool_error("BAD_ARGUMENT", "limit must be between 1 and 100.")
        rows = self.storage.list_games(status=status, agent_name=agent, limit=limit)
        return _tool_ok({"games": rows}, f"Found {len(rows)} game(s).")

    def _tool_get_records(self, args: dict[str, Any]) -> dict[str, Any]:
        player = args.get("player")
        win_target = args.get("win_target")
        if win_target is not None:
            win_target = int(win_target)
        recs = self.storage.get_records_grouped(player=player, win_target=win_target)
        return _tool_ok({"records": recs}, json.dumps(recs))

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "nettrainer://rules":
            return {
                "contents": [{"uri": uri, "mimeType": "text/markdown", "text": GAME_RULES_TEXT}]
            }
        if uri == "nettrainer://records":
            recs = self.storage.get_records_grouped()
            return {
                "contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(recs)}]
            }
        if uri.startswith("nettrainer://games/"):
            gid = uri.removeprefix("nettrainer://games/")
            st_res = self._tool_get_state({"game_id": gid})
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(st_res["structuredContent"]),
                    }
                ]
            }
        raise KeyError(f"Unknown resource URI: {uri}")

    def get_prompt(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != "play_2048":
            raise KeyError(f"Unknown prompt: {name}")
        win_target = int(args.get("win_target", 2048))
        teach = str(args.get("teach", "false")).lower() in ("1", "true", "yes")
        teach_line = (
            "Pass `teach_network: true` to `start_game` so every move trains the live neural network."
            if teach
            else "Start a free game (`teach_network: false`)."
        )
        text = (
            f"Play a complete game of 2048 with win_target={win_target}.\n"
            f"1. Call `get_rules` once to review the rules and coordinates.\n"
            f"2. {teach_line}\n"
            f"3. Before each decision, call `preview_moves` to inspect every valid direction.\n"
            f"4. Call `make_move` with a short `note` explaining your reasoning.\n"
            f"5. Continue until the game ends (`won` or `lost`), then summarize your score and best tile."
        )
        return {
            "description": "Play a complete game of 2048 using nettrainer MCP tools.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }
