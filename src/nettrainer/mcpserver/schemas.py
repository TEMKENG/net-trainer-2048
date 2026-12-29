"""MCP tool/resource/prompt schemas, rules text, and response helpers (section 9.9)."""

from __future__ import annotations

from typing import Any, Protocol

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
    ) -> dict[str, Any]:
        """Start a teaching game attached to the live training session."""
        ...

    def agent_make_move(
        self, *, game_id: str, direction: int, note: str | None = None
    ) -> dict[str, Any]:
        """Submit one agent move to train the live network."""
        ...

    def end_teaching_game(self, game_id: str) -> dict[str, Any]:
        """Abandon an active teaching game and release the teaching slot."""
        ...

    def get_teaching_game_state(self, game_id: str) -> dict[str, Any] | None:
        """Return the current teaching game state, or None if not managed."""
        ...

    def preview_teaching_game(self, game_id: str) -> dict[str, Any] | None:
        """Return move previews for an active teaching game, or None."""
        ...

    def hint_teaching_game(
        self, game_id: str, heuristic: str, look_ahead: int
    ) -> dict[str, Any] | None:
        """Return a teacher heuristic hint for a teaching game, or None."""
        ...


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
    """Build a successful MCP tool result with text and structured content."""
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": structured,
        "isError": False,
    }


def _tool_error(code: str, message: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a standardized MCP tool error payload carrying ``error_code``."""
    payload: dict[str, Any] = {"error_code": code, "message": message}
    if extra:
        payload.update(extra)
    return {
        "content": [{"type": "text", "text": f"{code}: {message}"}],
        "structuredContent": payload,
        "isError": True,
    }
