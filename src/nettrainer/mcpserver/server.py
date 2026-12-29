"""MCP server dispatcher composing game and teaching/resource tool mixins.

Must never import PyTorch, PySide6, worker, service, or core training/session internals.
"""

from __future__ import annotations

from typing import Any

from nettrainer import __version__
from nettrainer.core.games import GameManager
from nettrainer.core.storage import Storage
from nettrainer.mcpserver._game_tools import GameToolsMixin
from nettrainer.mcpserver._teaching_tools import TeachingToolsMixin
from nettrainer.mcpserver.schemas import (
    GAME_RULES_TEXT,
    PROMPTS_LIST,
    RESOURCE_TEMPLATES,
    RESOURCES_LIST,
    SERVER_INSTRUCTIONS,
    SUPPORTED_PROTOCOL_VERSIONS,
    TOOL_DEFINITIONS,
    TeachingBridge,
    _tool_error,
)

__all__ = [
    "GAME_RULES_TEXT",
    "PROMPTS_LIST",
    "RESOURCES_LIST",
    "RESOURCE_TEMPLATES",
    "SERVER_INSTRUCTIONS",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "TOOL_DEFINITIONS",
    "NetTrainerMcpServer",
    "TeachingBridge",
]


class NetTrainerMcpServer(GameToolsMixin, TeachingToolsMixin):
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
        """Configure storage, game manager, optional teaching bridge, and limits."""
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
        """Negotiate protocol version, record client name, and return capabilities."""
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
        """Dispatch an MCP tool call by name and return a structured result."""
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
