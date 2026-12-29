"""Listing, records, resource, and prompt handlers for ``NetTrainerMcpServer``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from nettrainer.mcpserver.schemas import GAME_RULES_TEXT, _tool_error, _tool_ok

if TYPE_CHECKING:
    from nettrainer.core.storage import Storage


class TeachingToolsMixin:
    """MCP handlers for game history, records, resources, and prompt templates."""

    if TYPE_CHECKING:
        storage: Storage

        def _tool_get_state(self, args: dict[str, Any]) -> dict[str, Any]: ...

    def _tool_list_games(self, args: dict[str, Any]) -> dict[str, Any]:
        """List stored games filtered by optional status, agent name, and limit."""
        status = args.get("status")
        agent = args.get("agent")
        limit = int(args.get("limit", 20))
        if not (1 <= limit <= 100):
            return _tool_error("BAD_ARGUMENT", "limit must be between 1 and 100.")
        rows = self.storage.list_games(status=status, agent_name=agent, limit=limit)
        return _tool_ok({"games": rows}, f"Found {len(rows)} game(s).")

    def _tool_get_records(self, args: dict[str, Any]) -> dict[str, Any]:
        """Return grouped records and tile ladders from storage."""
        player = args.get("player")
        win_target = args.get("win_target")
        if win_target is not None:
            win_target = int(win_target)
        recs = self.storage.get_records_grouped(player=player, win_target=win_target)
        return _tool_ok({"records": recs}, json.dumps(recs))

    def read_resource(self, uri: str) -> dict[str, Any]:
        """Read rules, records, or an active game state resource by URI."""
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
        """Render the ``play_2048`` prompt template for the given options."""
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
