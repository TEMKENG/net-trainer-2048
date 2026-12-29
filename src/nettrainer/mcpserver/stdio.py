"""Stdio entry point ``nettrainer-mcp`` for MCP clients (Claude Code, Claude Desktop, Codex).

Never imports PyTorch (ARC-04, NFR-MCP-03).
Writes ONLY MCP JSON-RPC messages to stdout; all logs go to stderr (NFR-MCP-05).
"""

from __future__ import annotations

import json
import logging
import sys

from nettrainer.core.config import McpConfig, resolve_data_dir
from nettrainer.core.games import GameManager
from nettrainer.core.storage import Storage
from nettrainer.mcpserver.server import NetTrainerMcpServer


def _configure_stderr_logging() -> None:
    """Send structured warning logs to stderr so stdout carries pure JSON-RPC."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    )


def main() -> int:
    """Run the MCP server over standard input and standard output."""
    _configure_stderr_logging()
    data_dir = resolve_data_dir()
    mcp_cfg = McpConfig.from_env()
    storage = Storage(data_dir)
    game_manager = GameManager(
        storage,
        max_open_games=mcp_cfg.max_open_games,
        hints_enabled=mcp_cfg.hints,
    )
    server = NetTrainerMcpServer(storage, game_manager, teaching_bridge=None)

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue

            if not isinstance(req, dict):
                continue

            resp = server.handle_jsonrpc(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        game_manager.flush_all()
        storage.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
