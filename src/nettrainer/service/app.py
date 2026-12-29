"""FastAPI application factory for the 2048 Net Trainer service (sections 9.8, 13)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI

from nettrainer import __version__
from nettrainer.core.config import McpConfig, resolve_data_dir
from nettrainer.core.storage import Storage
from nettrainer.mcpserver.http import make_mcp_http_handler
from nettrainer.mcpserver.server import NetTrainerMcpServer
from nettrainer.service.routes import router
from nettrainer.service.stream import EventHub


def create_app(
    *,
    data_dir: str | Path | None = None,
    mcp_token: str | None = None,
    mcp_hints: bool | None = None,
) -> FastAPI:
    """Build the FastAPI service app with REST, WebSocket, and optional ``/mcp`` endpoint.

    Per DOC-09, ``/mcp`` is opened only when ``mcp_token`` or ``NETTRAINER_MCP_TOKEN`` is set.
    """
    resolved_dir = Path(data_dir) if data_dir is not None else resolve_data_dir()
    token = mcp_token if mcp_token is not None else os.environ.get("NETTRAINER_MCP_TOKEN", "")
    env_cfg = McpConfig.from_env()
    hints = mcp_hints if mcp_hints is not None else env_cfg.hints

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Stop active sessions, cancel sweeps, and close storage on app shutdown."""
        yield
        for sess in list(app.state.sessions.values()):
            sess.stop()
        for runner in list(app.state.sweeps.values()):
            runner.cancel()
        app.state.storage.close()

    app = FastAPI(
        title="2048 Net Trainer Service",
        version=__version__,
        lifespan=lifespan,
    )
    storage = Storage(resolved_dir)
    app.state.storage = storage
    app.state.hub = EventHub()
    app.state.sessions = {}
    app.state.sweeps = {}
    app.state.active_session = None
    app.state.mcp_server = None

    app.include_router(router)

    if token:
        mcp_server = NetTrainerMcpServer(
            storage,
            teaching_bridge=None,
            hints_allowed=hints,
            max_open_games=env_cfg.max_open_games,
        )
        app.state.mcp_server = mcp_server
        handler: Any = make_mcp_http_handler(mcp_server, token)
        app.add_api_route("/mcp", handler, methods=["POST", "DELETE"])

    return app


app = create_app()


def main() -> None:
    """Run the FastAPI service bound to ``127.0.0.1:8000`` by default (NFR-08)."""
    host = os.environ.get("NETTRAINER_HOST", "127.0.0.1")
    port = int(os.environ.get("NETTRAINER_PORT", "8000"))
    uvicorn.run("nettrainer.service.app:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
