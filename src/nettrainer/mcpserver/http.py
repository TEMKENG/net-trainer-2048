"""Streamable HTTP transport for the MCP server with Origin and Bearer-token checks (9.9.1)."""

from __future__ import annotations

import hmac
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from nettrainer.mcpserver.server import NetTrainerMcpServer

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local_origin(origin: str | None) -> bool:
    """Return True if ``Origin`` header is absent or points to a loopback host (MCP-05)."""
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.hostname in _LOCAL_HOSTS


def verify_bearer_token(auth_header: str | None, expected_token: str) -> bool:
    """Verify ``Authorization: Bearer <token>`` using constant-time comparison (MCP-06)."""
    if not expected_token or not auth_header:
        return False
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        return False
    supplied = auth_header[len(prefix) :].strip()
    return hmac.compare_digest(supplied, expected_token)


def make_mcp_http_handler(
    mcp_server: NetTrainerMcpServer,
    token: str | Callable[[], str],
) -> Any:
    """Create a Starlette/FastAPI-compatible async endpoint handler for ``/mcp``."""

    async def mcp_endpoint(request: Request) -> Response:
        """Validate origin and bearer token, then dispatch JSON-RPC requests."""
        origin = request.headers.get("origin")
        if not is_local_origin(origin):
            return JSONResponse(
                {"error": "FORBIDDEN_ORIGIN", "detail": "Non-local Origin is not allowed."},
                status_code=403,
            )

        expected = token() if callable(token) else token
        auth = request.headers.get("authorization")
        if not verify_bearer_token(auth, expected):
            return JSONResponse(
                {"error": "UNAUTHORIZED", "detail": "Valid Bearer token required."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        if request.method == "DELETE":
            return Response(status_code=204)

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                },
                status_code=400,
            )

        if isinstance(body, list):
            responses = []
            for item in body:
                resp = mcp_server.handle_jsonrpc(item)
                if resp is not None:
                    responses.append(resp)
            if not responses:
                return Response(status_code=202)
            return JSONResponse(responses)

        resp = mcp_server.handle_jsonrpc(body)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(resp)

    return mcp_endpoint


def create_mcp_asgi_app(
    mcp_server: NetTrainerMcpServer,
    token: str | Callable[[], str],
) -> Starlette:
    """Create a standalone Starlette ASGI app serving ``/mcp`` for the local worker."""
    handler = make_mcp_http_handler(mcp_server, token)
    return Starlette(
        routes=[Route("/mcp", handler, methods=["POST", "DELETE"])],
    )


class EmbeddedMcpHttpServer:
    """Runs the local MCP Streamable HTTP endpoint on ``127.0.0.1`` in a daemon thread."""

    def __init__(self, mcp_server: NetTrainerMcpServer, port: int, token: str) -> None:
        """Store server instance, loopback port, and required bearer token."""
        self.mcp_server = mcp_server
        self.port = port
        self.token = token
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the uvicorn HTTP server on a background daemon thread."""
        app = create_mcp_asgi_app(self.mcp_server, self.token)
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run,
            name="mcp-http",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal uvicorn to exit and join the server thread briefly."""
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._server = None
        self._thread = None
