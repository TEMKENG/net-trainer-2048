"""Tests for FastAPI service REST, WebSocket stream, and /mcp security (sections 9.8, 16)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from nettrainer.service.app import create_app


def test_service_rest_ws_and_mcp(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path, mcp_token="secret-test-token")
    with TestClient(app) as client:
        # Health
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Create session & open WebSocket -> snapshot first (FR-WS-02)
        cr = client.post("/sessions", json={})
        assert cr.status_code == 201
        sid = cr.json()["session_id"]

        with client.websocket_connect(f"/sessions/{sid}/stream") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert snap["session_id"] == sid

        # Step and patch
        st = client.post(f"/sessions/{sid}/step", json={})
        assert st.status_code == 200
        pa = client.patch(f"/sessions/{sid}", json={"batch_size": 16})
        assert pa.status_code == 200

        # Records & games
        assert client.get("/records").status_code == 200
        assert client.get("/games").status_code == 200

        # MCP endpoint security: foreign Origin -> 403, missing token -> 401
        r_origin = client.post(
            "/mcp",
            headers={"Origin": "https://evil.example", "Authorization": "Bearer secret-test-token"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r_origin.status_code == 403

        r_unauth = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r_unauth.status_code == 401

        r_ok = client.post(
            "/mcp",
            headers={"Authorization": "Bearer secret-test-token"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r_ok.status_code == 200
        tools = [t["name"] for t in r_ok.json()["result"]["tools"]]
        assert tools[0] == "get_rules"
        assert len(tools) == 10
