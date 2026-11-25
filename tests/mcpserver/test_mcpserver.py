"""Tests for MCP server tools, order, error codes, resources, prompt, teaching, HTTP, and stdio."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

from nettrainer.core.config import SessionConfig
from nettrainer.core.games import GameManager
from nettrainer.core.session import LiveSession
from nettrainer.core.storage import Storage
from nettrainer.mcpserver.http import create_mcp_asgi_app
from nettrainer.mcpserver.server import NetTrainerMcpServer

EXPECTED_TOOL_ORDER = [
    "get_rules",
    "start_game",
    "get_state",
    "preview_moves",
    "make_move",
    "make_moves",
    "get_hint",
    "end_game",
    "list_games",
    "get_records",
]


def test_mcp_tool_order_resources_prompt_and_revisions(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    srv = NetTrainerMcpServer(storage)

    # 2025-11-25 handshake
    init_resp = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "clientInfo": {"name": "Claude Code"}},
        }
    )
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-11-25"
    assert "get_rules" in init_resp["result"]["instructions"]

    # Exact tool order (MCP-08)
    list_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = [t["name"] for t in list_resp["result"]["tools"]]
    assert names == EXPECTED_TOOL_ORDER

    # Resources and prompt
    rules_res = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "nettrainer://rules"},
        }
    )
    assert rules_res is not None
    assert "2048" in rules_res["result"]["contents"][0]["text"]

    prompt_res = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "prompts/get",
            "params": {"name": "play_2048", "arguments": {"win_target": 2048}},
        }
    )
    assert prompt_res is not None
    assert "2048" in prompt_res["result"]["messages"][0]["content"]["text"]
    storage.close()


def test_mcp_all_eight_error_codes(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    srv = NetTrainerMcpServer(storage, hints_allowed=True, max_open_games=16)

    # 1. UNKNOWN_GAME
    r = srv.call_tool("get_state", {"game_id": "g_doesnotexist"})
    assert r["isError"] and r["structuredContent"]["error_code"] == "UNKNOWN_GAME"

    # 2. BAD_ARGUMENT
    r = srv.call_tool("start_game", {"win_target": 999})
    assert r["isError"] and r["structuredContent"]["error_code"] == "BAD_ARGUMENT"

    # 3. TEACHING_OFF (no teaching bridge)
    r = srv.call_tool("start_game", {"teach_network": True})
    assert r["isError"] and r["structuredContent"]["error_code"] == "TEACHING_OFF"

    # 4. HINTS_OFF
    srv.hints_allowed = False
    g = srv.call_tool("start_game", {"seed": 1})["structuredContent"]
    r = srv.call_tool("get_hint", {"game_id": g["game_id"]})
    assert r["isError"] and r["structuredContent"]["error_code"] == "HINTS_OFF"
    srv.hints_allowed = True

    # 5. INVALID_MOVE (push left until left is no longer valid)
    gid = g["game_id"]
    for _ in range(10):
        res = srv.call_tool("make_move", {"game_id": gid, "direction": "left"})
        if res["isError"]:
            assert res["structuredContent"]["error_code"] == "INVALID_MOVE"
            break

    # 6. GAME_OVER
    srv.call_tool("end_game", {"game_id": gid})
    r = srv.call_tool("make_move", {"game_id": gid, "direction": "up"})
    assert r["isError"] and r["structuredContent"]["error_code"] == "GAME_OVER"

    # 7. TOO_MANY_GAMES
    open_ids = []
    for i in range(16):
        res = srv.call_tool("start_game", {"seed": i + 10})
        assert not res["isError"]
        open_ids.append(res["structuredContent"]["game_id"])
    r = srv.call_tool("start_game", {"seed": 999})
    assert r["isError"] and r["structuredContent"]["error_code"] == "TOO_MANY_GAMES"
    for oid in open_ids:
        srv.call_tool("end_game", {"game_id": oid})

    # 8. TEACHING_BUSY
    events: list[dict[str, Any]] = []
    cfg = SessionConfig()
    cfg.teacher.kind = "agent"
    session = LiveSession(cfg, storage, GameManager(storage), events.append)
    try:
        srv.teaching_bridge = session
        t1 = srv.call_tool("start_game", {"teach_network": True, "agent_label": "Claude"})
        assert not t1["isError"]
        t2 = srv.call_tool("start_game", {"teach_network": True, "agent_label": "Codex"})
        assert t2["isError"] and t2["structuredContent"]["error_code"] == "TEACHING_BUSY"

        # Play a teaching move and verify network guess is returned
        tgid = t1["structuredContent"]["game_id"]
        valid_dir = t1["structuredContent"]["valid_moves"][0]
        mv = srv.call_tool("make_move", {"game_id": tgid, "direction": valid_dir, "note": "corner"})
        assert not mv["isError"]
        assert "network" in mv["structuredContent"]
    finally:
        session.stop()
        storage.close()


def test_mcp_http_security_and_stdio_clean_stdout(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    srv = NetTrainerMcpServer(storage)
    app = create_mcp_asgi_app(srv, token="tok123")
    client = TestClient(app)

    assert (
        client.post(
            "/mcp",
            headers={"Origin": "https://bad.site", "Authorization": "Bearer tok123"},
            json={},
        ).status_code
        == 403
    )
    assert client.post("/mcp", json={}).status_code == 401
    ok = client.post(
        "/mcp",
        headers={"Authorization": "Bearer tok123"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "get_rules", "arguments": {}},
        },
    )
    assert ok.status_code == 200
    assert not ok.json()["result"]["isError"]
    storage.close()

    # Stdio process writes ONLY valid JSON-RPC to stdout (NFR-MCP-05)
    proc = subprocess.run(
        [sys.executable, "-m", "nettrainer.mcpserver.stdio"],
        input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
        capture_output=True,
        text=True,
        timeout=10,
        env={"NETTRAINER_DATA_DIR": str(tmp_path)},
    )
    assert proc.returncode == 0
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert [t["name"] for t in parsed["result"]["tools"]] == EXPECTED_TOOL_ORDER
