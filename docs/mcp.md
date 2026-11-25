# MCP Server for AI Agents

AI agents cannot click Qt buttons. **2048 Net Trainer** exposes a Model Context Protocol (MCP) server over stdio (`nettrainer-mcp`) and Streamable HTTP (`/mcp`) so agents such as Claude Code, Claude Desktop, and Codex can play 2048 or teach the live neural network.

## Connecting clients

### Claude Code (stdio)

```bash
claude mcp add nettrainer -- nettrainer-mcp
```

### Claude Code (HTTP against running app)

```bash
claude mcp add --transport http nettrainer http://127.0.0.1:8765/mcp \
  --header "Authorization: Bearer $NETTRAINER_MCP_TOKEN"
```

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "nettrainer": {
      "command": "nettrainer-mcp"
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.nettrainer]
command = "nettrainer-mcp"
```

## Security (HTTP transport)

- Listens on `127.0.0.1` only.
- Rejects non-local `Origin` headers with `403 Forbidden`.
- Requires `Authorization: Bearer <token>`; missing or invalid tokens return `401 Unauthorized`.

## Tool reference (order fixed by MCP-08)

| # | Tool | Read-only | Purpose |
|---|---|---|---|
| 1 | `get_rules` | Yes | Returns the normative 2048 rules, coordinates, and examples. |
| 2 | `start_game` | No | Starts a free or teaching game and returns `game_id` and state. |
| 3 | `get_state` | Yes | Returns the current board, score, best tile, and valid moves. |
| 4 | `preview_moves` | Yes | Previews each direction before spawning a new tile. |
| 5 | `make_move` | No | Plays one move with an optional 280-character note. |
| 6 | `make_moves` | No | Plays 1 to 50 moves in order until invalid move or game end. |
| 7 | `get_hint` | No | Asks the heuristic teacher for a move; marks the game `assisted`. |
| 8 | `end_game` | No | Abandons an active game idempotently. |
| 9 | `list_games` | Yes | Lists stored games newest first with optional filters. |
| 10 | `get_records` | Yes | Returns best score, best tile, longest game, and tile ladder. |

## Resources and prompt

- `nettrainer://rules`
- `nettrainer://games/{game_id}`
- `nettrainer://records`
- Prompt: `play_2048(win_target=2048, teach=false)`
