# Human Play & MCP Agent Teaching

Let the network learn not only from built-in heuristics, but also from your own moves or external AI agents via MCP.

## Features
- **Human play (*I play*):** Play 2048 directly with arrow keys, `W/A/S/D`, or on-screen direction buttons while the network watches and learns asynchronously.
- **AI agent teaching (MCP):** Connect external agents over stdio (`nettrainer-mcp`) or Streamable HTTP (`/mcp`) with 10 tools, 3 resources, and a teaching prompt.
- **Safe local isolation:** MCP processes never import PyTorch, and **AI agents** status is visible in the bottom status bar.
- **Clean 2D board option:** Switch to **2D board** for classic tile visibility while playing manually.

## How to use
1. In **Live training**, select **I play** under **Teacher** to play manually with Arrow keys or `W/A/S/D`.
2. To let external AI agents connect, open **Settings** (`Ctrl+,`), enable the local MCP server, and point your client to `http://127.0.0.1:8765/mcp` (or configure `nettrainer-mcp`).
3. Watch the status bar switch from **AI agents: off** to **AI agents: ready** (or **AI agents: N playing**).

![French localization showing Live training in dark mode](../images/live-training-dark-fr.png)
