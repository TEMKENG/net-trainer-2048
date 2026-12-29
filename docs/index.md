# 2048 Net Trainer

Watching a neural network learn from numbers in a terminal hides how it makes decisions. **2048 Net Trainer** puts the 2048 board, the neural network, its decision path, and the teacher's correction in one live desktop view.

## Start in three commands

```bash
uv sync --extra all --group dev
uv run nettrainer
```

To try training from the command line without opening a window:

```bash
uv run nettrainer-cli --moves 500 --teacher corner --depth 2
```

![Live training in dark mode showing the 3D network tower, decision path, and Learning Lens](images/live-training-dark.png)

## Where to go next

- [Features in Detail](features/index.md) — visual walkthroughs with live screenshots.
- [Architecture](architecture.md) — processes, module boundaries, state ownership, runtime flows, and decisions.
- [2048 Game Rules](game-rules.md) — normative board coordinates, merge rules, and examples.
- [MCP Server](mcp.md) — connect Claude Code, Claude Desktop, or Codex to play or teach.
- [User Guide](how-to/user-guide.md) — every control, chart, and shortcut in the app.
- [Packaging Requirements](packaging-requirements.md) — building standalone desktop apps for Windows, macOS, and Linux.
- [Decisions (ADRs)](adr/0001-decisions.md) — why each architectural choice was made.
