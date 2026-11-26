# 2048 Net Trainer

A desktop application and Docker training service where a small, CPU-only PyTorch neural network learns to play 2048 by imitating a heuristic teacher, a human player, or an AI agent over the Model Context Protocol (MCP).

## What it does

1. **Live training**: Watch the 2048 board, neuron activations, decision path, teacher correction, best tile, and learning curve update live after every move.
2. **Hyperparameter experiments**: Run reproducible cross-product sweeps over optimizers, learning rates, batch sizes, layer layouts, epochs, heuristics, and look-ahead depths — then analyze results with main effects, parallel coordinates, learning curves, and exact Shapley contributions.
3. **AI agents via MCP**: Connect Claude Code, Claude Desktop, or Codex over stdio (`nettrainer-mcp`) or Streamable HTTP (`/mcp`) to play free games or teach the live neural network.

4. **Learning Lens**: See what the network has *really* learned. It shows regret against the teacher's own move values, near-tie-aware agreement, and an exam on held-out positions broken down by game phase. Details: [docs/learning-lens.md](docs/learning-lens.md).

![Live training with the 3D network view and the Learning Lens](docs/images/live-training-light.png)

| Dark theme (French) | Experiments |
|---|---|
| ![Live training, dark](docs/images/live-training-dark-fr.png) | ![Experiments](docs/images/experiments-light.png) |

## Quick start (under 5 minutes)

### Prerequisites

- Python 3.11–3.13
- [uv](https://docs.astral.sh/uv/)

### Install and launch the desktop app

```bash
uv sync --extra all --group dev
uv run nettrainer
```

Press **Start** (`Space`) in the *Live training* tab to begin training immediately with default settings.

### Try training from the command line

```bash
uv run nettrainer-cli --moves 500 --teacher corner --depth 2
```

### Run the Docker training service

```bash
docker compose -f docker/compose.yaml up --build
```

Then switch **Run mode** to *Service* (`http://127.0.0.1:8000`) in Settings.

### Connect an AI agent (MCP)

```bash
# Claude Code over stdio (no app window needed)
claude mcp add nettrainer -- nettrainer-mcp
```

See [docs/mcp.md](docs/mcp.md) for HTTP setup, bearer tokens, Claude Desktop, and Codex configuration.

## Development & checks

```bash
uv run ruff check src tests
uv run mypy src/nettrainer
uv run lint-imports
uv run pytest -m "not slow"
# UI responsiveness under load (5 ms timer, 60 s turbo + 8-run sweep):
NT_RESP_TURBO_S=60 uv run pytest tests/gui/test_responsiveness.py -s
```

## Documentation

- [Architecture](docs/architecture.md)
- [2048 Game Rules](docs/game-rules.md)
- [MCP Server Reference](docs/mcp.md)
- [User Guide](docs/how-to/user-guide.md)
- [Learning Lens](docs/learning-lens.md)
- [Performance measurements](docs/performance.md)
- [Innovation report (five-agent review, all ideas, backlog)](docs/innovation-report.md)
- [Requirements](docs/requirements.md)
