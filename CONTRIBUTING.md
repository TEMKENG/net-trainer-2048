# Contributing to 2048 Net Trainer

## Problem

You want to add a feature, fix a bug, or improve documentation without breaking module boundaries, translations, or reproducibility.

## Setup

```bash
uv sync --extra all --extra docs --group dev
```

## Run all checks before opening a pull request

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src/nettrainer
uv run lint-imports
uv run pytest
uv run zensical build --clean
```

## Commit and branch rules

- Develop on feature branches branched from `develop`.
- Use **Conventional Commits** (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).
- Follow **Semantic Versioning** for release tags (`vMAJOR.MINOR.PATCH`).
- If you change a process, module boundary, message, database table, or MCP tool, update `docs/architecture.md` in the same pull request.
