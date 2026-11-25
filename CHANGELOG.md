# Changelog

All notable changes to **2048 Net Trainer** are documented in this file.
This project follows [Semantic Versioning](https://semver.org/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [0.1.0] - Unreleased

### Added
- 64-bit lookup-table 2048 game engine with single-board and NumPy batch APIs.
- Four teacher heuristics (*Hold the corner*, *Collect points*, *Make room*, *Random playouts*) with expectimax/greedy look-ahead (1–10).
- CPU-only PyTorch MLP with seeded He initialization, replay buffer, four optimizers, and decision-path tracing.
- Single-owner live session with human play, AI agent teaching, live records, best-tile tracking, and tile ladder.
- Cross-product hyperparameter sweep runner with cached datasets, exact Shapley contributions, main effects, and CSV/JSON export.
- Local multiprocessing worker and FastAPI REST + WebSocket service with multi-stage Docker image.
- MCP server over stdio (`nettrainer-mcp`) and Streamable HTTP (`/mcp`) with 10 tools, 3 resources, and 1 prompt.
- PySide6 desktop GUI with 3D network tower, classic 2D board, Light/Dark/System themes, German/English/French translations, guided tour, and built-in help.
- GitHub Actions CI/CD workflows, import-linter architecture contracts, and MkDocs Material documentation.
