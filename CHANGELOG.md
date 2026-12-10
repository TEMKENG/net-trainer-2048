# Changelog

All notable changes to **2048 Net Trainer** are documented in this file.
This project follows [Semantic Versioning](https://semver.org/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

### Added
- **GitHub Pages documentation**: automated MkDocs build & deploy workflow (`.github/workflows/pages.yaml`) on `main` and `develop`.
- **Agent-optimized repository tooling**: generated symbol index (`src/INDEX.md` via `scripts/build_index.py`), targeted test selector (`scripts/affected_tests.py`), area `CONTEXT.md` contracts, `.gitattributes`, `.githooks/pre-commit`, and repository skills under `.claude/skills/`.
- **Learning Lens**: regret-aware evaluation of what the network really learned. It shows per-move regret against the teacher's own move values and near-tie-aware agreement. A held-out exam of 160 positions is cached, free of leakage under board symmetries, and has no side effects on training. The panel shows exam accuracy, regret, blunders and flips, skills by game phase, and an exam curve in the progress chart. See `docs/learning-lens.md`.
- New design system ("instrument panel"): neutral surfaces, semantic colours only for meaning, colours only from tokens, styled controls, light and dark palettes with contrast tests, and painted icons, legend, probability bars and tile badges.
- Live tab redesign: KPI strip, docked control bar, 3D/2D segmented toggle, decision-first right column, expanded learning curve.
- 3D view:
  - perspective board with readable tiles;
  - activations encoded by node size;
  - glowing decision path and dashed teacher path;
  - hit/miss badges and struck-out illegal moves;
  - layer labels anchored on a rail;
  - the staged firing sequence (FR-VIS-10) now runs on the board the network actually saw.
- Experiments: effect and Shapley bar charts, readable parallel coordinates (constant axes dropped, neutral selected run), a tidy run table, and run details as key/value chips.
- `val_acc_legal` metric for sweep runs; `NETTRAINER_SETTINGS_FILE` for hermetic UI settings.
- Benchmarks (`benchmarks/`), the responsiveness test (`tests/gui/test_responsiveness.py`), event contract tests and design-system tests.
- Docs: Learning Lens, Performance, Innovation report, ADR 0002 (event flow).

### Changed
- Decomposed oversized source modules (`core/session/`, `gui/views/_live_panels.py`, `mcpserver/schemas.py`, `gui/widgets/_net3d_math.py`) into focused `<= 30 KB` modules without changing behavior.
- **Performance** (see `docs/performance.md`):
  - UI timer lateness during turbo training: mean 204–418 ms (max 1.0 s) → 3.5–12.7 ms (max 40–48 ms).
  - Pipe drain: up to 1 s → 0.5 ms, with time-budgeted, coalesced dispatch.
  - Record events: 44–124/s → 3–8/s.
  - Live training at depth 3 is 2× faster, from a teacher transposition memo (identical values) and at most 2 PyTorch intra-op threads.
  - Records come from one cached query.
  - 3D paint is 3× cheaper.
  - The window appears in 2.6 s instead of 3.1–3.5 s.
- Move events are paced at 30/s at every speed, and the final move of a game is always sent. Score, length and agreement records are paced at 2/s with a guaranteed final value (ADR 0002).
- The sweep validation split is grouped by game, so near-identical positions no longer leak between training and validation.
- The replay buffer trains only once it holds a full batch (FR-LIV-05).

### Fixed
- The desktop teacher selector had no effect: it sent `teacher_kind`, but the session read only `teacher`.
- Service mode never enabled Start/Step (no `ready` event). The first snapshot now enables them.
- The status bar claimed "Connected" after a language change while the backend was down.
- Event `seq` numbers are now strictly increasing; there were three independent counters before.
- `StreamHub` could drop critical events for slow clients (FR-WS-04).
- `mcp_status` now updates when agents connect or disconnect.
- Experiment toggle buttons appeared in scrambled order.
- Many UI strings were untranslated.
- A GUI test read the developer's real settings.
- Replay-buffer dedup bookkeeping broke when a duplicated board was evicted.
- The agreement window now resets when the teacher changes.

### Known limitations
- Theme switch takes 450–750 ms (target 300 ms).
- Startup takes 2.6 s (target 2 s).
- 3D paint takes about 13 ms while training.
- The 60 s responsiveness test still shows rare single ticks above 50 ms.
- See `docs/performance.md` and `docs/learning-lens.md`.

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
