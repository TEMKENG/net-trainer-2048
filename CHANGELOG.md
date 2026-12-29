# Changelog

All notable changes to **2048 Net Trainer** are documented in this file.
This project follows [Semantic Versioning](https://semver.org/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

## [0.2.0] - 2026-12-29

### Added
- **Desktop packaging & local Windows installer**: added `src/nettrainer/gui/resources.py` (`sys._MEIPASS`-aware assets), `packaging/make_icon.py`, size-optimized `packaging/nettrainer.spec` (`onedir`, duplicate DLL stripping → **538.6 MB**), `packaging/install_local.ps1`, and `packaging/installer.iss`.
- **Agent restructuring report**: documented before/after module sizes, ~token estimates, 4 parallel-agent scenarios, and startup latency measurements in `docs/agent-restructuring-report.md`.
- **Torch-free fast boot modules**: extracted `src/nettrainer/core/fast_model.py` (`FastBootModel`, `PredictionResult`, `compute_decision_path`) and `src/nettrainer/core/buffer.py` (`ReplayBuffer`) so the worker starts immediately while PyTorch warms up in the background.
- **Standalone app packaging requirements**: documented PyInstaller `onedir` + installer targets, frozen worker support, size/startup budgets, and acceptance criteria in `docs/packaging-requirements.md`.
- **Feature detail docs**: added `docs/features/` pages (`index.md`, `live-training.md`, `learning-lens.md`, `experiments.md`, `human-and-mcp-play.md`) and embedded live screenshots in `docs/index.md` and `docs/how-to/user-guide.md`.
- **`python -m nettrainer` support**: added `src/nettrainer/__main__.py` and lightweight `src/nettrainer/_bootstrap.py` for spawned worker processes.
- **GitHub Pages documentation**: automated Zensical build & deploy workflow (`.github/workflows/pages.yaml`) on `main` and `develop`.
- **Agent-optimized repository tooling**: generated symbol index (`src/INDEX.md` via `scripts/build_index.py`), targeted test selector (`scripts/affected_tests.py`), area `CONTEXT.md` contracts, `.gitattributes`, `.githooks/pre-commit`, and agent-independent repository skills under `skills/`.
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
- **Zensical migration**: replaced `mkdocs.yml` with `zensical.toml`, removed unused `mkdocstrings`, added `zensical` to dev dependencies, and updated `.github/workflows/release.yaml`, `CONTRIBUTING.md`, `agent.md`, `docs/CONTEXT.md`, and `skills/nettrainer-doku/SKILL.md`.
- **Instant startup & playability**: `LiveSession(defer_torch=True)` boots with `FastBootModel` (NumPy) and warms up PyTorch + `torch.optim.Adam` in a background daemon thread (`ReadyEvent` ~1.46 s, first heuristic move ~1.57 s); `SweepRunner` and `Lens` lazy-import PyTorch. Added an application-level `eventFilter` in `MainWindow` and `teacher_combo.clearFocus()` so Arrow/WASD keys work reliably in Human Play mode.
- **Parallel-agent module decomposition**: split `core/storage.py` → `core/storage/{schema,games,sweeps}.py`, `core/lens.py` → `core/lens/{regret,exam,controller}.py`, `gui/views/experiments.py` → `gui/views/experiments/{controls,results,view}.py`, `gui/widgets/common.py` → `gui/widgets/common/{icons,charts}.py`, and `mcpserver/server.py` → `mcpserver/{server,_game_tools,_teaching_tools}.py`. Added `~tok` estimates to `src/INDEX.md` and updated `scripts/affected_tests.py`, `agent.md`, and `import-linter` contracts.
- **Release packaging workflow**: switched `.github/workflows/release.yaml` from `--onefile` to `packaging/nettrainer.spec` (`onedir`).
- Migrated documentation builds from MkDocs Material to **Zensical** (`zensical build --clean`) and upgraded dependencies (`fastapi 0.169.0`, `hypothesis 6.179.0`, `pyopengl 4.0.0`, `ruff 0.17.8`, `uvicorn 0.58.0`, and Pages GitHub Actions).
- Compressed documentation screenshots (`docs/images/*.png`: 1.31 MB → 0.38 MB, −71.3 %).
- Added concise docstrings across `src/nettrainer/` modules.
- Reduced cold startup time until `ReadyEvent` from >40 s timeout to ~20.3 s by moving the worker spawn bootstrap out of `nettrainer.gui` (`_bootstrap.py`), lazy-importing MCP server modules, and lazily creating the PyTorch optimizer (`torch.optim`) on first training access; status bar now shows `Starting…` until the worker is ready.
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
