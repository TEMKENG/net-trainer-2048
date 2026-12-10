# 2048 Net Trainer — Landkarte & Aufgaben-Router (L1)

## Produkt und Stack
Desktop-App, Worker, FastAPI-Service und MCP-Server, in denen ein PyTorch-MLP 2048 durch Imitation (Heuristik, Mensch, KI-Agent) lernt.
Stack: Python 3.11–3.13 (`.python-version` 3.12), `uv`, CPU-PyTorch, PySide6/PyQtGraph, FastAPI, Pydantic, SQLite, MkDocs Material.
Vier-Prozess-Grenzen (`uv run lint-imports`): **GUI** (`gui/`, kein Torch) · **Worker** (`worker/main.py`, `LiveSession` + CPU-Torch) · **Service** (`service/`, FastAPI/WS/HTTP-MCP) · **MCP stdio** (`mcpserver/stdio.py`, kein Torch).

## Aufgaben-Router

| Aufgabe | Lesen (nur das) | Prüfen |
|---|---|---|
| 2048-Engine, Teacher, MLP & Training | [docs/game-rules.md](docs/game-rules.md), `src/nettrainer/core/{engine,teacher,model,training}.py` | `uv run pytest -q -x -p no:pytest-qt tests/core` |
| LiveSession, Events, Coalescing & Pacing | [docs/adr/0002-event-flow.md](docs/adr/0002-event-flow.md), `src/nettrainer/core/session/*.py`, `core/messages.py`, `worker/main.py`, `service/stream.py`, `gui/backend.py` | `uv run pytest -q -x -p no:pytest-qt tests/test_event_flow.py tests/test_contracts.py` |
| Learning Lens (Regret & Exam) | [docs/learning-lens.md](docs/learning-lens.md), `src/nettrainer/core/lens.py`, `gui/widgets/lens_panel.py` | `uv run pytest -q -x -p no:pytest-qt tests/core/test_lens.py` |
| SQLite, Sweeps & Analyse | [docs/architecture.md](docs/architecture.md), `src/nettrainer/core/{storage,experiments,analysis,games}.py` | `uv run pytest -q -x -p no:pytest-qt tests/core/test_storage_experiments_analysis.py` |
| PySide6-GUI, 3D-Netz, Theme & i18n | [docs/architecture.md](docs/architecture.md), `src/nettrainer/gui/theme.py`, betroffene Datei in `gui/{views,widgets,i18n}/` | `QT_QPA_PLATFORM=offscreen uv run pytest -q -x tests/gui -m "not slow"` |
| FastAPI-Service & MCP (stdio/HTTP) | [docs/mcp.md](docs/mcp.md), `src/nettrainer/service/*.py`, `src/nettrainer/mcpserver/*.py` | `uv run pytest -q -x -p no:pytest-qt tests/service tests/mcpserver` |
| MkDocs & GitHub Pages | [docs/CONTEXT.md](docs/CONTEXT.md), `mkdocs.yml`, `.github/workflows/pages.yaml` | `python scripts/check_docs.py` & `uv run mkdocs build --strict` |
| Repo-Skripte, Hooks & CI | [scripts/CONTEXT.md](scripts/CONTEXT.md), `.github/workflows/ci.yaml` | `python scripts/build_index.py --check` & `python scripts/affected_tests.py` |

## Datei-Landkarte

| Pfad | Zuständigkeit |
|---|---|
| `src/nettrainer/core/` | Engine (nur NumPy/Stdlib), Teacher, PyTorch-MLP, Training, Learning Lens (`lens.py`), SQLite (`storage.py`), Games, Sweeps, Analyse, `messages.py`, `config.py` |
| `src/nettrainer/core/session/` | Aufgeteiltes `LiveSession`-Paket: `live.py` (Loop/Steps), `records.py` (Sequenz/Pacing/Snapshot), `teaching.py` (Agent-Teaching), `cli.py`, `__init__.py` |
| `src/nettrainer/worker/` | Subprozess-Worker hinter `LocalBackend` (`main.py`), `LiveSession` + optionales HTTP-MCP (`127.0.0.1:8765/mcp`) |
| `src/nettrainer/service/` | FastAPI-App (`app.py`), REST-Routen ohne `/api` (`routes.py`), WebSocket-`StreamHub` (`stream.py`) |
| `src/nettrainer/mcpserver/` | MCP-Logik (`server.py`), Tool-/Resource-/Prompt-Schemas (`schemas.py`), HTTP (`http.py`) und stdio (`stdio.py`) |
| `src/nettrainer/gui/` | PySide6-App (`main.py`), Tokens (`theme.py`), `backend.py`, Views (`views/live.py`, `views/_live_panels.py`, `experiments.py`, `analysis.py`, `play.py`), Widgets (`widgets/net3d.py`, `widgets/_net3d_math.py`, `common.py`, `curve.py`, `lens_panel.py`, `records.py`, `board2d.py`, `parallel.py`), `i18n/{en,de,fr}.ts`, In-App-Hilfe (`help/*.md`) |
| `src/INDEX.md` | **Generierter** Symbolindex (nie bearbeiten → `python scripts/build_index.py`) |
| `tests/` | Isolierte Tests (`NETTRAINER_DATA_DIR`, `NETTRAINER_SETTINGS_FILE` über `conftest.py`), gezielt via `scripts/affected_tests.py` |
| `docs/` | Menschendoku (MkDocs Material + GitHub Pages); `docs/requirements.md` (~114 KB) nur bei ausdrücklichem Auftrag lesen |
| `scripts/` | `build_index.py`, `affected_tests.py`, `check_docs.py` |
| `.github/workflows/` | `ci.yaml` (Lint/Mypy/Import-Linter/Index/Docs/Tests/Docker), `pages.yaml` (GitHub Pages), `release.yaml` (Tag `v*`) |

## Prüfbefehle

```sh
python scripts/build_index.py --check
python scripts/check_docs.py
uv run ruff format --check src tests && uv run ruff check src tests
uv run mypy src/nettrainer
uv run lint-imports
python scripts/affected_tests.py   # gibt kurzen pytest -q -x Befehl aus
uv run mkdocs build --strict
```

## Arbeitsweise mit wenig Kontext
- Vor dem Öffnen großer Dateien zuerst [src/INDEX.md](src/INDEX.md) oder `grep -n` nutzen und nur den benötigten Zeilenbereich lesen.
- `uv.lock`, `src/INDEX.md`, `site/` und Screenshots nie manuell lesen oder editieren.
- Git-Hooks einmalig aktivieren: `git config core.hooksPath .githooks`.
- Bei Änderungen an `src/nettrainer/` im selben Commit `python scripts/build_index.py` ausführen; bei Strukturänderungen `agent.md` mitpflegen.
