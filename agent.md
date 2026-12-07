# 2048 Net Trainer — Aufgaben- und Wirkungs-Landkarte (L1)

Stand: 2026-12-07 · Regeln: [AGENTS.md](AGENTS.md) & [CONTRIBUTING.md](CONTRIBUTING.md) · Doku-Kontrakt: [CONTEXT.md](CONTEXT.md).
Desktop-Anwendung & Service (Python 3.11–3.13, `.python-version` 3.12, `uv`, CPU-PyTorch, PySide6, FastAPI, MCP). Nur die passende Zeile und direkte Zielquellen öffnen (`src/` = `src/nettrainer/`). Keine Arbeitsbranch-Namen in Dokumenten hinterlassen.

## Aufgaben-Routing und Wirkungskette (Hits)

| Aufgabe | Kontrakt / Doku (L2/L3) | Primäre Quellen (`src/nettrainer/`) | Mitbeachten (Hits) & Prüfung |
|---|---|---|---|
| 2048-Engine, Teacher, MLP & Imitation-Training | [docs/game-rules.md](docs/game-rules.md), [docs/architecture.md](docs/architecture.md) | `core/engine.py`, `core/teacher.py`, `core/model.py`, `core/training.py` | `engine.py` nutzt **nur NumPy/Stdlib** (Exponenten 0..15, `up=0, down=1, left=2, right=3`). `docs/game-rules.md` wird live über MCP `get_rules` ausgeliefert. Test: `uv run pytest -p no:pytestqt tests/core` |
| LiveSession, Event-Transport, Coalescing & Pacing | [docs/adr/0002-event-flow.md](docs/adr/0002-event-flow.md), [docs/architecture.md](docs/architecture.md) | `core/session.py`, `core/messages.py`, `worker/main.py`, `service/stream.py`, `gui/backend.py` | Ein `EventSequencer` je Transport (`seq` streng monoton); `coalesce_events` verwirft nie kritische Events oder Mensch-/Agent-Züge; Move-Pacing ≤ 30/s (letzter Zug & Bestkachel immer senden). Test: `uv run pytest -p no:pytestqt tests/test_event_flow.py tests/test_contracts.py` |
| Learning Lens (Regret & Held-out Exam) | [docs/learning-lens.md](docs/learning-lens.md) | `core/lens.py`, `core/session.py`, `core/messages.py`, `gui/widgets/lens_panel.py` | Reine Messung (`torch.no_grad`, bitidentische Trainingsgewichte), Messung **vor** Trainings-Step, 8-Symmetrien-Leakage-Filter gegen Replay-Buffer; bei Exam-/Labeländerung `EXAM_VERSION` erhöhen; GUI/MCP dürfen `core.lens` nicht importieren |
| SQLite-Persistenz, Sweeps & Analyse | [docs/architecture.md](docs/architecture.md) | `core/storage.py`, `core/experiments.py`, `core/analysis.py`, `core/games.py` | **Nur `core/storage.py`** darf `sqlite3` importieren (WAL + 5 s Busy-Timeout, `PRAGMA data_version`-Invalidierung); Tests immer mit isoliertem `NETTRAINER_DATA_DIR` |
| PySide6-GUI, 3D-Netz, Theme & i18n | [docs/architecture.md](docs/architecture.md) | `gui/main.py`, `gui/theme.py`, `gui/views/`, `gui/widgets/`, `gui/i18n/`, `gui/help/` | **Kein PyTorch/Core-Interna im GUI-Prozess** (`lint-imports`); alle Farben/Radien aus `gui/theme.py` (Blau=Netz, Orange=Pfad, Grün=Teacher, Rot=Korrektur + Nicht-Farb-Signal); jeder `tr_text`-Key braucht DE & FR; `gui/help/*.md` sind In-App-Hilfetexte. Test: `uv run pytest tests/gui -m "not slow"` |
| FastAPI-Service & MCP-Adapter (stdio / HTTP) | [docs/mcp.md](docs/mcp.md), [docs/architecture.md](docs/architecture.md) | `service/{app,routes,stream}.py`, `mcpserver/{server,http,stdio}.py` | REST ohne `/api`-Präfix; HTTP-`/mcp` nur `127.0.0.1` mit Origin- (`403`) und Bearer-Token-Prüfung (`401`); `nettrainer-mcp` (stdio) ohne Torch und ohne `stdout`-Logs; Tool-Reihenfolge 1–10 fix (MCP-08). Test: `uv run pytest -p no:pytestqt tests/service tests/mcpserver` |
| MkDocs-Dokumentation | [CONTEXT.md](CONTEXT.md), `mkdocs.yml` | `docs/` | Links innerhalb `docs/` müssen für `uv run mkdocs build --strict` innerhalb von `docs/` auflösen |

## Vier-Prozess-Grenzen (`pyproject.toml` → `lint-imports`)

1. **GUI (`nettrainer`):** PySide6 + `QSettings` (`NETTRAINER_SETTINGS_FILE`); importiert nur `core.config` / `core.messages`, niemals `torch`.
2. **Worker (`nettrainer.worker.main`):** Multiprocessing-Pipe hinter `LocalBackend`; besitzt `LiveSession`, CPU-PyTorch (`INTRA_OP_THREAD_CAP = 2`), Sweeps und optionales HTTP-MCP (`127.0.0.1:8765/mcp`).
3. **Service (`nettrainer-service`):** Optionaler FastAPI-/WebSocket-/HTTP-MCP-Prozess (`127.0.0.1:8000`, Docker mit `/data`).
4. **MCP stdio (`nettrainer-mcp`):** Freie Spiele über `GameManager` auf gemeinsamer SQLite-DB, ohne PyTorch/Training (Teaching läuft über HTTP-MCP + `TeachingBridge`).

## Schnellprüfung

```sh
uv run ruff format --check src tests && uv run ruff check src tests
uv run mypy src/nettrainer
uv run lint-imports
uv run pytest -p no:pytestqt tests/core tests/service tests/mcpserver tests/test_contracts.py tests/test_event_flow.py
uv run mkdocs build --strict
python scripts/check_docs.py
```
