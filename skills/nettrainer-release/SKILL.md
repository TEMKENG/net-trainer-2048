---
name: nettrainer-release
description: Merge, Konfliktlösung, Vollprüfung und Release-Vorbereitung für net-trainer-2048.
---
# Release & Abschluss

1. `git status --short` und `git fetch --prune` prüfen; Merge-Konflikte mit dem Zielzweig (`develop` / `main`) auflösen. Bei Konflikten in `src/INDEX.md`: Quellmodule lösen, dann `python scripts/build_index.py` neu ausführen. Bei `uv.lock`: `uv lock --check`.
2. Vollprüfung ausführen:
   - `python scripts/build_index.py --check`
   - `python scripts/check_docs.py`
   - `uv run ruff format --check src tests` & `uv run ruff check src tests`
   - `uv run mypy src/nettrainer`
   - `uv run lint-imports`
   - `uv run python -c "from nettrainer.gui.i18n import check_missing_translations; m = check_missing_translations(); assert not m, m"`
   - `uv run pytest -p no:pytest-qt tests/core tests/service tests/mcpserver tests/test_contracts.py tests/test_event_flow.py`
   - `QT_QPA_PLATFORM=offscreen uv run pytest tests/gui -m "not slow"`
   - `uv run zensical build --clean`
3. `CHANGELOG.md` (nur Kopf lesen) prüfen und ggf. aktualisieren.
4. Push, Merge, Tagging (`v*` startet `.github/workflows/release.yaml`) und Branch-Löschung **nur** nach ausdrücklichem Auftrag, mit Nutzer-Git-Identität ohne KI-Namen.
