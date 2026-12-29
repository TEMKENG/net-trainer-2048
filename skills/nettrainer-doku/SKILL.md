---
name: nettrainer-doku
description: Dokumentation unter docs/, agent.md oder CONTEXT.md pflegen und gegen Zensical (GitHub Pages) und ICM-Regeln prüfen.
---
# Dokumentation pflegen

1. `git status --short` prüfen; `docs/CONTEXT.md` und nur das betroffene Fachdokument unter `docs/` lesen (nie `docs/requirements.md` pauschal laden).
2. Regeln beachten:
   - Links in `docs/*.md` dürfen nur innerhalb von `docs/` auflösen.
   - Neue Seiten in `zensical.toml` unter `nav` eintragen (`CONTEXT.md` bleibt via `exclude_docs` ausgeschlossen).
   - Keine Sitzungsprotokolle oder vergänglichen Arbeitsbranch-Namen hinterlassen.
3. Bei Architektur-/Prozess-/Event-/DB-/MCP-Änderungen `docs/architecture.md` und `agent.md` synchronisieren.
4. Prüfen:
   - `python scripts/check_docs.py`
   - `python scripts/build_index.py --check`
   - `uv run zensical build --clean`
5. Commit mit Nutzer-Identität; Push/Deployment auf GitHub Pages (`main`/`develop`) nur auf ausdrücklichen Auftrag.
