---
name: nettrainer-aenderung
description: Eine Code-, UI- oder Bugfix-Änderung in net-trainer-2048 mit minimalem Kontext umsetzen, prüfen und committen.
---
# Änderung umsetzen

1. `git status --short`; bei Bedarf Arbeitszweig aus `develop` anlegen.
2. `agent.md` lesen, passende Router-Zeile wählen.
3. Zielsymbol über `grep -n "<Symbol>" src/INDEX.md src/nettrainer/` finden; nur ~80–150 Zeilen um den Treffer lesen.
4. Änderung umsetzen (Importgrenzen wahren, Zielgröße je Datei <= 30 KB); bei Python-Änderungen `python scripts/build_index.py` ausführen.
5. Prüfen: `uv run ruff check src tests`, `uv run mypy src/nettrainer`, `uv run lint-imports`, und den Befehl aus `python scripts/affected_tests.py` (`-q -x`; bei Fehlern kurz halten).
6. `CHANGELOG.md` (nur Kopf lesen): knapper Eintrag unter `## [Unreleased]`.
7. `agent.md` nur bei Struktur-, Vertrags- oder Prüfbefehl-Änderung nachführen.
8. Commit mit Nutzer-Identität (Conventional Commits, kein KI-Name); Push/PR/Merge nur auf ausdrücklichen Auftrag.

Bericht: geänderte Dateien sowie ausgeführte und ausgelassene Prüfungen nennen.
