# Hinweise für alle Coding-Agenten

Ziel: gleiche Arbeit mit möglichst wenig gelesenem Kontext (ergänzend zu [CONTRIBUTING.md](CONTRIBUTING.md)).

1. **Minimal lesen:** Zuerst [agent.md](agent.md), dann über den Aufgaben-Router nur die dort genannten Dateien. Symbole in [src/INDEX.md](src/INDEX.md) oder per `grep -n` suchen (nur ~80–150 Zeilen lesen). Nie `docs/requirements.md` (~114 KB), `docs/innovation-report.md`, `docs/performance.md`, `uv.lock`, `site/`, `benchmarks/` oder Bilder pauschal laden.
2. **Index pflegen:** `src/INDEX.md` ist generiert. Nach Änderungen unter `src/nettrainer/` `python scripts/build_index.py` ausführen (`--check` läuft im Hook & CI).
3. **Gezielt prüfen:** Betroffene Tests über `python scripts/affected_tests.py` mit `-q -x` ausführen; volle Suite nur bei Kernänderungen oder vor Release.
4. **Doku & Changelog:** `CHANGELOG.md` nur am Kopf lesen und einen knappen Satz unter `## [Unreleased]` ergänzen. `agent.md` nur bei Struktur-, Vertrags- oder Prüfbefehl-Änderungen nachführen; keine Sitzungsprotokolle oder Arbeitsbranch-Namen in Dokumenten.
5. **Git-Regeln:** Arbeitszweig aus `develop`, Conventional Commits, Autor = Git-Identität der Nutzerin/des Nutzers (nie KI-Name, `Co-Authored-By` oder „Generated with“). Kein Commit, Push, PR, Merge oder Release ohne ausdrücklichen Auftrag. Merge-Konflikte mit dem Zielzweig vor Abschluss lösen; ausgeführte und ausgelassene Prüfungen ehrlich berichten.
6. **Neue Aufgabe = neuer Thread.**

**Projektgrenzen (`uv run lint-imports`):** Kein PyTorch im GUI- oder `nettrainer-mcp`-Prozess; `sqlite3` nur in `core/storage.py`; `core/engine.py` nur NumPy/Stdlib; Mess-/Trainingstrennung (Learning Lens) und `EventSequencer`/Coalescing-Verträge erhalten.

**Skills:** [Änderung umsetzen](.claude/skills/nettrainer-aenderung/SKILL.md) · [Doku pflegen](.claude/skills/nettrainer-doku/SKILL.md) · [Release & Abschluss](.claude/skills/nettrainer-release/SKILL.md)
