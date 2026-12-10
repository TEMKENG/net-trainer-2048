# docs — Fach- und MkDocs-Dokumentation

## Inputs
- Working: nur das zur Aufgabe genannte Dokument unter `docs/`.
- Reference (nur bei Bedarf): `../mkdocs.yml`, `../agent.md`

Do NOT load: `requirements.md` (~114 KB), `innovation-report.md`, `performance.md`, sofern kein ausdrücklicher Prüfauftrag vorliegt.

## Process
1. Links innerhalb von `docs/*.md` dürfen nur auf Ziele innerhalb von `docs/` zeigen (keine `../agent.md`-Links).
2. Neue Seiten in `../mkdocs.yml` unter `nav:` eintragen (`CONTEXT.md` ist über `exclude_docs` ausgeschlossen).
3. Keine vergänglichen Arbeitsbranch-Namen oder Sitzungsprotokolle hinterlassen.

## Outputs
- Konsistente Markdown-Doku für MkDocs Material und GitHub Pages.

## Check
`python scripts/check_docs.py` und `uv run mkdocs build --strict`.
