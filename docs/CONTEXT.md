# docs — Fach- und Zensical-Dokumentation

## Inputs
- Working: nur das zur Aufgabe genannte Dokument unter `docs/`.
- Reference (nur bei Bedarf): `../zensical.toml`, `../agent.md`

Do NOT load: `requirements.md` (~114 KB), `innovation-report.md`, `performance.md`, sofern kein ausdrücklicher Prüfauftrag vorliegt.

## Process
1. Links innerhalb von `docs/*.md` dürfen nur auf Ziele innerhalb von `docs/` zeigen (keine `../agent.md`-Links).
2. Neue Seiten in `../zensical.toml` unter `nav` eintragen (`CONTEXT.md` ist über `exclude_docs` ausgeschlossen).
3. Keine vergänglichen Arbeitsbranch-Namen oder Sitzungsprotokolle hinterlassen.

## Outputs
- Konsistente Markdown-Doku für Zensical (`zensical build --clean`) und GitHub Pages.

## Check
`python scripts/check_docs.py` und `uv run zensical build --clean`.
