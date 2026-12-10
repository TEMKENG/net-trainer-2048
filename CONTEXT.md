# net-trainer-2048 — Aufgaben-Kontrakt (L2)

## Inputs
- Reference (every run): `AGENTS.md`, `agent.md`
- Bereichskontrakte (nur bei Bedarf): `src/CONTEXT.md`, `tests/CONTEXT.md`, `docs/CONTEXT.md`, `scripts/CONTEXT.md`

Do NOT load: `docs/requirements.md` (~114 KB), `docs/innovation-report.md`, `docs/performance.md`, `src/nettrainer/gui/help/*.md`, `site/`, `benchmarks/`, `uv.lock`, sofern kein ausdrücklicher Prüfauftrag vorliegt.

## Process
1. Aufgabe in [agent.md](agent.md) über den Aufgaben-Router zuordnen.
2. Symbole über [src/INDEX.md](src/INDEX.md) oder `grep -n` lokalisieren, nur den Zielbereich lesen.
3. Änderungen vornehmen; nach Python-Änderungen `python scripts/build_index.py` ausführen.

## Outputs
- Gezielte Änderung samt synchronisiertem `src/INDEX.md` und (bei Struktur-/Vertragsänderung) `agent.md`.

## Check
`python scripts/build_index.py --check`, `python scripts/check_docs.py`, `uv run lint-imports` und Befehl aus `python scripts/affected_tests.py`.
