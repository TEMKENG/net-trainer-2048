# scripts — Repo-Werkzeuge und Prüfskripte

## Inputs
- Working: nur das betroffene Skript unter `scripts/`.
- Reference (nur bei Bedarf): `../agent.md`

## Process
1. `build_index.py`: erzeugt `src/INDEX.md` aus `src/nettrainer/**/*.py`; `--check` für Hook und CI.
2. `affected_tests.py`: ermittelt aus Git-Diff den passenden `pytest`-Befehl (max. 8 Dateien).
3. `check_docs.py`: prüft relative Links, Anker, `## Inputs`-Pfade und verbietet Branch-Bezüge in Doku.

## Outputs
- Lauffähige Python-Skripte (Stdlib, LF-kompatibel).

## Check
`python scripts/build_index.py --check`, `python scripts/check_docs.py`, `python scripts/affected_tests.py`.
