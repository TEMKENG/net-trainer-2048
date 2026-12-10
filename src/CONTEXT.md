# src — Quellmodule pflegen

## Inputs
- Working: nur das betroffene Modul unter `src/nettrainer/` (Ziel <= 30 KB je Datei).
- Reference (nur bei Bedarf): `INDEX.md`, `../agent.md`

## Process
1. Zielmodul über `INDEX.md` oder `grep -n` finden und nur den betroffenen Abschnitt (~80–150 Zeilen) lesen.
2. Importgrenzen wahren (kein PyTorch in GUI/`mcpserver`, `sqlite3` nur in `core/storage.py`, `core/engine.py` nur NumPy/Stdlib).
3. Nach Modul-/Symboländerungen `python scripts/build_index.py` ausführen.

## Outputs
- Geänderte Quellmodule + aktualisiertes `src/INDEX.md` im selben Commit.

## Check
`python scripts/build_index.py --check`, `uv run ruff check src tests`, `uv run mypy src/nettrainer`, `uv run lint-imports`, Befehl aus `python scripts/affected_tests.py`.
