# tests — Gezielte Tests

## Inputs
- Working: nur die von `python scripts/affected_tests.py` gemeldete Testdatei unter `tests/`.
- Reference (nur bei Bedarf): `conftest.py`, `../agent.md`

## Process
1. Testdatei über `python scripts/affected_tests.py` ermitteln.
2. Immer hermetic testen (`NETTRAINER_DATA_DIR`, `NETTRAINER_SETTINGS_FILE` über `conftest.py` / `tmp_path`).
3. GUI-Tests ohne Slow-Tests mit `QT_QPA_PLATFORM=offscreen`.

## Outputs
- Schnelle, isolierte Tests passend zum betroffenen Modul.

## Check
Befehl aus `python scripts/affected_tests.py` mit `-q -x`.
