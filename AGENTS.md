# Hinweise für alle Coding-Agenten

Gilt für dieses gesamte Repository (`2048 Net Trainer`), ergänzend zu [CONTRIBUTING.md](CONTRIBUTING.md).

1. **ICM-Lesepfad strikt einhalten (< 8 000 Tokens pro Schritt):** Zuerst [`AGENTS.md`](AGENTS.md) (L0) → [`agent.md`](agent.md) (L1-Landkarte) → [`CONTEXT.md`](CONTEXT.md) (L2-Kontrakt) und nur das dort für die Aufgabe genannte Fachdokument samt Zielquellen lesen. Niemals `docs/requirements.md` (~113 KB), `site/`, `benchmarks/` oder alle Quellen pauschal einlesen.
2. **Code vor Doku:** Vor jeder Arbeit `git status --short` prüfen; bei Widersprüchen gewinnen Code und Tests (Landkarte und Doku korrigieren). Historische Berichte (`docs/innovation-report.md`, `docs/performance.md`, `docs/requirements.md`) sind keine aktuelle Abnahme.
3. **Pflegepflicht im selben Änderungssatz:** Bei jeder Änderung an Code, UI, Konfiguration, Build, Workflows oder Tests [`agent.md`](agent.md) (und bei Prozess-/Modul-/Event-/DB-/MCP-Änderungen [`docs/architecture.md`](docs/architecture.md)) nachführen. Keine Sitzungsprotokolle und keine vergänglichen Arbeitsbranch-Namen in Dokumenten hinterlassen.
4. **Git- und Arbeitsdisziplin:** Bestehende lokale Änderungen schützen; kein Commit, Push, PR, Merge oder Release ohne ausdrücklichen Auftrag. Ausgeführte und ausgelassene Prüfungen ehrlich berichten.

**Projektspezifisch (`2048 Net Trainer`):** Importgrenzen (`uv run lint-imports`) strikt wahren — kein PyTorch im GUI- oder `nettrainer-mcp`-Prozess, SQLite ausschließlich in `core/storage.py`, `core/engine.py` nur NumPy/Stdlib, Mess-/Trainingstrennung (Learning Lens) und `EventSequencer`/Coalescing-Verträge erhalten.
