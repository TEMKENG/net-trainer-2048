# net-trainer-2048 - ICM-Dokumentationskontrakt (L2)

One job: Agenten ohne Token-Verschwendung in genau das benötigte Fachdokument unter `docs/` leiten und die 113-KB-Ursprungsspezifikation sowie MkDocs-Build-Grenzen schützen.

## Inputs
- Reference (every run): `AGENTS.md`
- Reference (every run): `agent.md`
- Reference (every run): `CONTRIBUTING.md`

Do NOT load: `docs/requirements.md` (~113 KB / ~35 000 Tokens historische Erstspezifikation!), `docs/innovation-report.md`, `docs/performance.md`, `src/nettrainer/gui/help/*.md` (laufzeitgebundene In-App-Hilfe), `site/` oder `benchmarks/`, sofern kein ausdrücklicher Prüfauftrag dafür vorliegt.

## Process
1. Aufgabe in [agent.md](agent.md) zuordnen und höchstens die zugehörige L3-Referenz öffnen:
   - Prozesse, Importgrenzen, State-Owner & Laufzeitflüsse → [docs/architecture.md](docs/architecture.md) + [docs/adr/0001-decisions.md](docs/adr/0001-decisions.md)
   - Sequenzierung, Coalescing, Move-/Record-Pacing → [docs/adr/0002-event-flow.md](docs/adr/0002-event-flow.md)
   - Normative 2048-Regeln (zugleich Live-MCP-Ressource!) → [docs/game-rules.md](docs/game-rules.md)
   - Regret-Mathematik, Held-out-Exam & Leakage-Schutz → [docs/learning-lens.md](docs/learning-lens.md)
   - MCP-Transportsicherheit & feste Tool-Reihenfolge 1–10 → [docs/mcp.md](docs/mcp.md)
2. **MkDocs-Invariante (`mkdocs.yml`):** `docs/` wird mit `uv run mkdocs build --strict` gebaut. Neue Seiten unter `docs/` müssen in `mkdocs.yml` eingetragen sein, und Links innerhalb von `docs/*.md` dürfen nur auf Ziele innerhalb von `docs/` zeigen (keine `../agent.md`-Links aus `docs/` heraus).
3. Keine vergänglichen Arbeitsbranch-Namen oder Sitzungsprotokolle in Dokumenten ablegen.

## Outputs
- Gezielte Code-/Doku-Änderung samt Synchronisierung von `agent.md` (und `docs/architecture.md` laut `CONTRIBUTING.md`).

## Check
`python scripts/check_docs.py` und `uv run mkdocs build --strict` (0 Warnungen, 0 gebrochene Links, 0 Arbeitsbranch-Bezüge).
