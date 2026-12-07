# Architecture

Normative as-built architecture of **2048 Net Trainer**: processes, enforced import boundaries, state owners, runtime event flows, storage/configuration, failure modes, and GUI token contracts. All network endpoints bind exclusively to `127.0.0.1`; the app makes zero outbound requests.

## 1. Four-Process Split

```mermaid
flowchart TB
  subgraph Host["Local host (127.0.0.1)"]
    UI["UI process (nettrainer): PySide6, NO PyTorch"]
    W["Worker process (nettrainer.worker.main): core + CPU PyTorch + HTTP /mcp"]
    STDIO["MCP stdio (nettrainer-mcp): GameManager, NO PyTorch"]
    AC["MCP client (Claude Code, Desktop, Codex)"]
    DB[("Data dir: nettrainer.sqlite, models/, data/")]
  end
  subgraph Docker["Optional Docker container"]
    SVC["Service (nettrainer-service): FastAPI REST/WS + /mcp"]
    VOL[("Volume /data")]
  end
  UI <-->|"pipe (commands / coalesced events)"| W
  UI <-->|"REST + WebSocket"| SVC
  AC <-->|"stdio"| STDIO
  AC <-->|"Streamable HTTP"| W & SVC
  W & STDIO --> DB
  SVC --> VOL
```

## 2. Allowed Imports (`pyproject.toml` → `lint-imports`)

```mermaid
flowchart BT
  engine --> numpy[(NumPy)]
  teacher & model --> engine
  training --> model
  games --> engine & teacher & storage
  lens --> teacher & model & storage
  session --> games & model & training & lens
  experiments --> games & training
  mcpserver --> games & teacher & messages
  worker & service --> session & experiments & mcpserver
  gui --> messages & config
```

- `core.engine` imports NumPy and Python stdlib only.
- `core.storage` is the **sole** SQLite boundary (`sqlite3` forbidden elsewhere).
- `gui` and `mcpserver` never import `torch`, `core.session`, or `core.lens`.

## 3. State Ownership

| State | Single owner | External access |
|---|---|---|
| Live session (board, weights, optimizer, replay buffer) | Session thread (worker or service) | Commands in, typed events out |
| Agent teaching game | `LiveSession` | MCP `TeachingBridge` |
| Free agent games | `GameManager` in MCP adapter | MCP tools (`get_rules`..`get_records`) |
| Parameter sweeps & runs | Sweep thread | Typed events + REST `/sweeps`, `/runs` |
| Persisted games, moves, sweeps, runs, epochs | `nettrainer.sqlite` (WAL, 5 s busy timeout) | `core.storage` only |
| Saved models, datasets, cached Lens exams | `<data_dir>/models/`, `<data_dir>/data/` | `core.storage` only |
| Window theme, language, geometry | UI process (`QSettings` / `NETTRAINER_SETTINGS_FILE`) | UI-local only |

## 4. Runtime Flows & Pacing ([ADR 0002](adr/0002-event-flow.md))

- **Startup:** UI opens immediately, spawns worker, enables *Start* on `ready` (sent once PyTorch + SQLite initialize).
- **Heuristic step (FR-LIV-01):** `predict` → `teacher` → agreement & [Learning Lens](learning-lens.md) regret **before** training → replay buffer + `S×B` gradient steps → apply move → emit `move` (≤ 30/s at all speeds; final move and new best tile always emitted) → periodic batched exam (`lens` event, latest wins).
- **Human / Agent teaching move:** Validate → apply → emit `move` immediately → precompute prediction → train asynchronously.
- **Event sequencing & coalescing:** One `EventSequencer` per transport stamps strictly increasing `seq`. `LocalBackend` drains the pipe within a **4 ms budget/tick** and runs `coalesce_events` (keeps latest training move per game; never drops/reorders `CRITICAL_EVENT_TYPES`, human moves, or agent moves). `StreamHub` evicts only oldest non-critical events for slow WebSocket subscribers.
- **Presentation cadence:** 3D network paints at 30 FPS when animating (60 FPS dragging, 0 FPS hidden/reduced-motion); firing animation runs on `prev_board` (FR-VIS-10). Text/KPIs refresh ≤ 10 Hz; learning curve ≤ 5 Hz.
- **Sweeps:** Pause live training → load/build seeded dataset → run seeded configs (`INTRA_OP_THREAD_CAP = 2`, see [Performance](performance.md)) → play 5 test games/run → persist & emit `run_done` / `sweep_done`.

## 5. Configuration, Deployment, and Failure Modes

- **Endpoints:** Local worker HTTP MCP `127.0.0.1:8765/mcp`; FastAPI service `127.0.0.1:8000` (REST routes have **no `/api` prefix**; `/mcp` enabled only when token configured).
- **Data dir & Env:** `%APPDATA%\NetTrainer` (Win), `~/Library/Application Support/NetTrainer` (macOS), `~/.local/share/NetTrainer` (Linux), `/data` (Docker). Overrides: `NETTRAINER_DATA_DIR`, `NETTRAINER_SETTINGS_FILE`, `NETTRAINER_THREADS`, `NETTRAINER_LOG_LEVEL`, `NETTRAINER_MCP_PORT`, `NETTRAINER_MCP_TOKEN`, `NETTRAINER_MCP_HINTS`.
- **Resilience:** Worker crash offers UI *Restart* without SQLite loss; service disconnect reconnects with exponential backoff onto `snapshot`; busy DB yields `STORAGE_BUSY` after 5 s; unwritable dir falls back to in-memory SQLite (`STORAGE_NOT_WRITABLE`); foreign HTTP `Origin` or missing Bearer token on `/mcp` returns `403` / `401`.
- **GUI Design Tokens (`gui/theme.py`):** Sole source of colors, spacing, typography, and radii (enforced by tests). Fixed semantic palette (FR-VIS-13) with mandatory secondary non-color cues: blue = network, orange = decision path, green = teacher, red = correction, grey = inactive, neutral ink = UI accent. All visible strings pass through `tr_text` with complete DE/EN/FR catalogs.
- **ADRs:** [D-01..D-13](adr/0001-decisions.md) · [ADR 0002 (D-14..D-17)](adr/0002-event-flow.md).
