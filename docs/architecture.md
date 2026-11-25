# Architecture

An architecture that lives only in someone's head is lost when they leave. This page documents every process, module boundary, state owner, runtime flow, deployment, file location, failure mode, and decision in **2048 Net Trainer**.

## 1. Context

```mermaid
flowchart LR
  U((User)) -->|plays, trains, compares| APP[2048 Net Trainer]
  A((AI agent: Claude, Codex)) -->|MCP tools| APP
  APP -->|reads and writes| FS[(Data folder: SQLite, models, data sets)]
  DEV((Developer)) -->|push, tag| CI[CI/CD]
  CI -->|packages, image, docs| APP
```

Every network endpoint binds to `127.0.0.1`. The app never contacts external servers.

## 2. Processes

One process that draws Qt widgets, trains PyTorch models, and serves MCP clients would stutter. Work is split across four processes:

```mermaid
flowchart TB
  subgraph Host[The user's computer]
    UI[UI process: PySide6, no PyTorch]
    W[Worker process: core and PyTorch, optional MCP over HTTP]
    STDIO[MCP stdio process: nettrainer-mcp]
    AC[MCP client: Claude Code, Codex]
    DB[(Data folder)]
  end
  subgraph Docker[Docker container, optional]
    SVC[Service process: FastAPI, core and PyTorch, MCP at /mcp]
    VOL[(Volume /data)]
  end
  UI <-->|pipe: commands and events| W
  UI <-->|REST and WebSocket| SVC
  AC <-->|stdio| STDIO
  AC <-->|Streamable HTTP| W
  AC <-->|Streamable HTTP| SVC
  W --> DB
  STDIO --> DB
  SVC --> VOL
```

- **UI (`nettrainer`)**: PySide6 desktop window. Never imports PyTorch.
- **Worker (`nettrainer.worker.main`)**: Spawned by `LocalBackend` over a pipe. Owns the live session, sweeps, and optional HTTP MCP endpoint.
- **Service (`nettrainer.service.app`)**: FastAPI REST + WebSocket + `/mcp` endpoint, packaged in Docker.
- **MCP stdio (`nettrainer-mcp`)**: Launched by an MCP client over stdin/stdout. Never imports PyTorch and never trains.

## 3. Modules and allowed imports

```mermaid
flowchart BT
  engine --> numpy[(NumPy)]
  teacher --> engine
  model --> engine
  training --> model
  games --> engine & teacher & storage
  session --> games & model & training
  experiments --> games & training
  worker --> session & experiments & mcpserver
  service --> session & experiments & mcpserver
  mcpserver --> games & teacher & messages
  gui --> messages & config
```

These boundaries are enforced in CI by `import-linter` contracts in `pyproject.toml`.

## 4. State ownership

| State | Single owner | How others access it |
|---|---|---|
| Live session (game, weights, optimizer, buffer) | Session thread in worker or service | Commands in, typed events out |
| Agent teaching game | Live session | MCP `TeachingBridge` |
| Free agent games | `GameManager` in MCP process | MCP tools |
| Sweeps and runs | Sweep thread | Events and REST |
| Finished games, moves, sweeps, runs, epochs | SQLite (`nettrainer.sqlite`) | `core.storage` only |
| Models and datasets | Data folder (`models/`, `data/`) | `core.storage` only |
| Window settings (theme, language, geometry) | UI process (`QSettings`) | Local only |

## 5. Runtime flows

- **Start-up**: UI opens immediately (< 2 s), spawns the worker, waits for `ready`, then enables *Start*.
- **Heuristic move**: `predict` → `teacher` → `replay buffer + train S×B` → `apply move` → rate-limited `move` event (<= 30/s).
- **Human / Agent teaching move**: Validate → apply move → emit `move` immediately → precompute next prediction → queue training asynchronously.
- **Sweep**: Pause live session → generate or load cached dataset → train seeded runs → play 5 test games per run → store results and emit `run_done` / `sweep_done`.

## 6. Deployments

- **Desktop (default)**: UI + local worker + optional HTTP MCP on `127.0.0.1:8765/mcp`.
- **Desktop + Docker container**: UI + FastAPI service on `127.0.0.1:8000` + MCP on `/mcp`.
- **Agent only**: `nettrainer-mcp` over stdio sharing the local SQLite database.

## 7. Files and configuration

Data folder defaults: `%APPDATA%\NetTrainer` (Windows), `~/Library/Application Support/NetTrainer` (macOS), `~/.local/share/NetTrainer` (Linux), `/data` (container).
Environment overrides: `NETTRAINER_DATA_DIR`, `NETTRAINER_THREADS`, `NETTRAINER_LOG_LEVEL`, `NETTRAINER_MCP_PORT`, `NETTRAINER_MCP_TOKEN`, `NETTRAINER_MCP_HINTS`.

## 8. Failure handling

- Worker crash: UI offers *Restart*; stored SQLite games and runs remain intact.
- Service disconnect: UI reconnects with exponential backoff and resynchronizes from `snapshot`.
- Database busy: SQLite WAL mode with 5 s busy timeout, then `STORAGE_BUSY`.
- Unwritable data folder: falls back to in-memory SQLite and emits `STORAGE_NOT_WRITABLE`.
- Foreign HTTP `Origin` or missing Bearer token on `/mcp`: `403` and `401` respectively.

## 9. Decisions

See [Decisions (ADRs)](adr/0001-decisions.md) for D-01 through D-13.
