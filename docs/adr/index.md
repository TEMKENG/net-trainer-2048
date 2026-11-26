# Architecture Decisions

Key decisions from section 3.9 of the requirements:

- **D-01**: `core` imports nothing from Qt, FastAPI, or MCP SDK so the same logic runs in tests, desktop worker, and Docker.
- **D-02**: `core.engine` depends only on NumPy and stdlib using 64-bit nibble boards + 65,536-entry row lookup tables.
- **D-03**: `TrainerBackend` hides `LocalBackend` (multiprocessing pipe) and `ServiceBackend` (REST + WebSocket) behind one interface.
- **D-04**: The Qt UI stays outside Docker; the container runs the service only.
- **D-05**: PySide6 (LGPL) is used for Qt 6 bindings.
- **D-06**: SQLite in WAL mode with a 5s busy timeout stores games, moves, sweeps, runs, and epochs via `core.storage` only.
- **D-07**: Live updates are pushed over WebSocket (or pipe in local mode), never polled.
- **D-08**: CPU-only PyTorch keeps builds small, deterministic, and fast for small MLPs.
- **D-09**: Reproducible by default via stored seeds and configurations.
- **D-10**: Computation runs in a separate worker process so the UI thread stays responsive.
- **D-11**: The MCP server is a thin adapter over `core`, supporting stdio and Streamable HTTP.
- **D-12**: Games are addressed by `game_id`, surviving disconnects and supporting stateless MCP revisions.
- **D-13**: The UI process never imports PyTorch, keeping startup under 2 seconds.
- **D-14 – D-17**: Single event sequencer, shared coalescing rules, move pacing and record pacing — see [ADR 0002](0002-event-flow.md).
