# Architectural Decision Records (D-01 to D-13)

- **D-01 (`core` knows nothing about Qt or HTTP)**: Keeps domain logic testable headless and reusable in both the desktop worker and Docker service.
- **D-02 (`core.engine` depends on NumPy only)**: Avoids PyTorch startup and per-op overhead; achieves >500k single-board moves/s and >10M batch moves/s.
- **D-03 (Two run modes behind `TrainerBackend`)**: `LocalBackend` and `ServiceBackend` expose identical Qt signals so views never care whether Docker is running.
- **D-04 (UI stays out of Docker)**: Eliminates cross-platform X11/Wayland/Quartz container forwarding complexity.
- **D-05 (PySide6)**: Official LGPL Qt 6 binding with no source-licensing restrictions.
- **D-06 (SQLite in WAL mode via `core.storage`)**: Single-file transactional storage shared safely by worker, service, and MCP stdio.
- **D-07 (WebSocket push for live events, REST for commands)**: Eliminates polling while keeping command acknowledgement simple.
- **D-08 (CPU-only PyTorch)**: Smaller builds, identical numbers across machines, and no GPU transfer overhead for small MLPs.
- **D-09 (Reproducible by default)**: Every run stores its config and seed so identical inputs produce identical metrics.
- **D-10 (Worker process in local mode)**: Prevents Python GIL contention from stuttering the Qt UI thread.
- **D-11 (MCP server as third adapter over `core`)**: Serves Claude Code, Claude Desktop, and Codex via stdio and Streamable HTTP.
- **D-12 (Games held by ID, not connection)**: Survives client reconnects and supports stateless MCP 2026-07-28 alongside 2025-11-25.
- **D-13 (UI process never imports PyTorch)**: Guarantees sub-2-second window startup and low UI memory footprint.
